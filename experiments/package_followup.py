"""Freeze protocol bytes before confirmation, then package verified research artifacts."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research import write_json
from src.verification import require, verify_input_hashes

OUT=ROOT/'audits/2026-09-13/followup'
BASE=ROOT/'results/followup_2026-09-13'


def freeze():
    target=OUT/'protocol_freeze'
    if target.exists():
        raise ValueError('refusing to change frozen protocol bytes')
    target.mkdir(parents=True)
    files=('MULTISOURCE_REFINEMENT_PLAN.md','MECHANISM_PROTOCOL_2026-09-13.md','IDENTIFIABILITY_CHECK_2026-09-13.md')
    for name in files:
        shutil.copyfile(ROOT/'docs'/name,target/name)
    write_json(target/'manifest.json',dict(captured_utc=datetime.now(timezone.utc).isoformat(),
        scope='local predeclared protocol record, not external preregistration',
        files={name:sha256((target/name).read_bytes()).hexdigest() for name in files}))
    print(target)


def package():
    frozen=json.loads((OUT/'protocol_freeze/manifest.json').read_text())
    for name,h in frozen['files'].items():
        require(sha256((OUT/'protocol_freeze'/name).read_bytes()).hexdigest()==h, "experiments/package_followup.py:36 validation failed")
    designs=json.loads((BASE/'design_verification.json').read_text())
    require(designs['status']=='verified', "experiments/package_followup.py:38 validation failed")
    require(bool(designs.get('input_sha256')), 'design report lacks input hashes; reverify design')
    for name,digest in designs['input_sha256'].items():
        require(sha256((ROOT/name).read_bytes()).hexdigest()==digest,'design input changed: '+name)
    phases=('budget','approximation','controlled','sensitivity_rerun','confirmation')
    studies={'original_validation':ROOT/'results/refinements_2026-09-07/validation_b5000',
             **{name:BASE/name for name in phases}}
    for label,folder in studies.items():
        verification=json.loads((folder/'verification.json').read_text())
        verify_input_hashes(folder,verification)
        with ZipFile(OUT/(label+'.zip'),'w',ZIP_DEFLATED,compresslevel=6) as archive:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    archive.write(path,path.relative_to(folder).as_posix())
        with ZipFile(OUT/(label+'.zip')) as archive:
            require(archive.testzip() is None, "experiments/package_followup.py:52 validation failed")
        target=OUT/label; target.mkdir(exist_ok=True)
        for name in ('summary.csv','paired.json','metadata.json','verification.json'):
            shutil.copyfile(folder/name,target/name)
    for name in ('diagnosis','confirmation_diagnosis'):
        target=OUT/name; target.mkdir(exist_ok=True)
        for filename in ('diagnosis.json','metadata.json'):
            shutil.copyfile(BASE/name/filename,target/filename)
        # Preserve diagnostic execution sources as well as their recorded hashes.
        with ZipFile(OUT/(name+'.zip'),'w',ZIP_DEFLATED,compresslevel=6) as archive:
            for path in sorted((BASE/name).rglob('*')):
                if path.is_file():
                    archive.write(path,path.relative_to(BASE/name).as_posix())
        with ZipFile(OUT/(name+'.zip')) as archive:
            require(archive.testzip() is None, "experiments/package_followup.py:66 validation failed")
    # Preserve the interrupted input required to independently repeat the overlap check.
    partial=ROOT/'results/refinements_2026-09-07/exploratory_b5000'
    require(len(list(partial.glob('scene_*.json')))==513, "experiments/package_followup.py:69 validation failed")
    with ZipFile(OUT/'sensitivity_interrupted.zip','w',ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(partial.rglob('*')):
            if path.is_file():
                archive.write(path,path.relative_to(partial).as_posix())
    with ZipFile(OUT/'sensitivity_interrupted.zip') as archive:
        require(archive.testzip() is None, "experiments/package_followup.py:75 validation failed")
    shutil.copyfile(BASE/'design_verification.json',OUT/'design_verification.json')
    related=[ROOT/'paper/start_method_comparison.tex',ROOT/'paper/followup_results.tex',
             ROOT/'paper/figures/followup_budget.png',ROOT/'output/pdf/multisource_reliability_2026-09-13.pdf']
    manifest={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
              for p in sorted(OUT.rglob('*')) if p.is_file() and p!=OUT/'manifest.json'}
    manifest.update({p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in related})
    write_json(OUT/'manifest.json',dict(packaged_utc=datetime.now(timezone.utc).isoformat(),files=manifest,
        packager_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    print('Packaged verified studies:',len(studies))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--freeze',action='store_true')
    args=ap.parse_args(); freeze() if args.freeze else package()
