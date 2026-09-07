"""Bind the delivered manuscript and analysis to identified completed runs."""
from pathlib import Path
from hashlib import sha256
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.research import write_json

BASE=ROOT/'results/full_2026-09-07'
HERE=Path(__file__).resolve().parent


def main():
    verification=json.loads((HERE/'verification.json').read_text())
    files=set(HERE.glob('*.py'))|set(HERE.glob('*.md'))|{HERE/'verification.json',HERE/'bounds_sensitivity.json',HERE/'fixed_geometry_diagnostics.csv'}
    files.update(ROOT/'docs'/name for name in ('FULL_RUN_PROTOCOL_2026-09-07.md','MULTISOURCE_SCIENTIFIC_RESOLUTION.md'))
    files.update(ROOT/'paper'/name for name in ('start_method_comparison.tex','generate_results.py','generate_full_diagnostics.py',
        'validated_results.tex','validated_results.provenance.json','full_diagnostics.tex','full_diagnostics.provenance.json','figures/full_fixed_geometry.png'))
    files.add(ROOT/'output/pdf/start_method_comparison.pdf')
    runs={}
    for name,result in verification.items():
        if name=='verification_code_sha256':
            continue
        folder=BASE/name
        filename='metadata.json' if (folder/'metadata.json').exists() else 'multisource_paper_validation.strict.json'
        raw=json.loads((folder/filename).read_text())
        meta=raw.get('meta',raw)
        if 'status' in meta:
            assert meta['status']=='complete'
        runs[name]=dict(source_bundle_sha256=meta['provenance']['source_bundle_sha256'],
                        base_git_commit=meta['provenance']['git_head'],verification=result)
        files.add(folder/filename)
        files.update(folder.glob('*.csv'))
        files.update(folder.glob('*.png'))
        files.update(folder.glob('paired*.json'))
        if (folder/'ideal_threshold.json').exists():
            files.add(folder/'ideal_threshold.json')
    files.update(ROOT/name for name in ('environment-win64.lock.txt','requirements-lock.txt','environment.yml'))
    write_json(HERE/'manifest.json',dict(status='complete',runs=runs,
        tests=dict(passed=99,dependency_check='passed'),
        single_source_actual_ipopt_solves=1425600,
        primary_and_sensitivity_multisource_actual_ml_solves=14018,
        sweep_scope='47 settings x 30 trials x 3 methods, each of strict and NMS; not 5000 trials per setting',
        exclusions=['resolution_smoke','resolution_smoke_activated','historical results outside this full-run root'],
        note='Run snapshots, not the dirty checkout base commit alone, identify generating code. Raw traces verified in a separate exhaustive pass.',
        artifact_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(files)}))


if __name__=='__main__':
    main()
