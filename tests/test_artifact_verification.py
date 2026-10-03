import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from experiments.budgeted_multisource import run
from experiments.verify_budgeted_multisource import reconstruct_selections, verify
from src.research import paired_rmse_bootstrap
from src.verification import verify_input_hashes


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    out=tmp_path_factory.mktemp('verified')/'study'
    run(out,scenes=2)
    verify(out)
    return out


def test_valid_study_hashes_every_scene_and_preserves_frozen_report(study,tmp_path):
    before=(study/'verification.json').read_bytes()
    report=verify(study,tmp_path/'new-report.json')
    verify_input_hashes(study,report)
    assert (study/'verification.json').read_bytes()==before
    assert all(p.name in report['input_sha256'] for p in study.glob('scene_*.json'))


@pytest.mark.parametrize('kind', ['ci','last','row','hash','extra_scene','snapshot'])
def test_corrupt_artifacts_are_rejected(study,tmp_path,kind):
    out=tmp_path/'study';shutil.copytree(study,out)
    raw_file=next(out.glob('scene_*.json'))
    if kind=='ci':
        path=out/'paired.json';data=json.loads(path.read_text())
        data[0]['risk_score']['ci_high_m']+=10
    elif kind in {'last','row'}:
        path=raw_file;data=json.loads(path.read_text())
        if kind=='last':
            good=next(p for p in data['paths'].values() if p['last'] is not None)
            good['last']=None
        else:
            data['rows'][0]['candidate_failure']=not data['rows'][0]['candidate_failure']
    else:
        if kind=='hash':
            raw_file.write_text(raw_file.read_text()+'\n')
        elif kind=='extra_scene':
            shutil.copyfile(raw_file,out/'scene_99999_extra.json')
        else:
            source=out/'source_snapshot/src/research.py'
            source.write_text(source.read_text()+'\n# changed\n')
        with pytest.raises(ValueError,match='hash|snapshot'):
            verify_input_hashes(out,json.loads((out/'verification.json').read_text()))
        return
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify(out)


def test_confidence_interval_gate_survives_optimized_python(study,tmp_path):
    out=tmp_path/'study';shutil.copytree(study,out)
    path=out/'paired.json';data=json.loads(path.read_text())
    data[0]['risk_score']['ci_low_m']-=100
    path.write_text(json.dumps(data))
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-O',str(root/'experiments/verify_budgeted_multisource.py'),str(out)],
                          cwd=root,capture_output=True,text=True)
    assert result.returncode!=0 and 'paired statistics' in result.stderr


def test_reconstructed_last_survives_budget_but_not_failure():
    good=dict(status='ok',estimate=dict(objective=1.))
    best,last=reconstruct_selections([good,dict(status='budget')])
    assert best==last==good
    for status in ('candidate_failure','ml_failure'):
        best,last=reconstruct_selections([good,dict(status=status)])
        assert best==good and last is None


def test_paired_bootstrap_matches_independent_vectorized_calculation():
    a=np.array([3.,1.,20.,5.]);b=np.array([1.,2.,9.,8.])
    idx=np.random.default_rng(31).integers(0,4,size=(4000,4))
    differences=np.sqrt(np.mean(a[idx]**2,axis=1))-np.sqrt(np.mean(b[idx]**2,axis=1))
    expected=np.percentile(differences,[2.5,97.5])
    actual=paired_rmse_bootstrap(a,b,seed=31,n_boot=4000)
    np.testing.assert_allclose([actual['ci_low_m'],actual['ci_high_m']],expected,rtol=1e-14)
