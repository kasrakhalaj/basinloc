"""Independent reconstruction of corrected summaries and raw-record invariants."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.propagation import rssi_mean

HERE=Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check_run(folder):
    records=read_csv(folder/'records.csv')
    summary=read_csv(folder/'summary.csv')
    meta=json.loads((folder/'metadata.json').read_text())
    assert len({(r['scene_id'],r['sigma_db'],r['method']) for r in records})==len(records)
    for name,digest in meta['provenance']['source_sha256'].items():
        assert hashlib.sha256((folder/'source_snapshot'/name).read_bytes()).hexdigest()==digest
    for row in summary:
        sub=[r for r in records if r['method']==row['method'] and r['sigma_db']==row['sigma_db']]
        e=np.array([float(r['error_m']) for r in sub])
        assert np.isclose(np.sqrt(np.mean(e**2)),float(row['rmse_m']),rtol=1e-12)
        assert np.isclose(np.percentile(e,99),float(row['p99_error_m']),rtol=1e-12)
        assert sum(int(r['n_solves']) for r in sub)==int(row['total_solves'])
        if float(row['sigma_db'])==0:
            assert row['rmse_over_crlb']==''
    solves=0
    maximum_objective_disagreement=0.
    for file in folder.glob('scene_*_sigma_*.json'):
        scene=json.loads(file.read_text())
        truth=np.array(scene['truth_m'])
        anchors=np.array(scene['anchors_m'])
        z=np.array(scene['observations_dbm'])
        sigma=scene['sigma_db'] or 1.
        eligible=[r['objective'] for r in scene['methods'] if r['reference_eligible']]
        assert scene['best_known_obj']==min(eligible)
        for row in scene['methods']:
            pos=np.array([row['position_e_m'],row['position_n_m']])
            assert np.isclose(np.linalg.norm(pos-truth),row['error_m'],rtol=1e-12)
            pred=rssi_mean(np.linalg.norm(anchors-pos,axis=1),-30,3)
            expected=float(np.sum(((z-pred)/sigma)**2))
            difference=abs(expected-row['objective'])
            maximum_objective_disagreement=max(maximum_objective_disagreement,difference)
            assert np.isclose(expected,row['objective'],rtol=1e-10,atol=1e-10)
            if not row['converged']:
                assert row['fallback_used'] and not row['hit_best_known']
            trace=scene['solve_traces'].get(row['method'],[])
            assert len(trace)==row['n_solves']
            solves+=len(trace)
            if row['converged'] and trace:
                good=[r for r in trace if r['converged']]
                assert row['objective']==min(r['objective'] for r in good)
    assert solves==meta['total_solves']==sum(int(r['n_solves']) for r in records)
    return dict(records=len(records),actual_solves=solves,scene_noise_datasets=len(list(folder.glob('scene_*_sigma_*.json'))),
                max_objective_disagreement=maximum_objective_disagreement,source_snapshot_hashes_verified=True)


def main():
    results={name:check_run(HERE/name) for name in ('validation_n50','validation_n10')}
    rows=read_csv(HERE/'fixed_geometry'/'summary.csv')
    for row in rows:
        mse=float(row['mse_m2'])
        reconstructed=float(row['trace_covariance_m2'])+float(row['bias_squared_m2'])
        assert np.isclose(mse,reconstructed,rtol=1e-12)
    results['fixed_geometry']=dict(rows=len(rows),max_decomposition_residual_m2=max(abs(float(r['decomposition_residual_m2'])) for r in rows))
    for name in ('multisource_strict','multisource_nms'):
        rows=read_csv(HERE/name/'multisource_paper_records.csv')
        counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}
        results[name]=dict(rows=len(rows),statuses=counts)
    (HERE/'verification.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
