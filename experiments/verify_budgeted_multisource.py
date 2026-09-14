"""Independent raw-record reconstruction for the budgeted comparison."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research import write_json


def verify(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    assert meta['status']=='complete'
    for name,h in meta['provenance']['source_sha256'].items():
        assert sha256((folder/'source_snapshot'/name).read_bytes()).hexdigest()==h
    evaluations=attempts=0; maximum=0.; raw_rows=[]; instances=set()
    for file in sorted(folder.glob('scene_*.json')):
        raw=json.loads(file.read_text()); scene=raw['scene']; cfg=meta['configs'][raw['setting']]
        instance=(raw['scene_id'],raw['setting'])
        assert instance not in instances
        instances.add(instance)
        truth=np.array(scene['sources']); sensors=np.array(scene['sensors'])
        first_starts=[]
        for path in raw['paths'].values():
            budget=meta.get('budgets',{}).get(raw['setting'],meta['budget'])
            assert path['budget']==budget
            assert path['evaluations']==sum(t['evaluations'] for t in path['trace'])<=budget
            assert path['attempted_solves']==sum(t['status']!='candidate_failure' for t in path['trace'])<=7
            evaluations+=path['evaluations']; attempts+=path['attempted_solves']
            if 'start' in path['trace'][0]:
                first_starts.append(path['trace'][0]['start']['positions'])
            accepted=[]
            for record in path['trace']:
                if record['status']!='ok':
                    continue
                est=record['estimate']; accepted.append(record)
                assert est['converged'] and est['n_objective_evals']==record['evaluations']
                pos=np.array(est['positions']); powers=np.array(est['powers_mw'])
                assert np.all(pos>=-1e-6) and np.all(pos<=np.array([cfg['roi_width_m'],cfg['roi_height_m']])+1e-6)
                assert np.all(powers>0) and est['shadow_sigma_db']>0
                if cfg['ml_bounds_mode']=='generation_box':
                    assert np.all(powers>=cfg['power_low_mw']-1e-6) and np.all(powers<=cfg['power_high_mw']+1e-6)
                    assert cfg['shadow_sigma_low_db']-1e-6<=est['shadow_sigma_db']<=cfg['shadow_sigma_high_db']+1e-6
                distances=np.maximum(np.linalg.norm(sensors[:,None,:]-pos[None,:,:],axis=2),1.)
                amplitudes=powers*distances**(-cfg['path_loss_exponent'])
                v=(np.log(10)*est['shadow_sigma_db']/10)**2
                mean=amplitudes.sum(axis=1)*np.exp(v/2)
                variance=np.sum(amplitudes**2,axis=1)*np.exp(v)*np.expm1(v)
                logvar=np.maximum(np.log1p(variance/mean**2),1e-12)
                logmean=np.log(mean)-logvar/2
                objective=np.sum(np.log(logvar)+(np.log(scene['observed_rss_linear'])-logmean)**2/logvar)
                maximum=max(maximum,abs(objective-est['objective']))
                assert np.isclose(objective,est['objective'],rtol=1e-9,atol=1e-8)
            assert (path['incumbent'] is not None)==bool(accepted)
            if accepted:
                assert path['incumbent']['estimate']['objective']==min(t['estimate']['objective'] for t in accepted)
        for start in first_starts[1:]:
            np.testing.assert_array_equal(start,first_starts[0])
        for row in raw['rows']:
            path=raw['paths']['sdu' if row['method'].startswith('sdu') else row['method']]
            chosen=path['last'] if row['method']=='sdu_last' else path['incumbent']
            assert row['valid']==(chosen is not None)
            if chosen:
                pos=np.array(chosen['estimate']['positions'])
                cost=np.sum((truth[:,None,:]-pos[None,:,:])**2,axis=2)
                i,j=linear_sum_assignment(cost)
                assert np.isclose(np.sqrt(cost[i,j].mean()),row['rmse_m'],rtol=1e-12)
            raw_rows.append(row)
    assert evaluations==meta['actual_ml_evaluations'] and attempts==meta['actual_ml_attempts']
    assert len(raw_rows)==meta['scenes']*len(meta['configs'])*4
    assert instances=={(sid,setting) for sid in range(meta['scenes']) for setting in meta['configs']}
    with (folder/'records.csv').open(newline='',encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    assert len(records)==len(raw_rows)
    indexed={(int(r['scene_id']),r['setting'],r['method']):r for r in records}
    assert len(indexed)==len(records)
    for raw in raw_rows:
        saved=indexed[(raw['scene_id'],raw['setting'],raw['method'])]
        assert saved.keys()==raw.keys()
        for key,value in raw.items():
            if isinstance(value,float):
                assert np.isclose(float(saved[key]),value,equal_nan=True,rtol=1e-12,atol=1e-12)
            else:
                assert saved[key]==('' if value is None else str(value))
    with (folder/'summary.csv').open() as f:
        for summary in csv.DictReader(f):
            rr=[r for r in raw_rows if r['method']==summary['method'] and r['setting']==summary['setting']]
            good=[r['rmse_m'] for r in rr if r['valid']]
            assert len(good)==int(summary['valid'])
            assert np.isclose(1-len(good)/len(rr),float(summary['failure_rate']))
            if good:
                assert np.isclose(np.sqrt(np.mean(np.square(good))),float(summary['conditional_rmse_m']))
    result=dict(status='verified',scene_settings=len(raw_rows)//4,method_records=len(raw_rows),
        actual_ml_evaluations=evaluations,actual_ml_attempts=attempts,max_objective_difference=maximum,
        checks='source hashes, complete unique instances, hard budgets, shared first starts, physical bounds, incumbent selection, objectives, assignment RMSE, CSV/raw agreement, summaries',
        verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (folder/'metadata.json',folder/'summary.csv',folder/'records.csv',folder/'paired.json',folder/'protocol.md')})
    write_json(folder/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('folder',type=Path)
    verify(ap.parse_args().folder)
