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
from src.verification import require, compare_values
from src.multisource import MultiSourceConfig
from experiments.budgeted_multisource import evaluate, summarize


def reconstruct_selections(trace):
    """Budget interruption preserves last; candidate/ML failure invalidates it."""
    accepted=[]; last=None
    for record in trace:
        status=record['status']
        require(status in {'ok','budget','candidate_failure','ml_failure'}, 'unknown trace status')
        if status=='ok':
            accepted.append(record); last=record
        elif status in {'candidate_failure','ml_failure'}:
            last=None
    return (min(accepted,key=lambda r:r['estimate']['objective']) if accepted else None),last


def verify(folder, report=None):
    folder=Path(folder)
    meta=json.loads((folder/'metadata.json').read_text())
    require(meta['status']=='complete', "experiments/verify_budgeted_multisource.py:19 validation failed")
    for name,h in meta['provenance']['source_sha256'].items():
        require(sha256((folder/'source_snapshot'/name).read_bytes()).hexdigest()==h, "experiments/verify_budgeted_multisource.py:21 validation failed")
    evaluations=attempts=0; maximum=0.; raw_rows=[]; instances=set(); near_floor=[]
    files=sorted(folder.glob('scene_*.json'))
    for file in files:
        raw=json.loads(file.read_text()); scene=raw['scene']; cfg=meta['configs'][raw['setting']]
        instance=(raw['scene_id'],raw['setting'])
        require(instance not in instances, "experiments/verify_budgeted_multisource.py:26 validation failed")
        instances.add(instance)
        truth=np.array(scene['sources']); sensors=np.array(scene['sensors'])
        first_starts=[]
        require(set(raw['paths'])=={'single','multistart','sdu'}, 'unexpected policy set')
        for path in raw['paths'].values():
            require(bool(path['trace']), 'empty trace')
            budget=meta.get('budgets',{}).get(raw['setting'],meta['budget'])
            require(path['budget']==budget, "experiments/verify_budgeted_multisource.py:32 validation failed")
            require(path['evaluations']==sum(t['evaluations'] for t in path['trace'])<=budget, "experiments/verify_budgeted_multisource.py:33 validation failed")
            require(path['attempted_solves']==sum(t['status']!='candidate_failure' for t in path['trace'])<=7, "experiments/verify_budgeted_multisource.py:34 validation failed")
            evaluations+=path['evaluations']; attempts+=path['attempted_solves']
            if 'start' in path['trace'][0]:
                first_starts.append(path['trace'][0]['start']['positions'])
            accepted=[]
            for record in path['trace']:
                if record['status']!='ok':
                    continue
                est=record['estimate']; accepted.append(record)
                require(est['converged'] and est['n_objective_evals']==record['evaluations'], "experiments/verify_budgeted_multisource.py:43 validation failed")
                pos=np.array(est['positions']); powers=np.array(est['powers_mw'])
                require(np.all(pos>=-1e-6) and np.all(pos<=np.array([cfg['roi_width_m'],cfg['roi_height_m']])+1e-6), "experiments/verify_budgeted_multisource.py:45 validation failed")
                require(np.all(powers>0) and est['shadow_sigma_db']>0, "experiments/verify_budgeted_multisource.py:46 validation failed")
                if cfg['ml_bounds_mode']=='generation_box':
                    require(np.all(powers>=cfg['power_low_mw']-1e-6) and np.all(powers<=cfg['power_high_mw']+1e-6), "experiments/verify_budgeted_multisource.py:48 validation failed")
                    require(cfg['shadow_sigma_low_db']-1e-6<=est['shadow_sigma_db']<=cfg['shadow_sigma_high_db']+1e-6, "experiments/verify_budgeted_multisource.py:49 validation failed")
                distances=np.maximum(np.linalg.norm(sensors[:,None,:]-pos[None,:,:],axis=2),1.)
                amplitudes=powers*distances**(-cfg['path_loss_exponent'])
                v=(np.log(10)*est['shadow_sigma_db']/10)**2
                mean=amplitudes.sum(axis=1)*np.exp(v/2)
                variance=np.sum(amplitudes**2,axis=1)*np.exp(v)*np.expm1(v)
                logvar=np.maximum(np.log1p(variance/mean**2),1e-12)
                logmean=np.log(mean)-logvar/2
                objective=np.sum(np.log(logvar)+(np.log(scene['observed_rss_linear'])-logmean)**2/logvar)
                maximum=max(maximum,abs(objective-est['objective']))
                require(np.isclose(objective,est['objective'],rtol=1e-9,atol=1e-8), "experiments/verify_budgeted_multisource.py:59 validation failed")
            require((path['incumbent'] is not None)==bool(accepted), "experiments/verify_budgeted_multisource.py:60 validation failed")
            best,last=reconstruct_selections(path['trace'])
            compare_values(path['incumbent'],best,'incumbent selection')
            compare_values(path['last'],last,'last selection')
        for start in first_starts[1:]:
            np.testing.assert_array_equal(start,first_starts[0])
        expected_rows=[dict(scene_id=raw['scene_id'],setting=raw['setting'],**r)
                       for path in raw['paths'].values()
                       for r in evaluate(path,truth,MultiSourceConfig(**cfg))]
        objectives=[r['objective'] for r in expected_rows if r['valid']]
        reference=min(objectives) if objectives else None
        for row in expected_rows:
            row['best_known_objective']=reference
            row['objective_miss']=bool(row['valid'] and row['objective']>reference+1e-5*(1+abs(reference)))
        compare_values(raw['rows'],expected_rows,'raw rows')
        for row in raw['rows']:
            path=raw['paths']['sdu' if row['method'].startswith('sdu') else row['method']]
            chosen=path['last'] if row['method']=='sdu_last' else path['incumbent']
            require(row['valid']==(chosen is not None), "experiments/verify_budgeted_multisource.py:68 validation failed")
            if chosen:
                pos=np.array(chosen['estimate']['positions'])
                cost=np.sum((truth[:,None,:]-pos[None,:,:])**2,axis=2)
                i,j=linear_sum_assignment(cost)
                require(np.isclose(np.sqrt(cost[i,j].mean()),row['rmse_m'],rtol=1e-12), "experiments/verify_budgeted_multisource.py:73 validation failed")
                gap=float(np.min(np.abs(np.linalg.norm(sensors[:,None]-pos[None,:],axis=2)-1.)))
                if gap<=.001:
                    near_floor.append(dict(scene_id=raw['scene_id'],setting=raw['setting'],
                                           method=row['method'],distance_to_floor_m=gap))
            raw_rows.append(row)
    require(evaluations==meta['actual_ml_evaluations'] and attempts==meta['actual_ml_attempts'], "experiments/verify_budgeted_multisource.py:75 validation failed")
    require(len(raw_rows)==meta['scenes']*len(meta['configs'])*4, "experiments/verify_budgeted_multisource.py:76 validation failed")
    require(instances=={(sid,setting) for sid in range(meta['scenes']) for setting in meta['configs']}, "experiments/verify_budgeted_multisource.py:77 validation failed")
    with (folder/'records.csv').open(newline='',encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    require(len(records)==len(raw_rows), "experiments/verify_budgeted_multisource.py:80 validation failed")
    indexed={(int(r['scene_id']),r['setting'],r['method']):r for r in records}
    require(len(indexed)==len(records), "experiments/verify_budgeted_multisource.py:82 validation failed")
    for raw in raw_rows:
        saved=indexed[(raw['scene_id'],raw['setting'],raw['method'])]
        require(saved.keys()==raw.keys(), "experiments/verify_budgeted_multisource.py:85 validation failed")
        for key,value in raw.items():
            if isinstance(value,float):
                require(np.isclose(float(saved[key]),value,equal_nan=True,rtol=1e-12,atol=1e-12), "experiments/verify_budgeted_multisource.py:88 validation failed")
            else:
                require(saved[key]==('' if value is None else str(value)), "experiments/verify_budgeted_multisource.py:90 validation failed")
    summaries,effects=summarize(raw_rows)
    with (folder/'summary.csv').open(newline='',encoding='utf-8') as f:
        saved_summaries=list(csv.DictReader(f))
    require(len(saved_summaries)==len(summaries),'summary row count')
    for saved,expected in zip(saved_summaries,summaries):
        require(saved.keys()==expected.keys(),'summary fields')
        for key,value in expected.items():
            if isinstance(value,str) or value is None:
                require(saved[key]==('' if value is None else value),'summary.'+key)
            else:
                require(np.isclose(float(saved[key]),value,rtol=1e-12,atol=1e-12),'summary.'+key)
    compare_values(json.loads((folder/'paired.json').read_text()),effects,'paired statistics')
    result=dict(status='verified',scene_settings=len(raw_rows)//4,method_records=len(raw_rows),
        actual_ml_evaluations=evaluations,actual_ml_attempts=attempts,max_objective_difference=maximum,
        checks='source hashes, unique instances, budgets, shared starts, bounds, reconstructed incumbent/last, independent moments and assignment RMSE, all row fields, summaries and paired CIs recalculated, raw input hashes',
        statistical_check_scope='recalculation using shared reporting helpers, not an independent statistical implementation',
        near_distance_floor=near_floor, floor_tolerance_m=.001,
        verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files+[folder/n for n in ('metadata.json','summary.csv','records.csv','paired.json','protocol.md')]})
    write_json(Path(report) if report is not None else folder/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('folder',type=Path)
    ap.add_argument('--report',type=Path,help='Write a new report without overwriting a frozen report')
    args=ap.parse_args(); verify(args.folder,args.report)
