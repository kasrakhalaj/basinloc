"""Budget-capped refinement comparison; truth is used only after policy execution."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.multisource import (MultiSourceConfig, EvaluationBudgetExceeded, SparseCandidateError,
    _replace_weak_grid_points, match_centers_to_reference, matched_position_errors,
    refine_ml_slsqp, regular_grid, sample_scene_latents, scene_from_latents, sparse_kmeans_initializer)
from src.research import paired_rmse_bootstrap, snapshot_sources, write_json
from experiments.multisource_resolution import binomial_interval


def policy(observed, sensors, cfg, seed, budget, strategy):
    """Run without access to truth. Strategies share their first start deterministically."""
    if strategy not in ('single','multistart','sdu') or budget < 1:
        raise ValueError('invalid strategy or budget')
    started=perf_counter(); sparse_s=0.; ml_s=0.; selection_s=0.
    spent=0; sparse_calls=0; attempted=0; trace=[]; accepted=[]; last=None
    grid=regular_grid(cfg); initial=None; previous=None; stop='attempt_limit'
    rng=np.random.default_rng(seed+700000)
    for step in range(1 if strategy=='single' else 7):
        if spent >= budget:
            stop='budget'; break
        t=perf_counter()
        if initial is None or strategy=='sdu':
            sparse_calls+=1
            try:
                initial=sparse_kmeans_initializer(observed,sensors,grid,cfg,seed+step)
            except SparseCandidateError as exc:
                sparse_s+=perf_counter()-t
                trace.append(dict(step=step,status='candidate_failure',message=str(exc),evaluations=0))
                last=None; stop='candidate_failure'; break
            sparse_s+=perf_counter()-t
        t=perf_counter()
        centers=initial.centers.copy()
        powers=np.full(cfg.n_sources,(cfg.power_low_mw+cfg.power_high_mw)/2)
        sigma=(cfg.shadow_sigma_low_db+cfg.shadow_sigma_high_db)/2
        if strategy=='multistart' and step:
            pool=grid[initial.mask]
            centers=pool[rng.choice(len(pool),cfg.n_sources,replace=False)].copy()
        if strategy=='sdu' and previous is not None:
            centers,_=match_centers_to_reference(centers,previous.positions)
            powers=previous.powers_mw.copy(); sigma=previous.shadow_sigma_db
        selection_s+=perf_counter()-t
        start=dict(positions=centers,powers_mw=powers,sigma_db=sigma)
        t=perf_counter(); attempted+=1
        try:
            est=refine_ml_slsqp(observed,sensors,centers,powers,sigma,cfg,evaluation_budget=budget-spent)
        except EvaluationBudgetExceeded as exc:
            spent+=exc.evaluations; ml_s+=perf_counter()-t
            trace.append(dict(step=step,status='budget',evaluations=exc.evaluations,start=start))
            stop='budget'; break
        ml_s+=perf_counter()-t; spent+=est.n_objective_evals
        record=dict(step=step,status='ok' if est.converged else 'ml_failure',start=start,
                    evaluations=est.n_objective_evals,estimate=asdict(est))
        trace.append(record)
        last=record if est.converged else None
        if est.converged:
            accepted.append(record)
        elif strategy!='multistart':
            stop='ml_failure'; break
        if strategy=='sdu':
            previous=est
            if step<6:
                t=perf_counter(); grid=_replace_weak_grid_points(grid,initial.weights,est.positions)
                selection_s+=perf_counter()-t
    best=min(accepted,key=lambda r:r['estimate']['objective']) if accepted else None
    return dict(strategy=strategy,trace=trace,last=last,incumbent=best,stop=stop,
                evaluations=spent,budget=budget,attempted_solves=attempted,sparse_calls=sparse_calls,
                sparse_s=sparse_s,ml_s=ml_s,selection_s=selection_s,runtime_s=perf_counter()-started)


def evaluate(path,truth,cfg):
    selections={'sdu_last':path['last'],'sdu_incumbent':path['incumbent']} if path['strategy']=='sdu' else {path['strategy']:path['incumbent']}
    rows=[]
    for method,chosen in selections.items():
        valid=chosen is not None
        err=float(np.sqrt(np.mean(matched_position_errors(truth,np.asarray(chosen['estimate']['positions']))**2))) if valid else None
        rows.append(dict(method=method,valid=valid,rmse_m=err,
            objective=chosen['estimate']['objective'] if valid else None,
            selected_step=chosen['step'] if valid else None,
            large_error=bool(valid and err>500),risk_score_m=err if valid else float(np.hypot(cfg.roi_width_m,cfg.roi_height_m)),
            candidate_failure=any(r['status']=='candidate_failure' for r in path['trace']),
            ml_failure=any(r['status']=='ml_failure' for r in path['trace']),
            budget_stop=path['stop']=='budget',
            **{k:path[k] for k in ('evaluations','budget','attempted_solves','sparse_calls','sparse_s','ml_s','selection_s','runtime_s')}))
    return rows


def settings(sweep):
    base=MultiSourceConfig(candidate_selection='spatial_nms',candidate_min_separation_cells=0.)
    if not sweep:
        return [('primary',base)]
    out=[('base',base)]
    for key,values in (('shadow_sigma_db',(2.,8.)),('n_sensors',(60,140)),('n_sources',(2,6)),
                       ('grid_points',(121,)),('ml_bounds_mode',('positive_only',))):
        out.extend((f'{key}={v}',replace(base,**{key:v})) for v in values)
    return out


def summarize(rows):
    summary=[]; effects=[]
    for setting in sorted({r['setting'] for r in rows}):
        for method in sorted({r['method'] for r in rows}):
            rr=[r for r in rows if r['setting']==setting and r['method']==method]
            good=[r for r in rr if r['valid']]; errors=np.array([r['rmse_m'] for r in good])
            failures=len(rr)-len(good); lo,hi=binomial_interval(failures,len(rr))
            summary.append(dict(setting=setting,method=method,n=len(rr),valid=len(good),failure_rate=failures/len(rr),
                failure_ci_low=lo,failure_ci_high=hi,conditional_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                conditional_p99_m=float(np.percentile(errors,99)) if len(errors) else None,
                max_error_m=float(errors.max()) if len(errors) else None,
                large_error_rate=sum(r['large_error'] for r in rr)/len(rr),
                failed_or_large_error_rate=sum(not r['valid'] or r['large_error'] for r in rr)/len(rr),
                risk_score_m=float(np.sqrt(np.mean([r['risk_score_m']**2 for r in rr]))),
                empirical_objective_miss_rate=sum(r.get('objective_miss',False) for r in rr)/len(rr),
                **{f'mean_{k}':float(np.mean([r[k] for r in rr])) for k in ('evaluations','runtime_s','sparse_calls','sparse_s','ml_s')},
                **{f'{k}_rate':sum(r[k] for r in rr)/len(rr) for k in ('candidate_failure','ml_failure','budget_stop')}))
        by={(r['scene_id'],r['method']):r for r in rows if r['setting']==setting}
        for a,b in (('sdu_incumbent','multistart'),('sdu_last','multistart'),('sdu_incumbent','sdu_last'),('sdu_incumbent','single')):
            pairs=[(by[(sid,a)],by[(sid,b)]) for sid in sorted({s for s,m in by})]
            good=[(x,y) for x,y in pairs if x['valid'] and y['valid']]
            na=sum(x['valid'] and not y['valid'] for x,y in pairs); nb=sum(y['valid'] and not x['valid'] for x,y in pairs)
            effects.append(dict(setting=setting,comparison=a+' minus '+b,
                primary=a=='sdu_incumbent' and b=='multistart',
                common_successful=paired_rmse_bootstrap([x['rmse_m'] for x,y in good],[y['rmse_m'] for x,y in good],n_boot=4000) if good else dict(n_pairs=0),
                risk_score=paired_rmse_bootstrap([x['risk_score_m'] for x,y in pairs],[y['risk_score_m'] for x,y in pairs],n_boot=4000),
                failure_difference=(nb-na)/len(pairs),a_only_valid=na,b_only_valid=nb,
                failure_discordance_p=binomtest(na,na+nb,.5).pvalue if na+nb else 1.))
    return summary,effects


def run(out_dir,scenes=100,budget=5000,phase='development',sweep=False):
    if scenes<1 or budget<1 or phase not in ('development','validation','exploratory'):
        raise ValueError('invalid sample, budget or phase')
    if phase=='validation' and (budget!=5000 or scenes!=1000 or sweep):
        raise ValueError('validation protocol requires 1000 scenes, budget 5000, no sweep')
    if sweep and phase!='exploratory':
        raise ValueError('sweeps must be labeled exploratory')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError('output directory must be empty')
    out_dir.mkdir(parents=True,exist_ok=True)
    seed={'development':4700911,'validation':5700911,'exploratory':6700911}[phase]
    conditions=settings(sweep)
    protocol=(ROOT/'docs/REFINEMENT_PROTOCOL.md').read_bytes()
    (out_dir/'protocol.md').write_bytes(protocol)
    meta=dict(status='running',phase=phase,scenes=scenes,budget=budget,seed=seed,
              configs={name:asdict(cfg) for name,cfg in conditions},provenance=snapshot_sources(ROOT,out_dir),
              timing='serial standalone paths, randomized order; last/incumbent share one path',
              scope='equal allocated ML budget, not equal total computational cost')
    write_json(out_dir/'metadata.json',meta)
    rows=[]; started=perf_counter(); actual_evals=0; actual_solves=0
    for sid in range(scenes):
        # Nested prefixes pair sensor/source-count sweeps; no evaluation truth enters policies.
        latents=sample_scene_latents(max(c.n_sensors for n,c in conditions),max(c.n_sources for n,c in conditions),np.random.default_rng(seed+17*sid))
        order=np.random.default_rng(seed+sid+900000).permutation(['single','multistart','sdu'])
        for name,cfg in conditions:
            scene=scene_from_latents(cfg,latents)
            paths={str(strategy):policy(scene.observed_rss_linear,scene.sensors,cfg,seed+100000+sid,budget,str(strategy)) for strategy in order}
            rr=[dict(scene_id=sid,setting=name,**r) for path in paths.values() for r in evaluate(path,scene.sources,cfg)]
            eligible=[r['objective'] for r in rr if r['valid']]
            reference=min(eligible) if eligible else None
            for row in rr:
                row['best_known_objective']=reference
                row['objective_miss']=bool(row['valid'] and row['objective']>reference+1e-5*(1+abs(reference)))
            rows.extend(rr)
            actual_evals+=sum(p['evaluations'] for p in paths.values())
            actual_solves+=sum(p['attempted_solves'] for p in paths.values())
            write_json(out_dir/f'scene_{sid:05d}_{name}.json',dict(scene_id=sid,setting=name,scene=asdict(scene),paths=paths,rows=rr))
        if (sid+1)%max(1,scenes//10)==0:
            print(f'{phase}: {sid+1}/{scenes} scenes',flush=True)
    summary,effects=summarize(rows)
    for name,data in (('records',rows),('summary',summary)):
        with (out_dir/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    write_json(out_dir/'paired.json',effects)
    meta.update(status='complete',elapsed_s=perf_counter()-started,actual_ml_evaluations=actual_evals,actual_ml_attempts=actual_solves)
    write_json(out_dir/'metadata.json',meta)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--scenes',type=int,default=100)
    ap.add_argument('--budget',type=int,default=5000)
    ap.add_argument('--phase',choices=('development','validation','exploratory'),default='development')
    ap.add_argument('--sweep',action='store_true')
    args=ap.parse_args(); run(args.out_dir,args.scenes,args.budget,args.phase,args.sweep)
