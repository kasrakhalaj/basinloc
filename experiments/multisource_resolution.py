"""Structural threshold analysis and fixed-policy, fresh-scene multi-source test.

This is an explicitly modified-method study, not the authors' private code.
No parameter or returned point is selected using ground-truth error.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.large_scale_sampling_study import _write_csv
from src.multisource import (MultiSourceConfig, SparseCandidateError, _replace_weak_grid_points,
    match_centers_to_reference, matched_position_errors, refine_ml_slsqp, regular_grid,
    sample_scene_latents, scene_from_latents, sparse_kmeans_initializer)
from src.research import paired_rmse_bootstrap, snapshot_sources, write_json

POLICIES = ('strict_eq23', 'positive_top2k', 'spatial_nms')


def ideal_threshold(powers, grid_points):
    """Exact sample-std formula for K positive powers and N-K zeros."""
    p = np.asarray(powers, float)
    if p.ndim < 1 or grid_points <= 1 or p.shape[-1] > grid_points or np.any(p <= 0):
        raise ValueError('positive powers and N >= K, N > 1 required')
    variance = (np.sum(p*p, axis=-1) - np.sum(p, axis=-1)**2/grid_points)/(grid_points-1)
    return np.max(p, axis=-1) - np.sqrt(np.maximum(variance, 0.))


def binomial_interval(successes, n):
    if n == 0:
        return [None, None]
    ci = binomtest(int(successes), int(n)).proportion_ci(confidence_level=.95, method='wilson')
    return [float(ci.low), float(ci.high)]


def ideal_audit(trials=100000, seed=2650907):
    rows=[]
    for k in (2,3,6):
        # Reuse powers across N: isolates the effect of zero padding.
        p=np.random.default_rng(seed+k).uniform(2000,4000,size=(trials,k))
        for n in (121,441):
            threshold=ideal_threshold(p,n)
            counts=np.sum(p>=threshold[:,None],axis=1)
            passed=int(np.sum(counts==k))
            rows.append(dict(k=k,n=n,trials=trials,retains_all=passed,retention_rate=passed/trials,
                retention_ci95=binomial_interval(passed,trials),
                count_histogram={str(i):int(np.sum(counts==i)) for i in range(1,k+1)}))
    p=np.array([3800.,3000.,2200.])
    return dict(seed=seed,settings=rows,counterexample=dict(powers_mw=p,grid_points=441,
                threshold_mw=float(ideal_threshold(p,441)),
                retained=int(np.sum(p>=ideal_threshold(p,441)))),
                equation='std^2 = (sum(p_k^2) - sum(p_k)^2/N)/(N-1); all retained iff max(p)-min(p) <= std')


def trace_policy(scene, cfg, algorithm_seed, iterations=7):
    """One full trajectory shared by SR-ML, last, and incumbent summaries."""
    grid=regular_grid(cfg)
    powers=np.full(cfg.n_sources,(cfg.power_low_mw+cfg.power_high_mw)/2)
    sigma=(cfg.shadow_sigma_low_db+cfg.shadow_sigma_high_db)/2
    previous=None
    trace=[]
    for i in range(iterations):
        started=perf_counter()
        try:
            init=sparse_kmeans_initializer(scene.observed_rss_linear,scene.sensors,grid,cfg,algorithm_seed+i)
        except SparseCandidateError as exc:
            trace.append(dict(iteration=i+1,status='candidate_failure',message=str(exc),
                              candidate_count=exc.candidate_count,nonzero_count=exc.nonzero_count,
                              threshold=exc.threshold,runtime_s=perf_counter()-started))
            break
        centers=init.centers
        if previous is not None:
            centers,_=match_centers_to_reference(centers,previous.positions)
        est=refine_ml_slsqp(scene.observed_rss_linear,scene.sensors,centers,powers,sigma,cfg)
        # Truth is consulted only after the estimator is complete.
        errors=matched_position_errors(scene.sources,est.positions) if np.all(np.isfinite(est.positions)) else np.full(cfg.n_sources,np.nan)
        trace.append(dict(iteration=i+1,status='ok' if est.converged else 'ml_failure',
            message=est.status_msg,objective=est.objective,positions=est.positions,
            powers_mw=est.powers_mw,sigma_db=est.shadow_sigma_db,
            rmse_m=float(np.sqrt(np.mean(errors**2))),
            candidate_count=int(init.mask.sum()),nonzero_count=init.nonzero_count,threshold=init.threshold,
            sparse_iterations=init.solver_iterations,runtime_s=perf_counter()-started))
        if not est.converged:
            break
        previous=est
        powers=est.powers_mw.copy()
        sigma=est.shadow_sigma_db
        if i+1 < iterations:
            grid=_replace_weak_grid_points(grid,init.weights,est.positions)
    return trace


def summarize_trajectory(trace, policy, cfg, iterations=7):
    accepted=[r for r in trace if r['status']=='ok']
    # Incumbent selection uses objective only. Ground truth cannot choose the row.
    chosen={'sr_ml':trace[0] if trace[0]['status']=='ok' else None,
            'sdu_last':trace[-1] if len(trace)==iterations and trace[-1]['status']=='ok' else None,
            'sdu_incumbent':min(accepted,key=lambda r:r['objective']) if accepted else None}
    complete=len(trace)==iterations and all(r['status']=='ok' for r in trace)
    outputs=[]
    for variant,row in chosen.items():
        valid=row is not None
        outputs.append(dict(method=policy+'_'+variant,policy=policy,variant=variant,
            valid=valid,complete_path=complete,retained_after_later_failure=bool(valid and not complete and variant=='sdu_incumbent'),
            chosen_iteration=row['iteration'] if valid else None,objective=row['objective'] if valid else None,
            rmse_m=row['rmse_m'] if valid else None,
            worst_roi_loss_score_m=row['rmse_m'] if valid else float(np.hypot(cfg.roi_width_m,cfg.roi_height_m)),
            runtime_s=trace[0]['runtime_s'] if variant=='sr_ml' else sum(r['runtime_s'] for r in trace),
            ml_solves=sum('objective' in r for r in (trace[:1] if variant=='sr_ml' else trace)),
            n_objective_increases=sum(b['objective'] > a['objective']+1e-7*(1+abs(a['objective'])) for a,b in zip(accepted,accepted[1:]))))
    return outputs


def worker(task):
    sid,seed,bounds=task
    cfg=MultiSourceConfig(ml_bounds_mode=bounds)
    scene_seed=seed+17*sid
    algorithm_seed=seed+100000+sid
    latents=sample_scene_latents(cfg.n_sensors,cfg.n_sources,np.random.default_rng(scene_seed))
    scene=scene_from_latents(cfg,latents)
    traces={}
    rows=[]
    for policy in POLICIES:
        chosen=replace(cfg,candidate_selection='paper_eq23' if policy=='strict_eq23' else 'spatial_nms',
                       candidate_min_separation_cells=0. if policy=='positive_top2k' else 1.)
        trace=trace_policy(scene,chosen,algorithm_seed)
        traces[policy]=trace
        rows.extend(dict(scene_id=sid,**r) for r in summarize_trajectory(trace,policy,chosen))
    return dict(scene_id=sid,scene_seed=scene_seed,algorithm_seed=algorithm_seed,
                scene=asdict(scene),latents=asdict(latents),traces=traces,rows=rows)


def summarize(rows):
    summaries=[]
    for method in sorted({r['method'] for r in rows}):
        rr=[r for r in rows if r['method']==method]
        good=[r for r in rr if r['valid']]
        errors=np.array([r['rmse_m'] for r in good])
        failure=len(rr)-len(good)
        score=np.array([r['worst_roi_loss_score_m'] for r in rr])
        lo,hi=binomial_interval(failure,len(rr))
        summaries.append(dict(method=method,n=len(rr),valid=len(good),failure_rate=failure/len(rr),
            failure_ci95_low=lo,failure_ci95_high=hi,
            conditional_ensemble_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            conditional_ensemble_rrmse=float(np.sqrt(np.mean(errors**2)))/2000 if len(errors) else None,
            conditional_p99_m=float(np.percentile(errors,99)) if len(errors) else None,
            worst_roi_loss_score_m=float(np.sqrt(np.mean(score**2))),
            retained_after_later_failure=sum(r['retained_after_later_failure'] for r in rr),
            trajectories_with_objective_increases=sum(r['n_objective_increases']>0 for r in rr),
            mean_runtime_s=float(np.mean([r['runtime_s'] for r in rr]))))
    comparisons=[('spatial_nms_sr_ml','positive_top2k_sr_ml'),
                 ('spatial_nms_sdu_last','spatial_nms_sr_ml'),
                 ('spatial_nms_sdu_incumbent','spatial_nms_sr_ml'),
                 ('spatial_nms_sdu_incumbent','spatial_nms_sdu_last')]
    paired=[]
    by={(r['scene_id'],r['method']):r for r in rows}
    for a,b in comparisons:
        pairs=[(by[(sid,a)],by[(sid,b)]) for sid in sorted({r['scene_id'] for r in rows})]
        both=[(x,y) for x,y in pairs if x['valid'] and y['valid']]
        effect=paired_rmse_bootstrap([x['rmse_m'] for x,y in both],[y['rmse_m'] for x,y in both],n_boot=4000) if both else dict(n_pairs=0)
        score=paired_rmse_bootstrap([x['worst_roi_loss_score_m'] for x,y in pairs],
                                    [y['worst_roi_loss_score_m'] for x,y in pairs],n_boot=4000)
        n_a_only=sum(x['valid'] and not y['valid'] for x,y in pairs)
        n_b_only=sum(y['valid'] and not x['valid'] for x,y in pairs)
        paired.append(dict(comparison=a+' minus '+b,common_successful_effect=effect,
            all_scene_worst_roi_score_effect=score,a_only_valid=n_a_only,b_only_valid=n_b_only,
            failure_mcnemar_exact_p=float(binomtest(n_a_only,n_a_only+n_b_only,.5).pvalue) if n_a_only+n_b_only else 1.,
            scope='primary comparison is spatial_nms_sr_ml vs positive_top2k_sr_ml; others are secondary exploratory contrasts'))
    return summaries,paired


def run(out_dir,scenes=1000,workers=4,seed=2650907,bounds='generation_box'):
    if scenes <= 0 or workers <= 0:
        raise ValueError('scenes/workers must be positive')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError('choose an empty output directory')
    out_dir.mkdir(parents=True,exist_ok=True)
    meta=dict(status='running',scenes=scenes,seed=seed,workers=workers,
              config=asdict(MultiSourceConfig(ml_bounds_mode=bounds)),provenance=snapshot_sources(ROOT,out_dir),
              protocol='docs/FULL_RUN_PROTOCOL_2026-09-07.md',
              failure_score='ROI diagonal imputed only in worst-ROI loss score; not actual estimator RMSE',
              scope='fresh fixed-condition experiment; not the full 5000-trial-per-setting published simulation')
    write_json(out_dir/'metadata.json',meta)
    write_json(out_dir/'ideal_threshold.json',ideal_audit())
    started=perf_counter()
    rows=[]
    tasks=[(sid,seed,bounds) for sid in range(scenes)]
    def consume(results):
        for i,result in enumerate(results,1):
            write_json(out_dir/f'scene_{result["scene_id"]:05d}.json',result)
            rows.extend(result['rows'])
            if i % max(1,scenes//10)==0:
                print(f'Multi-source {bounds}: {i}/{scenes} scenes',flush=True)
    if workers==1:
        consume(map(worker,tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(worker,tasks))
    summary,paired=summarize(rows)
    _write_csv(out_dir/'records.csv',rows)
    _write_csv(out_dir/'summary.csv',summary)
    write_json(out_dir/'paired.json',paired)
    # SR-ML/last/incumbent reuse each trajectory; count actual work only once.
    meta.update(status='complete',elapsed_s=perf_counter()-started,
                actual_ml_solves=sum(r['ml_solves'] for r in rows if r['variant']=='sdu_last'))
    write_json(out_dir/'metadata.json',meta)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--scenes',type=int,default=1000)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--seed',type=int,default=2650907)
    ap.add_argument('--bounds',choices=['generation_box','positive_only'],default='generation_box')
    args=ap.parse_args()
    run(args.out_dir,args.scenes,args.workers,args.seed,args.bounds)
