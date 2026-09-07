"""Independent review diagnostics; does not modify project source or old results."""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import warnings
from dataclasses import replace
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
from src.anchors import generate_anchors, generate_target
from src.geometry import GeoConfig
from src.candidates import prescreen_rssi, evaluate_rssi_costs
from src.clustering import cluster_candidates, select_best_cluster_members
from src.crlb import rssi_crlb, rssi_fim_position
from src.initializers import hu_two_step_estimator
from src.propagation import RssiParams, MeasurementConfig, rssi_mean
from src.solver import SolverConfig, solve_localization, objective, gradient, hessian
from src.multisource import (MultiSourceConfig, simulate_scene, estimate_multisource,
    SparseCandidateError, matched_position_errors, refine_ml_slsqp,
    fenton_wilkinson_terms)

GEO = GeoConfig(extent_e_m=5000, extent_n_m=5000)

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))

def stored_results():
    output = {}
    for name in ('large_scale_1000x6', 'low_budget_10cand_1000x6', 'test_quick_run'):
        directory = ROOT / 'results' / name
        rows = read_csv(directory / 'records.csv')
        keys = [(int(r['scene_id']), float(r['sigma_db']), r['method']) for r in rows]
        by = dict(zip(keys, rows))
        summaries = []
        mismatches = []
        for s in read_csv(directory / 'summary.csv'):
            sigma, method = float(s['sigma_db']), s['method']
            rr = [r for r in rows if float(r['sigma_db']) == sigma and r['method'] == method]
            e = np.array([float(r['error_m']) for r in rr])
            actual = rmse(e)
            if abs(actual - float(s['rmse_m'])) > .00501:
                mismatches.append((sigma, method, actual, s['rmse_m']))
            summaries.append(dict(sigma=sigma, method=method, rmse_m=actual,
                max_error_m=float(e.max()), p99_m=float(np.percentile(e, 99)),
                failures=sum(r['converged'] != 'True' for r in rr),
                boundary_pct=100*np.mean([r['boundary_hit']=='True' for r in rr]),
                errors_over_1m=int(np.sum(e>1)), errors_over_1000m=int(np.sum(e>1000)),
                top1_share_sse=float(np.max(e*e)/np.sum(e*e)),
                top5_share_sse=float(np.sort(e*e)[-5:].sum()/np.sum(e*e))))
        paired = []
        for sigma in sorted({float(r['sigma_db']) for r in rows}):
            for a, b in [('lhs_top3','uniform_top3'), ('uniform_kmeans3','uniform_top3'),
                         ('lhs_kmeans3','lhs_top3'), ('lhs_kmeans_mean3','lhs_kmeans3')]:
                ids = sorted({int(r['scene_id']) for r in rows if float(r['sigma_db'])==sigma})
                ea = np.array([float(by[i,sigma,a]['error_m']) for i in ids])
                eb = np.array([float(by[i,sigma,b]['error_m']) for i in ids])
                oa = np.array([float(by[i,sigma,a]['objective']) for i in ids])
                ob = np.array([float(by[i,sigma,b]['objective']) for i in ids])
                rng = np.random.default_rng(9072026)
                idx = rng.integers(len(ids),size=(4000,len(ids)))
                delta = np.sqrt(np.mean(ea[idx]**2,axis=1))-np.sqrt(np.mean(eb[idx]**2,axis=1))
                paired.append(dict(sigma=sigma, a=a,b=b, delta_rmse_m=rmse(ea)-rmse(eb),
                    paired_bootstrap_95ci_m=np.quantile(delta,[.025,.975]).tolist(),
                    objective_wins=int(np.sum(oa<ob-1e-5)),objective_losses=int(np.sum(ob<oa-1e-5))))
        output[name] = dict(rows=len(rows), unique_keys=len(by),
            actual_total_solves=sum(int(r['n_solves']) for r in rows),
            summary_rmse_mismatches=mismatches, summary=summaries, paired=paired,
            records_sha256=hashlib.sha256((directory/'records.csv').read_bytes()).hexdigest())
    return output

def numerical_checks():
    rng=np.random.default_rng(903)
    derivative=[]
    for loss in ('squared','huber'):
        eg=[];eh=[]
        for _ in range(100):
            anchors=rng.uniform(-2500,2500,(6,2)); p=rng.uniform(-2000,2000,2)
            x=p+rng.normal(0,200,2); z=rssi_mean(np.linalg.norm(anchors-p,axis=1),-30,3)+rng.normal(0,4,6)
            cfg=SolverConfig(geo=GEO,loss=loss); step=.001
            gn=[];hn=[]
            for j in range(2):
                v=np.eye(2)[j]*step
                gn.append((objective(x+v,z,anchors,cfg,4)-objective(x-v,z,anchors,cfg,4))/(2*step))
                hn.append((gradient(x+v,z,anchors,cfg,4)-gradient(x-v,z,anchors,cfg,4))/(2*step))
            ga=gradient(x,z,anchors,cfg,4);ha=hessian(x,z,anchors,cfg,4)
            eg.append(float(np.linalg.norm(ga-gn)/max(np.linalg.norm(ga),1e-12)))
            eh.append(float(np.linalg.norm(ha-np.array(hn).T)/max(np.linalg.norm(ha),1e-12)))
        derivative.append(dict(loss=loss,points=100,max_gradient_relative_error=max(eg),max_hessian_relative_error=max(eh)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        c=cluster_candidates(np.ones((30,2)),3,seed=1)
        cluster_sizes=c.sizes().tolist()
        try:
            select_best_cluster_members(np.ones((30,2)),np.ones(30),c)
            empty_cluster_error=None
        except Exception as exc:
            empty_cluster_error=str(exc)
        zero_fim=rssi_fim_position(np.zeros(2),np.array([[1,0],[-1,0],[0,1],[0,-1]]),0,3)
        zero_degenerate=rssi_crlb(np.array([0.,0.]),np.array([[1,0],[2,0],[3,0]]),0,0)
    anchors=np.array([[0.,0.],[1000,0],[0,1000]])
    z=np.array([-60.,-60.,-60.]); cfg=SolverConfig(geo=GEO)
    c_at_anchor=evaluate_rssi_costs(anchors[:1],z,anchors,RssiParams(sigma_db=4))[0]
    s_at_anchor=objective(anchors[0],z,anchors,cfg,4)
    # A concrete Euclidean assignment whose SSE is not minimal.
    for _ in range(10000):
        truth=rng.uniform(0,100,(3,2));est=rng.uniform(0,100,(3,2))
        d=np.linalg.norm(truth[:,None]-est[None,:],axis=2)
        r,c=linear_sum_assignment(d); r2,c2=linear_sum_assignment(d*d)
        if np.sum(d[r,c]**2)>np.sum(d[r2,c2]**2)+1:
            matching=dict(truth=truth.tolist(),est=est.tolist(),current_rmse=rmse(d[r,c]),minimum_squared_assignment_rmse=rmse(d[r2,c2]))
            break
    mc=MultiSourceConfig(n_sources=2,n_sensors=4,grid_points=25,ml_bounds_mode='positive_only')
    invalid=refine_ml_slsqp(np.ones(4),np.array([[0,0],[100,0],[0,100],[100,100]]),np.array([[25,25],[75,75]]),np.array([2500,3000]),1000,mc)
    return dict(derivatives=derivative,duplicate_clusters_sizes=cluster_sizes,
        duplicate_cluster_selection_error=empty_cluster_error,zero_fim=zero_fim.tolist(),
        zero_noise_beta_zero_degenerate_bound=zero_degenerate.rmse_bound_m,
        prescreen_anchor_objective=float(c_at_anchor),solver_anchor_objective=float(s_at_anchor),
        matching_counterexample=matching,invalid_ml_plateau=dict(converged=invalid.converged,objective=invalid.objective),
        warnings=sorted({str(x.message) for x in w}))

def hu_and_replay():
    hu={s:[] for s in (0,2,4,6,8,10)};clipped={s:[] for s in hu}; outside={s:0 for s in hu}
    for i in range(1000):
        seed=84200+17*i
        anchors=generate_anchors(6,GEO,seed=seed,min_separation_m=250)
        truth=generate_target(GEO,seed=seed+1,margin_frac=.1)
        eps=np.random.default_rng(seed+2).standard_normal(6)
        mean=rssi_mean(np.linalg.norm(anchors-truth,axis=1),-30,3)
        for s in hu:
            p=hu_two_step_estimator(mean+s*eps,anchors,-30,3,sigma_db=s)
            hu[s].append(np.linalg.norm(p-truth));clipped[s].append(np.linalg.norm(GEO.clip(p)-truth));outside[s]+=int(not GEO.contains(p))
    out=[dict(sigma=s,raw_rmse_m=rmse(hu[s]),roi_projected_rmse_m=rmse(clipped[s]),raw_outside_roi_count=outside[s]) for s in hu]
    records=read_csv(ROOT/'results/large_scale_1000x6/records.csv')
    targets=sorted([r for r in records if r['method']=='lhs_top3' and float(r['sigma_db'])==0],key=lambda r:-float(r['error_m']))[:8]
    replay=[]
    for row in targets:
        i=int(row['scene_id']);seed=84200+17*i
        anchors=generate_anchors(6,GEO,seed=seed,min_separation_m=250); truth=generate_target(GEO,seed=seed+1)
        z=rssi_mean(np.linalg.norm(anchors-truth,axis=1),-30,3)
        cand=prescreen_rssi(z,anchors,RssiParams(sigma_db=0),geo=GEO,seed=84200+100000+i)
        cfg=SolverConfig(geo=GEO,position_bounded=True);meas=MeasurementConfig(rssi=RssiParams(sigma_db=0))
        solves=[solve_localization(z,anchors,cfg,meas,x0=p) for p in cand.points[cand.survivor_idx[:3]]]
        best=min((r for r in solves if r.converged),key=lambda r:r.objective)
        replay.append(dict(scene=i,stored_error=float(row['error_m']),current_error=best.error_vs(truth),
            stored_objective=float(row['objective']),current_objective=best.objective,
            gradient_norm=float(np.linalg.norm(gradient(best.position,z,anchors,cfg,0))),
            hessian_eigenvalues=np.linalg.eigvalsh(hessian(best.position,z,anchors,cfg,0)).tolist(),
            boundary_hit=best.boundary_hit))
    # Reproduce status=0 / converged=False at a relaxed ROI boundary.
    i=258; seed=84200+17*i
    anchors=generate_anchors(6,GEO,seed=seed,min_separation_m=250)
    truth=generate_target(GEO,seed=seed+1)
    rssi=RssiParams(sigma_db=2)
    z=rssi_mean(np.linalg.norm(anchors-truth,axis=1),-30,3)+2*np.random.default_rng(seed+2).standard_normal(6)
    cand=prescreen_rssi(z,anchors,rssi,geo=GEO,seed=84200+100000+i)
    center=cand.survivors[0]
    direction=np.linalg.eigh(rssi_fim_position(center,anchors,2,3))[1][:,0]
    starts=GEO.clip(np.array([center,center+400*direction,center-400*direction]))
    cfg=SolverConfig(geo=GEO,position_bounded=True)
    results=[solve_localization(z,anchors,cfg,MeasurementConfig(rssi=rssi),x0=p) for p in starts]
    boundary_replay=[dict(status=r.status,converged=r.converged,
        bound_violation_m=r.bound_violation_m,objective=r.objective,message=r.status_msg) for r in results]
    return dict(hu=out,replayed_worst_noiseless_top3=replay,
        relaxed_boundary_scene_258_sigma2_geometry3=boundary_replay)

def multi_checks():
    from experiments.diagnose_multisource_sparse import _reference_bcs_monte_carlo, _ideal_power_range_audit
    cfg=MultiSourceConfig()
    ideal=_ideal_power_range_audit(cfg,20000); bcs=_reference_bcs_monte_carlo(cfg,20)
    rows=[]
    for i in range(8):
        cfg=MultiSourceConfig(candidate_selection='spatial_nms',sdu_iterations=3)
        scene=simulate_scene(cfg,np.random.default_rng(90700+i))
        for count in (1,3):
            try:
                e=estimate_multisource(scene.observed_rss_linear,scene.sensors,cfg,iterations=count,seed=91700+i)
                rows.append(dict(scene=i,iterations=count,valid=True,converged=e.converged,
                    rmse_m=rmse(matched_position_errors(scene.sources,e.positions)),
                    objective=e.objective,objective_history=e.ml_objective_history,
                    powers_mw=e.powers_mw.tolist(),sigma_db=e.shadow_sigma_db))
            except SparseCandidateError as exc:
                rows.append(dict(scene=i,iterations=count,valid=False,failure=str(exc)))
    return dict(ideal_threshold=ideal,bcs_20_scenes=bcs,nms_smoke_8_scenes=rows)

def main():
    versions={x:metadata.version(x) for x in ('numpy','scipy','cyipopt','pytest')}
    result=dict(python=sys.version,versions=versions,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('src','experiments','tests') for p in sorted((ROOT/folder).glob('*.py'))}
    for name,fn in [('stored',stored_results),('numerical',numerical_checks),('replay',hu_and_replay),('multisource',multi_checks)]:
        print('Running',name,flush=True)
        result[name]=fn()
        (OUT/'review_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Saved review_checks.json',flush=True)

if __name__=='__main__':
    main()
