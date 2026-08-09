"""Primary fixed-geometry Monte Carlo and common-vs-link-NLOS experiment.

Modes 1/3 are evaluated against their ordinary CRLB under the matched model.
Modes 2/4 report boundary regimes separately; no free CRLB is presented as a
universal constrained-ensemble bound. All estimators receive the same good start so
this experiment measures statistical behavior, not global-search luck.
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from src.anchors import generate_anchors
from src.crlb import (constrained_crlb, mixture_bound, range_crlb,
                      range_fim_augmented, rssi_crlb, rssi_fim_augmented)
from src.geometry import DEFAULT_GEO
from src.propagation import (MeasurementConfig, RangeParams, RssiParams,
    simulate_range_measurements_link_biases, simulate_rssi_measurements)
from src.solver import SolverConfig, solve_localization

SEED = 260809
N_ANCHORS = 10
P_TRUE = np.array([1200.0, -3400.0])
ANCHORS = generate_anchors(N_ANCHORS, DEFAULT_GEO, seed=SEED)
RSSI = RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0)
RANGE = RangeParams(sigma_d_m=30.0)
MEAS = MeasurementConfig(rssi=RSSI, range_=RANGE)
GOOD_START = P_TRUE + np.array([100.0, -100.0])


def _summary(errors: list[float], failures: int, attempted: int) -> dict:
    values = np.asarray(errors, float)
    return {"n_attempted": attempted, "n_converged": len(values), "n_failed": failures,
            "failure_rate": failures/attempted, "rmse_m": float(np.sqrt(np.mean(values**2))),
            "median_error_m": float(np.median(values)),
            "p90_error_m": float(np.quantile(values, .9)),
            "p95_error_m": float(np.quantile(values, .95))}


def _bias_variance_decomposition(estimates: list[np.ndarray]) -> dict:
    positions=np.asarray(estimates,float); delta=positions-P_TRUE
    bias_vector=np.mean(delta,axis=0); centered=delta-bias_vector
    covariance=centered.T@centered/len(centered)
    rmse_sq=float(np.mean(np.sum(delta**2,axis=1)))
    trace=float(np.trace(covariance)); bias_sq=float(bias_vector@bias_vector)
    return {"bias_vector_m":bias_vector.tolist(),"bias_norm_m":float(np.linalg.norm(bias_vector)),
            "covariance_m2":covariance.tolist(),"trace_covariance_m2":trace,
            "bias_squared_m2":bias_sq,"rmse_squared_m2":rmse_sq,
            "trace_cov_plus_bias_squared_m2":trace+bias_sq,
            "decomposition_residual_m2":rmse_sq-(trace+bias_sq)}


def _bootstrap_rmse_ci(errors: list[float], seed: int) -> list[float]:
    values=np.asarray(errors,float); rng=np.random.default_rng(seed)
    samples=rng.choice(values,(2000,len(values)),replace=True)
    return np.quantile(np.sqrt(np.mean(samples**2,axis=1)),[.025,.975]).tolist()


def _paired_mean_ci(a: list[float], b: list[float], seed: int) -> dict:
    a,b=np.asarray(a,float),np.asarray(b,float); keep=np.isfinite(a)&np.isfinite(b)
    diff=a[keep]-b[keep]; rng=np.random.default_rng(seed)
    boot=np.mean(rng.choice(diff,(2000,len(diff)),replace=True),axis=1)
    return {"mean_difference_m":float(np.mean(diff)),
            "bootstrap_95_ci_m":np.quantile(boot,[.025,.975]).tolist(),
            "paired_trials":int(len(diff))}


def _at_boundary(value: float, lower: float, upper: float) -> bool:
    tolerance = max(1e-6, 1e-3*(upper-lower))
    return abs(value-lower) <= tolerance or abs(value-upper) <= tolerance


def _clean_study(n_trials: int, rng: np.random.Generator) -> tuple[dict, dict[str,list[float]]]:
    output, cumulative = {}, {}
    for mode in (1, 3):
        cfg = SolverConfig(mode=mode, geo=DEFAULT_GEO)
        errors, estimates, curve, failures = [], [], [], 0
        for _ in range(n_trials):
            if mode == 1:
                z = simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI, rng)
            else:
                z = np.linalg.norm(ANCHORS-P_TRUE, axis=1) + rng.normal(0, RANGE.sigma_d_m, N_ANCHORS)
            result = solve_localization(z, ANCHORS, cfg, MEAS, x0=GOOD_START)
            if result.converged:
                estimates.append(result.position.copy())
                errors.append(float(np.linalg.norm(result.position-P_TRUE)))
            else:
                failures += 1
            curve.append(float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan"))
        bound = (rssi_crlb(P_TRUE, ANCHORS, RSSI.sigma_db, RSSI.beta)
                 if mode == 1 else range_crlb(P_TRUE, ANCHORS, RANGE.sigma_d_m))
        output[f"mode_{mode}"] = {**_summary(errors, failures, n_trials),
                                  "bias_variance":_bias_variance_decomposition(estimates),
                                  "rmse_bootstrap_95_ci_m":_bootstrap_rmse_ci(errors,SEED+mode),
                                  "crlb_rmse_m": bound.rmse_bound_m,
                                  "rmse_over_crlb": float(np.sqrt(np.mean(np.square(errors)))/bound.rmse_bound_m)}
        cumulative[f"mode_{mode}"] = curve
    return output, cumulative


def _rssi_sigma_sweep(n_trials: int) -> list[dict]:
    rows=[]
    for index,sigma in enumerate((0.1,0.25,0.5,1.0,2.0,3.0,4.0,6.0,8.0,10.0)):
        rng=np.random.default_rng(SEED+10_000+index)
        params=RssiParams(p0_dbm=RSSI.p0_dbm,beta=RSSI.beta,sigma_db=sigma)
        meas=MeasurementConfig(rssi=params,range_=RANGE); cfg=SolverConfig(mode=1,geo=DEFAULT_GEO)
        estimates=[]; failures=0
        for _ in range(n_trials):
            z=simulate_rssi_measurements(P_TRUE,ANCHORS,params,rng)
            result=solve_localization(z,ANCHORS,cfg,meas,x0=GOOD_START)
            if result.converged: estimates.append(result.position.copy())
            else: failures+=1
        decomposition=_bias_variance_decomposition(estimates)
        rmse=float(np.sqrt(decomposition["rmse_squared_m2"]))
        bound=rssi_crlb(P_TRUE,ANCHORS,sigma,RSSI.beta).rmse_bound_m
        rows.append({"sigma_db":sigma,"n_attempted":n_trials,"n_failed":failures,
                     "rmse_m":rmse,"crlb_rmse_m":bound,"rmse_over_crlb":rmse/bound,
                     "bias_variance":decomposition})
    return rows


def _range_nlos_study(n_trials: int, rng: np.random.Generator) -> dict:
    configs = {
        "mode3_ls_b0": SolverConfig(mode=3, geo=DEFAULT_GEO, loss="squared"),
        "mode3_huber_b0": SolverConfig(mode=3, geo=DEFAULT_GEO, loss="huber"),
        "mode4_ls_common_b": SolverConfig(mode=4, geo=DEFAULT_GEO, loss="squared", b_max_m=200),
        "mode4_huber_common_b": SolverConfig(mode=4, geo=DEFAULT_GEO, loss="huber", b_max_m=200),
    }
    records = {condition:{name:{"errors":[],"paired":[],"failures":0,"boundary":0,"b":[]}
                         for name in configs} for condition in ("common_0m","common_40m","link_specific")}
    distances = np.linalg.norm(ANCHORS-P_TRUE,axis=1)
    for _ in range(n_trials):
        noise = rng.normal(0,RANGE.sigma_d_m,N_ANCHORS)
        observations = {"common_0m": distances+noise, "common_40m": distances+40+noise}
        mask = rng.random(N_ANCHORS) < .3
        link_bias = np.zeros(N_ANCHORS); link_bias[mask] = rng.exponential(100.0, mask.sum())
        observations["link_specific"] = distances+link_bias+noise
        for condition,z in observations.items():
            for name,cfg in configs.items():
                result=solve_localization(z,ANCHORS,cfg,MEAS,x0=GOOD_START)
                cell=records[condition][name]
                if not result.converged:
                    cell["failures"] += 1; cell["paired"].append(float("nan")); continue
                error=float(np.linalg.norm(result.position-P_TRUE))
                cell["errors"].append(error); cell["paired"].append(error)
                if "b" in result.params:
                    b=float(result.params["b"]); cell["b"].append(b)
                    cell["boundary"] += int(_at_boundary(b,0,200))
    summaries={}
    for condition,estimators in records.items():
        summaries[condition]={}
        for name,cell in estimators.items():
            summary=_summary(cell["errors"],cell["failures"],n_trials)
            if cell["b"]:
                summary.update(boundary_hit_rate=cell["boundary"]/len(cell["b"]),
                               mean_b_hat_m=float(np.mean(cell["b"])))
            summaries[condition][name]=summary
        baseline=estimators["mode3_ls_b0"]["paired"]
        condition_index=("common_0m","common_40m","link_specific").index(condition)
        summaries[condition]["paired_mean_error_vs_mode3_ls"]={
            name:_paired_mean_ci(cell["paired"],baseline,SEED+100*condition_index+j)
            for j,(name,cell) in enumerate(estimators.items())
        }

    free=range_crlb(P_TRUE,ANCHORS,RANGE.sigma_d_m,joint_bias=True)
    pinned=constrained_crlb(range_fim_augmented(P_TRUE,ANCHORS,RANGE.sigma_d_m),
                            ("x","y","b"),("b",))
    for condition in ("common_0m","common_40m"):
        rate=summaries[condition]["mode4_ls_common_b"]["boundary_hit_rate"]
        summaries[condition]["mode4_bound_analysis"]={
            "ordinary_free_augmented_crlb_m":free.rmse_bound_m,
            "active_set_local_equality_benchmark_m":pinned.rmse_bound_m,
            "observed_boundary_hit_rate":rate,
            "descriptive_mixture_bound_m":mixture_bound(free.rmse_bound_m,pinned.rmse_bound_m,rate),
            "warning":"descriptive regime mixture using a local equality-constrained active-set benchmark; not a formal inequality-constrained CRLB"}
    summaries["link_specific"]["crlb_status"] = (
        "not reported: common-bias likelihood is misspecified under anchor-specific NLOS")
    return summaries


def _mode2_boundary_study(n_trials: int, rng: np.random.Generator) -> dict:
    cfg=SolverConfig(mode=2,geo=DEFAULT_GEO)
    hits={"p0":0,"beta":0,"position":0}; failures=0; estimates=[]; active=[]
    lower,upper=cfg.bounds()
    for _ in range(n_trials):
        z=simulate_rssi_measurements(P_TRUE,ANCHORS,RSSI,rng)
        result=solve_localization(z,ANCHORS,cfg,MEAS,x0=GOOD_START)
        if not result.converged: failures+=1; continue
        estimates.append([result.params["p0"],result.params["beta"]])
        trial_active=[]
        for index,name in ((2,"p0"),(3,"beta")):
            is_active=_at_boundary(result.params[name],lower[index],upper[index])
            hits[name]+=int(is_active)
            if is_active: trial_active.append(name)
        active.append(trial_active)
        hits["position"]+=int(np.any(np.isclose(result.position,lower[:2],atol=.02)) or
                              np.any(np.isclose(result.position,upper[:2],atol=.02)))
    converged=n_trials-failures
    estimates=np.asarray(estimates); interior=np.array([not names for names in active],bool)
    fim=rssi_fim_augmented(P_TRUE,ANCHORS,RSSI.sigma_db,RSSI.beta,RSSI.d0_m)
    scale=np.sqrt(np.diag(fim)); scale[:2]=np.sqrt(np.mean(np.diag(fim)[:2]))
    normalized=fim/np.outer(scale,scale); eigen=np.linalg.eigvalsh(normalized)
    free=rssi_crlb(P_TRUE,ANCHORS,RSSI.sigma_db,RSSI.beta,joint_p0_beta=True)
    p0_hist=np.histogram(estimates[:,0],bins=20,range=(lower[2],upper[2]))
    beta_hist=np.histogram(estimates[:,1],bins=20,range=(lower[3],upper[3]))
    return {"n_attempted":n_trials,"n_failed":failures,
            "boundary_hit_rate":{key:value/converged for key,value in hits.items()},
            "p0_beta_empirical_correlation":float(np.corrcoef(estimates.T)[0,1]),
            "p0_beta_interior_correlation":(
                float(np.corrcoef(estimates[interior].T)[0,1]) if np.sum(interior)>=3 else None),
            "n_fully_interior":int(np.sum(interior)),
            "p0_summary":{"mean":float(np.mean(estimates[:,0])),"std":float(np.std(estimates[:,0])),
                          "quantiles":np.quantile(estimates[:,0],[.05,.5,.95]).tolist()},
            "beta_summary":{"mean":float(np.mean(estimates[:,1])),"std":float(np.std(estimates[:,1])),
                            "quantiles":np.quantile(estimates[:,1],[.05,.5,.95]).tolist()},
            "histograms":{"p0":{"counts":p0_hist[0].tolist(),"edges":p0_hist[1].tolist()},
                          "beta":{"counts":beta_hist[0].tolist(),"edges":beta_hist[1].tolist()}},
            "samples_p0_beta":estimates.tolist(),
            "normalized_fim_eigenvalues":eigen.tolist(),
            "normalized_fim_condition_number":float(eigen[-1]/eigen[0]),
            "crlb_reported_condition_number":free.condition_number,
            "free_fim_p0_beta_covariance_correlation":float(
                free.full_cov[2,3]/np.sqrt(free.full_cov[2,2]*free.full_cov[3,3])),
            "crlb_policy":"ordinary augmented CRLB and active-set local equality-constrained benchmarks are reported separately"}


def _svg(curves: dict[str,list[float]], bounds: dict[str,float], path: Path) -> None:
    width,height=900,520; left,right,top,bottom=75,30,45,65
    plot_w,plot_h=width-left-right,height-top-bottom
    n=len(next(iter(curves.values()))); x=np.arange(1,n+1)
    finite=np.concatenate([np.asarray(v)[np.isfinite(v)] for v in curves.values()])
    positive=np.r_[finite[finite>0],list(bounds.values())]
    ymin=float(positive.min())/1.3; ymax=float(positive.max())*1.2
    def px(v): return left+(v-1)/max(n-1,1)*plot_w
    def py(v): return top+(np.log(ymax)-np.log(v))/(np.log(ymax)-np.log(ymin))*plot_h
    colors={"mode_1":"#2166ac","mode_3":"#b2182b"}; parts=[
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px}.title{font-size:18px;font-weight:bold}</style>',
        f'<text class="title" x="{width/2}" y="25" text-anchor="middle">Fixed geometry: cumulative RMSE versus CRLB</text>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>']
    for value in (10,20,50,100,200,500,1000,2000,5000):
        if ymin <= value <= ymax:
            y=py(value); parts += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#ddd"/>',
                f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end">{value:g}</text>']
    for key,curve in curves.items():
        points=' '.join(f'{px(i+1):.1f},{py(v):.1f}' for i,v in enumerate(curve) if np.isfinite(v))
        color=colors[key]; parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        y=py(bounds[key]); parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="{color}" stroke-dasharray="7 5"/>')
    parts += [f'<text x="{left+plot_w/2}" y="{height-18}" text-anchor="middle">Noise realizations</text>',
              f'<text transform="translate(20 {top+plot_h/2}) rotate(-90)" text-anchor="middle">Position RMSE (m, log scale)</text>',
              f'<text x="{left+15}" y="{top+18}" fill="#2166ac">Mode 1 RMSE — dashed: CRLB</text>',
              f'<text x="{left+15}" y="{top+38}" fill="#b2182b">Mode 3 RMSE — dashed: CRLB</text>','</svg>']
    path.write_text('\n'.join(parts),encoding='utf-8')


def _sigma_svg(rows: list[dict], path: Path) -> None:
    width,height=850,430; left,right,top,bottom=70,30,45,60; pw=width-left-right; ph=height-top-bottom
    sigma=np.array([r["sigma_db"] for r in rows]); ratio=np.array([r["rmse_over_crlb"] for r in rows])
    bias=np.array([r["bias_variance"]["bias_norm_m"] for r in rows])
    def px(v): return left+(v-sigma.min())/(sigma.max()-sigma.min())*pw
    rmax=max(1.25,float(ratio.max())*1.05); bmax=max(float(bias.max())*1.1,1)
    def pyr(v): return top+(rmax-v)/(rmax-.9)*ph
    def pyb(v): return top+(bmax-v)/bmax*ph
    ratio_points=' '.join(f'{px(x):.1f},{pyr(y):.1f}' for x,y in zip(sigma,ratio))
    bias_points=' '.join(f'{px(x):.1f},{pyb(y):.1f}' for x,y in zip(sigma,bias))
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
      '<rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial;font-size:13px}.t{font-size:18px;font-weight:bold}</style>',
      f'<text class="t" x="{width/2}" y="25" text-anchor="middle">Mode 1 finite-SNR diagnostic</text>',
      f'<line x1="{left}" y1="{pyr(1):.1f}" x2="{left+pw}" y2="{pyr(1):.1f}" stroke="#555" stroke-dasharray="7 5"/>',
      f'<polyline points="{ratio_points}" fill="none" stroke="#2166ac" stroke-width="3"/>',
      f'<polyline points="{bias_points}" fill="none" stroke="#b2182b" stroke-width="2"/>']
    for x,y in zip(sigma,ratio): parts.append(f'<circle cx="{px(x):.1f}" cy="{pyr(y):.1f}" r="4" fill="#2166ac"/>')
    for x,y in zip(sigma,bias): parts.append(f'<circle cx="{px(x):.1f}" cy="{pyb(y):.1f}" r="3" fill="#b2182b"/>')
    for x in sigma: parts.append(f'<text x="{px(x):.1f}" y="{top+ph+22}" text-anchor="middle">{x:g}</text>')
    parts += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="black"/>',
      f'<line x1="{left+pw}" y1="{top}" x2="{left+pw}" y2="{top+ph}" stroke="black"/>',
      f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="black"/>',
      f'<text x="{width/2}" y="{height-15}" text-anchor="middle">RSS noise sigma (dB)</text>',
      f'<text transform="translate(18 {top+ph/2}) rotate(-90)" text-anchor="middle" fill="#2166ac">RMSE / CRLB</text>',
      f'<text transform="translate({width-8} {top+ph/2}) rotate(90)" text-anchor="middle" fill="#b2182b">Bias norm (m)</text>',
      f'<text x="{left+10}" y="{top+18}" fill="#2166ac">RMSE/CRLB (left axis); dashed = 1</text>',
      f'<text x="{left+10}" y="{top+38}" fill="#b2182b">Bias norm (right axis, 0–{bmax:.0f} m)</text>','</svg>']
    path.write_text('\n'.join(parts),encoding='utf-8')


def _mode2_svg(result: dict, path: Path) -> None:
    width,height=1000,410; samples=np.asarray(result["samples_p0_beta"])
    panels=(("P0 estimate (dBm)",samples[:,0],-45,-15),("Beta estimate",samples[:,1],2.5,4.5))
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
      '<rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial;font-size:12px}.t{font-size:18px;font-weight:bold}</style>',
      f'<text class="t" x="{width/2}" y="24" text-anchor="middle">Mode 2 nuisance-identifiability diagnostic</text>']
    for panel,(label,values,lo,hi) in enumerate(panels):
        x0=55+panel*320; y0=55; pw=260; ph=280; counts,edges=np.histogram(values,20,range=(lo,hi)); maximum=max(counts)
        for count,a,b in zip(counts,edges[:-1],edges[1:]):
            x=x0+(a-lo)/(hi-lo)*pw; barw=(b-a)/(hi-lo)*pw; h=count/maximum*ph
            parts.append(f'<rect x="{x:.1f}" y="{y0+ph-h:.1f}" width="{barw-1:.1f}" height="{h:.1f}" fill="#4c78a8"/>')
        parts += [f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="black"/>',
                  f'<text x="{x0+pw/2}" y="{y0+ph+30}" text-anchor="middle">{label}</text>',
                  f'<text x="{x0}" y="{y0+ph+16}" text-anchor="middle">{lo:g}</text>',
                  f'<text x="{x0+pw}" y="{y0+ph+16}" text-anchor="middle">{hi:g}</text>']
    x0=700; y0=55; pw=260; ph=280
    for p0,beta in samples:
        x=x0+(p0+45)/30*pw; y=y0+(4.5-beta)/2*ph
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="#b2182b" fill-opacity=".45"/>')
    parts += [f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="black"/>',
              f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="black"/>',
              f'<text x="{x0+pw/2}" y="{y0+ph+30}" text-anchor="middle">P0 versus beta; r={result["p0_beta_empirical_correlation"]:.3f}</text>',
              '</svg>']
    path.write_text('\n'.join(parts),encoding='utf-8')


def run(clean_trials=500,nlos_trials=300,boundary_trials=300,sweep_trials=300) -> dict:
    started=time.perf_counter(); rng=np.random.default_rng(SEED)
    clean,curves=_clean_study(clean_trials,rng)
    nlos=_range_nlos_study(nlos_trials,rng)
    mode2=_mode2_boundary_study(boundary_trials,rng)
    return {"meta":{"seed":SEED,"fixed_target_m":P_TRUE.tolist(),"fixed_anchors_m":ANCHORS.tolist(),
                    "good_start_m":GOOD_START.tolist(),"elapsed_s":time.perf_counter()-started,
                    "git_commit":None},"clean_modes_1_3":clean,
            "mode1_sigma_sweep":_rssi_sigma_sweep(sweep_trials),"mode2_boundary":mode2,
            "range_common_vs_link_nlos":nlos,"_curves":curves}


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument('--quick',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    result=run(50,40,40,30) if args.quick else run()
    import subprocess
    result["meta"]["git_commit"]=subprocess.check_output(
        ["git","-c",f"safe.directory={ROOT.as_posix()}","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    curves=result.pop("_curves")
    json_path=args.output_dir/'fixed_geometry_monte_carlo.json'
    json_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    _svg(curves,{key:value["crlb_rmse_m"] for key,value in result["clean_modes_1_3"].items()},
         args.output_dir/'fixed_geometry_rmse_crlb.svg')
    _sigma_svg(result["mode1_sigma_sweep"],args.output_dir/'rssi_sigma_sweep.svg')
    _mode2_svg(result["mode2_boundary"],args.output_dir/'mode2_nuisance_diagnostics.svg')
    print(json.dumps(result,indent=2))
