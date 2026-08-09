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
                      range_fim_augmented, rssi_crlb)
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
        errors, curve, failures = [], [], 0
        for _ in range(n_trials):
            if mode == 1:
                z = simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI, rng)
            else:
                z = np.linalg.norm(ANCHORS-P_TRUE, axis=1) + rng.normal(0, RANGE.sigma_d_m, N_ANCHORS)
            result = solve_localization(z, ANCHORS, cfg, MEAS, x0=GOOD_START)
            if result.converged:
                errors.append(float(np.linalg.norm(result.position-P_TRUE)))
            else:
                failures += 1
            curve.append(float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan"))
        bound = (rssi_crlb(P_TRUE, ANCHORS, RSSI.sigma_db, RSSI.beta)
                 if mode == 1 else range_crlb(P_TRUE, ANCHORS, RANGE.sigma_d_m))
        output[f"mode_{mode}"] = {**_summary(errors, failures, n_trials),
                                  "rmse_bootstrap_95_ci_m":_bootstrap_rmse_ci(errors,SEED+mode),
                                  "crlb_rmse_m": bound.rmse_bound_m,
                                  "rmse_over_crlb": float(np.sqrt(np.mean(np.square(errors)))/bound.rmse_bound_m)}
        cumulative[f"mode_{mode}"] = curve
    return output, cumulative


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
            "active_b_crlb_m":pinned.rmse_bound_m,
            "observed_boundary_hit_rate":rate,
            "descriptive_mixture_bound_m":mixture_bound(free.rmse_bound_m,pinned.rmse_bound_m,rate),
            "warning":"descriptive regime mixture, not a universal constrained CRLB"}
    summaries["link_specific"]["crlb_status"] = (
        "not reported: common-bias likelihood is misspecified under anchor-specific NLOS")
    return summaries


def _mode2_boundary_study(n_trials: int, rng: np.random.Generator) -> dict:
    cfg=SolverConfig(mode=2,geo=DEFAULT_GEO)
    hits={"p0":0,"beta":0,"position":0}; failures=0
    lower,upper=cfg.bounds()
    for _ in range(n_trials):
        z=simulate_rssi_measurements(P_TRUE,ANCHORS,RSSI,rng)
        result=solve_localization(z,ANCHORS,cfg,MEAS,x0=GOOD_START)
        if not result.converged: failures+=1; continue
        for index,name in ((2,"p0"),(3,"beta")):
            hits[name]+=int(_at_boundary(result.params[name],lower[index],upper[index]))
        hits["position"]+=int(np.any(np.isclose(result.position,lower[:2],atol=.02)) or
                              np.any(np.isclose(result.position,upper[:2],atol=.02)))
    converged=n_trials-failures
    return {"n_attempted":n_trials,"n_failed":failures,
            "boundary_hit_rate":{key:value/converged for key,value in hits.items()},
            "crlb_policy":"ordinary augmented CRLB and active-bound analyses are reported separately"}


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


def run(clean_trials=500,nlos_trials=300,boundary_trials=300) -> dict:
    started=time.perf_counter(); rng=np.random.default_rng(SEED)
    clean,curves=_clean_study(clean_trials,rng)
    nlos=_range_nlos_study(nlos_trials,rng)
    mode2=_mode2_boundary_study(boundary_trials,rng)
    return {"meta":{"seed":SEED,"fixed_target_m":P_TRUE.tolist(),"fixed_anchors_m":ANCHORS.tolist(),
                    "good_start_m":GOOD_START.tolist(),"elapsed_s":time.perf_counter()-started,
                    "git_commit":None},"clean_modes_1_3":clean,"mode2_boundary":mode2,
            "range_common_vs_link_nlos":nlos,"_curves":curves}


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument('--quick',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    result=run(50,40,40) if args.quick else run()
    import subprocess
    result["meta"]["git_commit"]=subprocess.check_output(
        ["git","-c",f"safe.directory={ROOT.as_posix()}","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    curves=result.pop("_curves")
    json_path=args.output_dir/'fixed_geometry_monte_carlo.json'
    json_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    _svg(curves,{key:value["crlb_rmse_m"] for key,value in result["clean_modes_1_3"].items()},
         args.output_dir/'fixed_geometry_rmse_crlb.svg')
    print(json.dumps(result,indent=2))
