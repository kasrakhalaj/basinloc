"""Fixed-geometry noise sweep: bias, covariance and MSE, without oracle starts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.large_scale_sampling_study import MODE1_GEO, _solve_candidates, _write_csv
from src.anchors import generate_anchors, generate_target
from src.candidates import generate_candidates, prescreen_rssi
from src.crlb import rssi_crlb
from src.propagation import MeasurementConfig, RssiParams, rssi_mean
from src.research import bias_covariance, snapshot_sources, write_json
from src.solver import SolverConfig


def run(out_dir, scene_ids=(0, 1, 2), noise_levels=(.1, .5, 2., 6.), trials=300,
        candidate_count=50, bounded=False, seed=84200):
    out_dir = Path(out_dir)
    if trials < 2 or candidate_count < 3 or not noise_levels or min(noise_levels) <= 0:
        raise ValueError("requires >=2 trials, >=3 candidates and positive noise")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("choose an empty output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(scene_ids=scene_ids, noise_levels=noise_levels, trials=trials,
                  candidate_count=candidate_count, bounded=bounded, seed=seed)
    write_json(out_dir/"metadata.json", {"config":config, "provenance": snapshot_sources(ROOT,out_dir),
               "scope": "preselected geometries, fixed candidate pool, independent noise; not a random-geometry performance claim",
               "estimator": "best accepted solve; otherwise best finite feasible iterate or first start, flagged as failure",
               "benchmark": "regular unbiased covariance benchmark; ratio is not pure efficiency, especially when bounded"})
    summary = []
    for sid in scene_ids:
        scene_seed = seed + 17*sid
        anchors = generate_anchors(6, MODE1_GEO, seed=scene_seed, min_separation_m=250)
        truth = generate_target(MODE1_GEO, seed=scene_seed+1, margin_frac=.1)
        points = generate_candidates(candidate_count, MODE1_GEO, seed+100000+sid)
        noises = np.random.default_rng(seed+300000+sid).standard_normal((trials,6))
        cfg = SolverConfig(geo=MODE1_GEO, position_bounded=bounded)
        for sigma in noise_levels:
            rssi = RssiParams(sigma_db=sigma)
            meas = MeasurementConfig(rssi=rssi)
            mean = rssi_mean(np.linalg.norm(anchors-truth,axis=1),rssi.p0_dbm,rssi.beta)
            results = {name:[] for name in ("top3",f"bestof{candidate_count}")}
            for t, noise in enumerate(noises):
                z = mean+sigma*noise
                cand = prescreen_rssi(z,anchors,rssi,points=points)
                for name, starts in (("top3",cand.survivors[:3]),(f"bestof{candidate_count}",points)):
                    best, solves, wall = _solve_candidates(starts,z,anchors,cfg,meas)
                    pos = best.position if best is not None else starts[0]
                    results[name].append({"trial":t,"position":pos,
                        "converged":bool(best is not None and best.converged),
                        "boundary_hit":bool(best is not None and best.boundary_hit),
                        "solves":[asdict(s) for s in solves],"runtime_s":wall})
            crlb = rssi_crlb(truth,anchors,sigma,rssi.beta)
            for name, rows in results.items():
                stats = bias_covariance(np.array([r["position"] for r in rows]),truth)
                summary.append({"scene_id":sid,"sigma_db":sigma,"method":name,
                    **{k:v for k,v in stats.items() if np.isscalar(v)},
                    "rmse_m":float(np.sqrt(stats["mse_m2"])),"regular_crlb_m":crlb.rmse_bound_m,
                    "rmse_over_crlb":float(np.sqrt(stats["mse_m2"])/crlb.rmse_bound_m),
                    "failure_rate":float(np.mean([not r["converged"] for r in rows])),
                    "boundary_hit_rate":float(np.mean([r["boundary_hit"] for r in rows]))})
            write_json(out_dir/f"scene_{sid}_sigma_{sigma:g}.json",dict(anchors=anchors,truth=truth,
                       standard_noise=noises,candidates=points,results=results))
            print(f"Geometry {sid}, sigma {sigma}: {trials} realizations completed",flush=True)
    _write_csv(out_dir/"summary.csv",summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(scene_ids),figsize=(5*len(scene_ids),4),squeeze=False)
    for sid,ax in zip(scene_ids,axes[0]):
        for name in ("top3",f"bestof{candidate_count}"):
            rows=sorted([r for r in summary if r["scene_id"]==sid and r["method"]==name],key=lambda r:r["sigma_db"])
            ax.plot([r["sigma_db"] for r in rows],[r["rmse_m"] for r in rows],"o-",label=name)
        ax.plot([r["sigma_db"] for r in rows],[r["regular_crlb_m"] for r in rows],"k--",label="Regular benchmark")
        ax.set(xlabel="RSS sigma (dB)",ylabel="Position RMSE (m)",title=f"Fixed geometry {sid}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir/"rmse_vs_crlb.png",dpi=160)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=ROOT/"results"/"fixed_geometry_corrected")
    parser.add_argument("--scenes",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--noise-levels",type=float,nargs="+",default=[.1,.5,2.,6.])
    parser.add_argument("--trials",type=int,default=300)
    parser.add_argument("--candidates",type=int,default=50)
    parser.add_argument("--bounded",action="store_true")
    args=parser.parse_args()
    run(args.out_dir,tuple(args.scenes),tuple(args.noise_levels),args.trials,args.candidates,args.bounded)
