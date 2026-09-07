"""Paired bounded-RSS study with raw solve traces and scene-bootstrap intervals.

Best-of-N is an empirical reference, not a global optimizer. CRLB curves refer to
the regular unbiased model, not a guaranteed floor for the bounded estimator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.mode1_presentation import MODE1_GEO, geometry_neighborhood_starts
from src.anchors import generate_anchors, generate_target
from src.candidates import generate_candidates, prescreen_rssi
from src.clustering import cluster_candidates, select_best_cluster_members
from src.crlb import rssi_crlb
from src.initializers import hu_two_step_estimator
from src.propagation import MeasurementConfig, RssiParams, rssi_mean
from src.research import objective_tolerance, paired_rmse_bootstrap, snapshot_sources, write_json
from src.solver import SolverConfig, objective, solve_localization


@dataclass(frozen=True)
class StudyConfig:
    n_scenes: int = 1000
    n_anchors: int = 6
    anchor_min_separation_m: float = 250.0
    candidate_count: int = 50
    survivor_count: int = 30
    local_budget: int = 3
    noise_levels_db: tuple[float, ...] = (0., 2., 4., 6., 8., 10.)
    geometry_neighborhood_radius_frac: float = 0.08
    seed: int = 84200
    num_workers: int = 4

    def __post_init__(self):
        for name in ("n_scenes", "n_anchors", "candidate_count", "survivor_count", "num_workers"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_anchors < 3 or not 3 <= self.survivor_count <= self.candidate_count:
            raise ValueError("requires >=3 anchors and 3 <= survivors <= candidates")
        if self.local_budget != 3:
            raise ValueError("the compared diversity policies require local_budget=3")
        if (not self.noise_levels_db or not np.all(np.isfinite(self.noise_levels_db))
            or min(self.noise_levels_db) < 0 or len(set(self.noise_levels_db)) != len(self.noise_levels_db)):
            raise ValueError("noise levels must be distinct, finite and non-negative")
        if not np.isfinite(self.geometry_neighborhood_radius_frac) or self.geometry_neighborhood_radius_frac <= 0:
            raise ValueError("geometry radius fraction must be positive and finite")


def _solve_candidates(starts, z, anchors, cfg, meas):
    started = perf_counter()
    results = [solve_localization(z, anchors, cfg, meas, x0=p) for p in starts]
    good = [r for r in results if r.converged and np.isfinite(r.objective)]
    # Explicit fallback: if no solve is accepted, return the best finite feasible
    # final iterate. If none exists, return the first start. Never mark it a hit.
    finite = [r for r in results if np.isfinite(r.objective) and np.all(np.isfinite(r.position))
              and (not cfg.position_bounded or bool(cfg.geo.contains(r.position)))]
    best = min(good or finite, key=lambda r: r.objective) if good or finite else None
    return best, results, perf_counter() - started


def process_scene_noise(scene_id, anchors, target, sigma, raw_noise, study_cfg):
    cfg = SolverConfig(geo=MODE1_GEO, position_bounded=True)
    rssi = RssiParams(sigma_db=sigma)
    meas = MeasurementConfig(rssi=rssi)
    z = rssi_mean(np.linalg.norm(anchors - target, axis=1), rssi.p0_dbm, rssi.beta) + sigma * raw_noise
    crlb = rssi_crlb(target, anchors, sigma, rssi.beta)
    methods = []
    traces = {}

    def run_method(name, sampling, starts, selection_s, selection_evals, candidate_seed):
        best, results, wall = _solve_candidates(starts, z, anchors, cfg, meas)
        pos = best.position if best is not None else np.asarray(starts[0])
        obj = best.objective if best is not None else objective(pos, z, anchors, cfg, sigma)
        converged = bool(best is not None and best.converged)
        row = {"method": name, "sampling_mode": sampling, "candidate_seed": candidate_seed,
               "position_e_m": float(pos[0]), "position_n_m": float(pos[1]),
               "error_m": float(np.linalg.norm(pos - target)), "objective": obj,
               "converged": converged, "fallback_used": not converged,
               "status": best.status if best is not None else -999,
               "n_solves": len(results),
               "n_obj_evals": selection_evals + sum(r.n_objective_evals for r in results) + int(best is None),
               "n_grad_evals": sum(r.n_gradient_evals for r in results),
               "runtime_s": selection_s + wall,
               "boundary_hit": bool(best.boundary_hit) if best is not None else bool(np.any(np.isclose(np.abs(pos), 2500, atol=.005, rtol=0))),
               "reference_eligible": converged,
               "projection_applied": False}
        methods.append(row)
        traces[name] = [asdict(r) for r in results]

    for sampling in ("lhs", "uniform"):
        seed = study_cfg.seed + (100000 if sampling == "lhs" else 200000) + scene_id
        started = perf_counter()
        points = generate_candidates(study_cfg.candidate_count, MODE1_GEO, seed, sampling)
        generation_s = perf_counter() - started
        started = perf_counter()
        cand = prescreen_rssi(z, anchors, rssi, n_survivors=study_cfg.survivor_count, points=points)
        prescreen_s = generation_s + perf_counter() - started
        for count in (1, 3):
            run_method(f"{sampling}_top{count}", sampling, cand.survivors[:count],
                       prescreen_s, len(points), seed)
        # Time each clustering policy independently, so centroids do not get free
        # reuse of the best-member method's clustering work.
        for means in (False, True):
            started = perf_counter()
            clusters = cluster_candidates(cand.survivors, k=3, seed=seed + 11)
            starts = clusters.centroids if means else cand.survivors[select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)]
            name = "kmeans_mean3" if means else "kmeans3"
            run_method(f"{sampling}_{name}", sampling, starts,
                       prescreen_s + perf_counter() - started, len(points), seed)
        started = perf_counter()
        starts = geometry_neighborhood_starts(cand, anchors, rssi, geo=MODE1_GEO,
                                              radius_frac=study_cfg.geometry_neighborhood_radius_frac)
        run_method(f"{sampling}_geometry3", sampling, starts,
                   prescreen_s + perf_counter() - started, len(points), seed)
        # Endpoint clustering cannot improve the minimum and is deliberately absent.
        run_method(f"{sampling}_bestof{len(points)}", sampling, points, generation_s, 0, seed)

    started = perf_counter()
    try:
        raw = hu_two_step_estimator(z, anchors, rssi.p0_dbm, rssi.beta, sigma, rssi.d0_m)
        hu_valid = True
    except (ValueError, np.linalg.LinAlgError):
        raw = np.zeros(2)  # explicit finite fallback, not a valid Hu result
        hu_valid = False
    hu_s = perf_counter() - started
    for label, pos in (("hu_two_step_raw", raw), ("hu_two_step_roi", MODE1_GEO.clip(raw))):
        started = perf_counter()
        value = objective(pos, z, anchors, cfg, sigma)
        methods.append({"method": label, "sampling_mode": "none", "candidate_seed": None,
                        "position_e_m": float(pos[0]), "position_n_m": float(pos[1]),
                        "error_m": float(np.linalg.norm(pos-target)), "objective": value,
                        "converged": hu_valid, "fallback_used": not hu_valid,
                        "status": 0 if hu_valid else -999, "n_solves": 0, "n_obj_evals": 1,
                        "n_grad_evals": 0, "runtime_s": hu_s + perf_counter()-started,
                        "boundary_hit": bool(np.any(np.isclose(np.abs(pos), 2500, atol=.005, rtol=0))),
                        "reference_eligible": bool(hu_valid and MODE1_GEO.contains(pos)),
                        "projection_applied": bool(label.endswith("roi") and np.any(pos != raw))})
    run_method("hu_ipopt1", "none", MODE1_GEO.clip(raw)[None, :], hu_s, 0, None)

    eligible = [r["objective"] for r in methods if r["reference_eligible"] and np.isfinite(r["objective"])]
    best_known = min(eligible) if eligible else float("nan")
    for r in methods:
        r["hit_best_known"] = bool(r["reference_eligible"] and np.isfinite(best_known)
                                    and abs(r["objective"]-best_known) <= objective_tolerance(best_known))
    return {"scene_id": scene_id, "scene_seed": study_cfg.seed + 17*scene_id,
            "sigma_db": sigma, "anchors_m": anchors, "truth_m": target, "standard_noise": raw_noise,
            "observations_dbm": z, "crlb_m": crlb.rmse_bound_m,
            "crlb_kind": crlb.benchmark_kind, "fim_condition": crlb.condition_number,
            "best_known_obj": best_known, "methods": methods, "solve_traces": traces}


def _worker_scene(task):
    sid, cfg = task
    seed = cfg.seed + 17*sid
    anchors = generate_anchors(cfg.n_anchors, MODE1_GEO, seed=seed, min_separation_m=cfg.anchor_min_separation_m)
    target = generate_target(MODE1_GEO, seed=seed+1, margin_frac=.1)
    noise = np.random.default_rng(seed+2).standard_normal(len(anchors))
    return [process_scene_noise(sid, anchors, target, sigma, noise, cfg) for sigma in cfg.noise_levels_db]


def _summary(records):
    summary = []
    for sigma, method in sorted({(r["sigma_db"], r["method"]) for r in records}):
        rows = [r for r in records if r["sigma_db"] == sigma and r["method"] == method]
        errors = np.array([r["error_m"] for r in rows])
        ok = np.array([r["converged"] for r in rows], bool)
        rmse = float(np.sqrt(np.mean(errors**2)))
        crlb = float(np.sqrt(np.mean([r["crlb_m"]**2 for r in rows])))
        summary.append({"sigma_db": sigma, "method": method, "n": len(rows),
                        "rmse_m": rmse, "success_conditional_rmse_m": float(np.sqrt(np.mean(errors[ok]**2))) if ok.any() else None,
                        "median_error_m": float(np.median(errors)), "p90_error_m": float(np.percentile(errors, 90)),
                        "p99_error_m": float(np.percentile(errors, 99)), "max_error_m": float(errors.max()),
                        "error_over_1000m_pct": float(np.mean(errors>1000)*100),
                        "failure_pct": float(np.mean(~ok)*100), "rms_crlb_m": crlb,
                        "rmse_over_crlb": rmse/crlb if crlb>0 else None,
                        "best_known_hit_pct": float(np.mean([r["hit_best_known"] for r in rows])*100),
                        "boundary_hit_pct": float(np.mean([r["boundary_hit"] for r in rows])*100),
                        "total_solves": sum(r["n_solves"] for r in rows),
                        "mean_obj_evals": float(np.mean([r["n_obj_evals"] for r in rows])),
                        "mean_grad_evals": float(np.mean([r["n_grad_evals"] for r in rows])),
                        "avg_time_ms": float(np.mean([r["runtime_s"] for r in rows])*1000)})
    return summary


def _paired(records):
    paired = []
    for sigma in sorted({r["sigma_db"] for r in records}):
        by = {(r["scene_id"], r["method"]): r for r in records if r["sigma_db"] == sigma}
        methods = sorted({method for _, method in by})
        for method in methods:
            if method == "lhs_top3":
                continue
            pairs = [(by[(sid, method)], by[(sid, "lhs_top3")]) for sid in sorted({s for s, _ in by})]
            effect = paired_rmse_bootstrap([a["error_m"] for a,b in pairs], [b["error_m"] for a,b in pairs])
            success = [(a,b) for a,b in pairs if a["reference_eligible"] and b["reference_eligible"]]
            wins = losses = 0
            for a,b in success:
                tol = objective_tolerance(a["best_known_obj"])
                wins += a["objective"] < b["objective"]-tol
                losses += a["objective"] > b["objective"]+tol
            paired.append({"sigma_db": sigma, "comparison": method+" minus lhs_top3", **effect,
                           "n_objective_comparable": len(success), "objective_wins": int(wins),
                           "objective_losses": int(losses), "objective_ties": len(success)-int(wins)-int(losses),
                           "failure_rate_delta": float(np.mean([not a["converged"] for a,b in pairs])
                                                       - np.mean([not b["converged"] for a,b in pairs]))})
    return paired


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_large_scale_study(study_cfg, out_dir, verbose=True):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("output directory is not empty; choose a new directory to preserve existing results")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(study_cfg), "provenance": snapshot_sources(ROOT, out_dir),
            "failure_policy": "best finite feasible final iterate, otherwise first start; never counted as converged or best-known hit",
            "timing": "per-method wall time in worker processes; shared preprocessing charged to each policy; not a serial speedup measurement",
            "crlb": "regular unbiased covariance benchmark, not an inequality-constrained floor; zero-noise ratio undefined",
            "replication": "one paired noise realization and one pool per sampler per scene; bootstrap over scenes, not separate candidate-pool uncertainty",
            "status": "running"}
    write_json(out_dir/"metadata.json", meta)
    started = perf_counter()
    tasks = [(sid, study_cfg) for sid in range(study_cfg.n_scenes)]
    records = []
    def consume(batches):
        for completed, batch in enumerate(batches, 1):
            for sc in batch:
                write_json(out_dir/f"scene_{sc['scene_id']:05d}_sigma_{sc['sigma_db']:g}.json", sc)
                for method in sc["methods"]:
                    records.append({**method, **{k:sc[k] for k in ("scene_id", "sigma_db", "crlb_m", "best_known_obj")}})
            if verbose and (completed % max(1, study_cfg.n_scenes//10) == 0):
                print(f"Completed {completed}/{study_cfg.n_scenes} scenes", flush=True)
    if study_cfg.num_workers == 1:
        consume(map(_worker_scene, tasks))
    else:
        with ProcessPoolExecutor(max_workers=study_cfg.num_workers) as pool:
            consume(pool.map(_worker_scene, tasks))
    records.sort(key=lambda r:(r["scene_id"], r["sigma_db"], r["method"]))
    summary = _summary(records)
    _write_csv(out_dir/"records.csv", records)
    _write_csv(out_dir/"summary.csv", summary)
    _write_csv(out_dir/"paired_comparison.csv", _paired(records))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method in ("lhs_top3", "uniform_top3", "lhs_kmeans3", f"lhs_bestof{study_cfg.candidate_count}", "hu_two_step_roi"):
        rows = [r for r in summary if r["method"] == method]
        ax.plot([r["sigma_db"] for r in rows], [r["rmse_m"] for r in rows], "o-", label=method)
    rows = [r for r in summary if r["method"] == "lhs_top3"]
    ax.plot([r["sigma_db"] for r in rows], [r["rms_crlb_m"] for r in rows], "k--", label="Regular unbiased benchmark")
    ax.set(xlabel="RSS noise standard deviation (dB)", ylabel="Position RMSE (m)", title=f"Paired simulation: {study_cfg.n_scenes} scenes, {study_cfg.candidate_count} candidates")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir/"comparison_plot.png", dpi=160)
    plt.close(fig)
    meta.update(status="complete", elapsed_s=perf_counter()-started, total_solves=sum(r["n_solves"] for r in records))
    write_json(out_dir/"metadata.json", meta)
    (out_dir/"summary_report.md").write_text(
        f"# Corrected paired Mode-1 study\n\n{study_cfg.n_scenes} scenes; {meta['total_solves']} actual local solves.\n\n"
        "See summary.csv for policy RMSE including declared fallbacks, success-conditional RMSE, tail and failure rates. "
        "paired_comparison.csv gives paired-scene bootstrap intervals; intervals crossing zero do not establish equivalence.\n\n"
        "The regular CRLB is not a bound for the biased ROI-constrained estimator. Best-of-N does not certify global optimality. "
        "Raw Hu and ROI-projected Hu are different estimators. Per-start traces and source snapshots accompany every run.\n",
        encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=1000)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--survivors", type=int, default=30)
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0., 2., 4., 6., 8., 10.])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=84200)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT/"results"/"corrected_sampling_study")
    args = parser.parse_args()
    cfg = StudyConfig(n_scenes=5 if args.quick else args.scenes, candidate_count=args.candidates,
                      survivor_count=min(args.survivors, args.candidates), noise_levels_db=tuple(args.noise_levels),
                      num_workers=args.workers, seed=args.seed)
    run_large_scale_study(cfg, args.out_dir)


if __name__ == "__main__":
    main()
