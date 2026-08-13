"""Historical V1 pilot for the RSSI global-start comparison.

Kept for reproducibility of earlier exploratory results. New research runs should use
``experiments/global_start_study_v2.py``: V2 regenerates candidate clouds per dataset,
stratifies randomized geometries, uses profiled nuisance starts, adds objective-aware
K-means representatives, fixes the mode-2 DE comparator, and uses a stronger independent
best-known reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anchors import generate_anchors, generate_target
from src.candidates import generate_candidates, prescreen
from src.clustering import cluster_candidates, polish
from src.geometry import DEFAULT_GEO
from src.global_search import solve_reduction_multistart
from src.initializers import differential_evolution_starts, hu_transformed_ls_initializer
from src.propagation import MeasurementConfig, RssiParams, simulate_rssi_measurements
from src.solver import SolveResult, SolverConfig, solve_localization


def _best(results: list[SolveResult]) -> SolveResult | None:
    converged = [r for r in results if r.converged]
    return min(converged, key=lambda r: r.objective) if converged else None


def run_study(n_geometries: int, n_trials: int, seed: int = 8400) -> dict:
    started = time.perf_counter()
    meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0))
    records: list[dict] = []

    for geom_idx in range(n_geometries):
        anchors = generate_anchors(10, DEFAULT_GEO, seed=seed + geom_idx)
        p_true = generate_target(DEFAULT_GEO, seed=seed + 10_000 + geom_idx)
        shared_points = generate_candidates(50, DEFAULT_GEO, seed=seed + 20_000 + geom_idx)
        rng = np.random.default_rng(seed + 30_000 + geom_idx)

        for trial in range(n_trials):
            z = simulate_rssi_measurements(p_true, anchors, meas.rssi, rng)
            for mode in (1, 2):
                cfg = SolverConfig(mode=mode, geo=DEFAULT_GEO)
                cand = prescreen(
                    z, anchors, cfg, meas, points=shared_points, n_survivors=30
                )

                # High-budget best-known reference, not claimed as a proof of globality.
                reference_results = [
                    solve_localization(z, anchors, cfg, meas, x0=p)
                    for p in cand.survivors
                ]
                reference = _best(reference_results)
                if reference is None:
                    continue

                clusters = cluster_candidates(cand.survivors, k=3, seed=trial)
                kmeans_results = polish(clusters.centroids, z, anchors, cfg, meas)
                selection, reduction_results = solve_reduction_multistart(
                    cand, z, anchors, cfg, meas, max_starts=3
                )
                top3_results = [
                    solve_localization(z, anchors, cfg, meas, x0=cand.points[i])
                    for i in cand.survivor_idx[:3]
                ]
                random_idx = rng.choice(len(cand.points), size=3, replace=False)
                random_results = [
                    solve_localization(z, anchors, cfg, meas, x0=cand.points[i])
                    for i in random_idx
                ]
                hu = hu_transformed_ls_initializer(
                    z, anchors, meas.rssi.p0_dbm, meas.rssi.beta, meas.rssi.sigma_db
                )
                hu_results = [solve_localization(z, anchors, cfg, meas, x0=hu)] + top3_results[:2]
                de_points, de_evals = differential_evolution_starts(
                    z, anchors,
                    tuple(zip(DEFAULT_GEO.lower_bounds, DEFAULT_GEO.upper_bounds)),
                    meas.rssi.p0_dbm, meas.rssi.beta, meas.rssi.sigma_db,
                    max_evals=50, n_starts=3, seed=seed+geom_idx*1000+trial,
                )
                de_results = [solve_localization(z, anchors, cfg, meas, x0=p) for p in de_points]

                strategies = {
                    "kmeans3": kmeans_results,
                    "reduction3": reduction_results,
                    "top3_profiled_cost": top3_results,
                    "random3": random_results,
                    "hu_plus_top2": hu_results,
                    "differential_evolution3": de_results,
                }
                for strategy, results in strategies.items():
                    winner = _best(results)
                    tol = 1e-6 * (1.0 + abs(reference.objective))
                    records.append({
                        "geometry": geom_idx,
                        "trial": trial,
                        "mode": mode,
                        "strategy": strategy,
                        "solve_budget_used": len(results),
                        "global_objective_budget": de_evals if strategy == "differential_evolution3" else 50,
                        "local_objective_evals": sum(r.n_objective_evals for r in results),
                        "runtime_s": float(sum(r.runtime_s for r in results)),
                        "converged_solves": sum(r.converged for r in results),
                        "success_best_known": bool(
                            winner is not None
                            and winner.objective <= reference.objective + tol
                        ),
                        "objective_regret": (
                            float(winner.objective - reference.objective)
                            if winner is not None else None
                        ),
                        "position_error_m": (
                            float(np.linalg.norm(winner.position - p_true))
                            if winner is not None else None
                        ),
                        "reference_objective": float(reference.objective),
                        "reduction_radius_m": (
                            selection.radius_m if strategy == "reduction3" else None
                        ),
                        "sample_local_minima": (
                            selection.n_sample_local_minima
                            if strategy == "reduction3" else None
                        ),
                    })

    summaries: list[dict] = []
    for mode in (1, 2):
        for strategy in ("kmeans3", "reduction3", "top3_profiled_cost", "random3",
                         "hu_plus_top2", "differential_evolution3"):
            rows = [r for r in records if r["mode"] == mode and r["strategy"] == strategy]
            regrets = np.array([r["objective_regret"] for r in rows if r["objective_regret"] is not None])
            errors = np.array([r["position_error_m"] for r in rows if r["position_error_m"] is not None])
            geometry_rates = []
            for g in range(n_geometries):
                gr = [r for r in rows if r["geometry"] == g]
                if gr:
                    geometry_rates.append(np.mean([r["success_best_known"] for r in gr]))
            summaries.append({
                "mode": mode,
                "strategy": strategy,
                "n_datasets": len(rows),
                "mean_solve_budget": float(np.mean([r["solve_budget_used"] for r in rows])),
                "mean_global_objective_budget": float(np.mean([r["global_objective_budget"] for r in rows])),
                "mean_local_objective_evals": float(np.mean([r["local_objective_evals"] for r in rows])),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rows])),
                "best_known_success_rate": float(np.mean([r["success_best_known"] for r in rows])),
                "geometry_success_rate_range": [
                    float(np.min(geometry_rates)), float(np.max(geometry_rates))
                ],
                "median_objective_regret": float(np.median(regrets)),
                "p90_objective_regret": float(np.percentile(regrets, 90)),
                "median_position_error_m": float(np.median(errors)),
            })

    return {
        "meta": {
            "design": "paired equal-budget RSSI global-start study",
            "n_geometries": n_geometries,
            "trials_per_geometry": n_trials,
            "candidate_count": 50,
            "reference_solve_budget": 30,
            "strategy_budget": 3,
            "seed": seed,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summaries": summaries,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "experiments" / "global_start_results.json",
    )
    args = parser.parse_args()
    result = run_study(
        n_geometries=3 if args.quick else 20,
        n_trials=5 if args.quick else 30,
    )
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    for row in result["summaries"]:
        print(
            f"mode={row['mode']} {row['strategy']:<20} "
            f"success={row['best_known_success_rate']:.1%} "
            f"budget={row['mean_solve_budget']:.1f} "
            f"median regret={row['median_objective_regret']:.3g}"
        )


if __name__ == "__main__":
    main()
