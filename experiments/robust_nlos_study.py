"""Robust localization under anchor-specific NLOS contamination.

This deliberately violates the common-bias model. Each link is independently NLOS
with configurable probability and receives a positive exponential excess path. The
study asks whether a common-bias variable or a robust loss protects position accuracy.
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
from src.geometry import DEFAULT_GEO
from src.propagation import (
    MeasurementConfig,
    RangeParams,
    simulate_range_measurements_link_biases,
)
from src.solver import SolverConfig, solve_localization


SIGMA_D_M = 30.0
NLOS_MEAN_BIAS_M = 100.0
NLOS_FRACTIONS = (0.0, 0.2, 0.4)


def _configs() -> dict[str, SolverConfig]:
    return {
        "least_squares__b_fixed_0": SolverConfig(
            mode=3, loss="squared", position_bounded=False,
        ),
        "huber__b_fixed_0": SolverConfig(
            mode=3, loss="huber", huber_delta_sigma=1.5, position_bounded=False,
        ),
        "least_squares__common_b_estimated": SolverConfig(
            mode=4, loss="squared", position_bounded=False,
            nuisance_bounded=True, b_max_m=300.0,
        ),
        "huber__common_b_estimated": SolverConfig(
            mode=4, loss="huber", huber_delta_sigma=1.5, position_bounded=False,
            nuisance_bounded=True, b_max_m=300.0,
        ),
    }


def run_study(n_geometries: int, n_trials: int, seed: int = 9100) -> dict:
    started = time.perf_counter()
    configs = _configs()
    summaries: list[dict] = []
    records: list[dict] = []
    meas = MeasurementConfig(range_=RangeParams(sigma_d_m=SIGMA_D_M))

    for fraction in NLOS_FRACTIONS:
        for geom_idx in range(n_geometries):
            anchors = generate_anchors(10, DEFAULT_GEO, seed=seed + geom_idx)
            p_true = generate_target(DEFAULT_GEO, seed=seed + 10_000 + geom_idx)
            rng = np.random.default_rng(seed + int(fraction * 1000) + 20_000 + geom_idx)
            for trial in range(n_trials):
                mask = rng.random(len(anchors)) < fraction
                link_biases = np.zeros(len(anchors), dtype=float)
                link_biases[mask] = rng.exponential(NLOS_MEAN_BIAS_M, int(mask.sum()))
                z = simulate_range_measurements_link_biases(
                    p_true, anchors, SIGMA_D_M, link_biases, rng
                )
                x0 = p_true + rng.normal(0.0, 300.0, 2)
                for name, cfg in configs.items():
                    result = solve_localization(z, anchors, cfg, meas, x0=x0)
                    records.append({
                        "nlos_fraction": fraction,
                        "geometry": geom_idx,
                        "trial": trial,
                        "estimator": name,
                        "converged": result.converged,
                        "position_error_m": (
                            result.error_vs(p_true) if result.converged else None
                        ),
                        "b_hat_m": result.params.get("b"),
                        "n_nlos_links": int(mask.sum()),
                        "mean_realized_link_bias_m": float(np.mean(link_biases)),
                        "max_realized_link_bias_m": float(np.max(link_biases)),
                        "ipopt_iterations": result.n_iter,
                    })

        for name in configs:
            rows = [
                r for r in records
                if r["nlos_fraction"] == fraction and r["estimator"] == name
            ]
            errors = np.array(
                [r["position_error_m"] for r in rows if r["position_error_m"] is not None]
            )
            geometry_rmses = []
            for g in range(n_geometries):
                ge = np.array([
                    r["position_error_m"] for r in rows
                    if r["geometry"] == g and r["position_error_m"] is not None
                ])
                if len(ge):
                    geometry_rmses.append(float(np.sqrt(np.mean(ge**2))))
            b_hats = [r["b_hat_m"] for r in rows if r["b_hat_m"] is not None]
            summaries.append({
                "nlos_fraction": fraction,
                "estimator": name,
                "n_attempted": len(rows),
                "n_converged": len(errors),
                "n_failed": len(rows) - len(errors),
                "rmse_m": float(np.sqrt(np.mean(errors**2))),
                "median_error_m": float(np.median(errors)),
                "p90_error_m": float(np.percentile(errors, 90)),
                "p95_error_m": float(np.percentile(errors, 95)),
                "geometry_rmse_range_m": [
                    float(np.min(geometry_rmses)), float(np.max(geometry_rmses))
                ],
                "mean_b_hat_m": float(np.mean(b_hats)) if b_hats else None,
            })

    return {
        "meta": {
            "design": "paired anchor-specific NLOS robust-estimator study",
            "n_geometries": n_geometries,
            "trials_per_geometry": n_trials,
            "n_anchors": 10,
            "sigma_d_m": SIGMA_D_M,
            "nlos_mean_excess_m": NLOS_MEAN_BIAS_M,
            "nlos_fractions": list(NLOS_FRACTIONS),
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
        default=ROOT / "experiments" / "robust_nlos_results.json",
    )
    args = parser.parse_args()
    result = run_study(
        n_geometries=5 if args.quick else 30,
        n_trials=40 if args.quick else 200,
    )
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    for row in result["summaries"]:
        print(
            f"NLOS={row['nlos_fraction']:.0%} {row['estimator']:<38} "
            f"RMSE={row['rmse_m']:6.2f} m p95={row['p95_error_m']:6.2f} m"
        )


if __name__ == "__main__":
    main()
