"""Paired factorial study separating nuisance knowledge from box constraints.

The legacy four modes change nuisance treatment and position bounds simultaneously.
This experiment holds the simulated measurements fixed and varies one modeling choice
at a time, across multiple anchor geometries.  It is intended as the primary causal
table for a paper; single-geometry four-mode screenshots are descriptive only.

Run a development-sized study::

    python experiments/factorial_design.py --quick

Run the paper-sized study::

    python experiments/factorial_design.py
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
from src.crlb import range_crlb
from src.geometry import DEFAULT_GEO
from src.propagation import MeasurementConfig, RangeParams, simulate_range_measurements
from src.solver import SolverConfig, solve_localization


B_TRUE_VALUES = (0.0, 20.0, 40.0)
SIGMA_D_M = 30.0
B_MAX_M = 50.0
JITTER_M = 300.0


def _variant_configs(b_true: float) -> dict[str, SolverConfig]:
    """Orthogonal estimator designs; names describe exactly what changes."""
    return {
        # Oracle baseline: the true bias is data, not an optimization variable.
        "oracle_fixed_b__position_free": SolverConfig(
            mode=3, b_fixed_m=b_true, position_bounded=False,
        ),
        # Isolates the position-box effect with nuisance treatment unchanged.
        "oracle_fixed_b__position_box": SolverConfig(
            mode=3, b_fixed_m=b_true, position_bounded=True,
        ),
        # Deliberately misspecified baseline used by legacy mode 3.
        "misspecified_b0__position_free": SolverConfig(
            mode=3, b_fixed_m=0.0, position_bounded=False,
        ),
        # Estimates b without either physical or position regularization.
        "joint_b_free__position_free": SolverConfig(
            mode=4, position_bounded=False, nuisance_bounded=False,
        ),
        # Adds only the physical b interval.
        "joint_b_box__position_free": SolverConfig(
            mode=4, position_bounded=False, nuisance_bounded=True, b_max_m=B_MAX_M,
        ),
        # Adds the map box too: the historical mode-4 design.
        "joint_b_box__position_box": SolverConfig(
            mode=4, position_bounded=True, nuisance_bounded=True, b_max_m=B_MAX_M,
        ),
    }


def _bootstrap_rmse_ci(
    squared_errors_by_geometry: list[np.ndarray],
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> tuple[float, float]:
    """Geometry-cluster bootstrap CI, preserving within-geometry dependence."""
    g = len(squared_errors_by_geometry)
    values = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        chosen = rng.integers(0, g, size=g)
        pooled = np.concatenate([squared_errors_by_geometry[i] for i in chosen])
        values[k] = np.sqrt(np.mean(pooled))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def run_study(n_geometries: int, n_trials: int, seed: int = 7300) -> dict:
    started = time.perf_counter()
    rng_boot = np.random.default_rng(seed + 999_999)
    summaries: list[dict] = []

    for b_true in B_TRUE_VALUES:
        configs = _variant_configs(b_true)
        raw = {
            name: {
                "errors_by_geometry": [], "deltas_by_geometry": [], "deltas": [], "iterations": [],
                "objectives": [], "b_hats": [], "at_bound": [], "failed": 0,
                "bounds": [],
            }
            for name in configs
        }

        for geom_idx in range(n_geometries):
            anchors = generate_anchors(10, DEFAULT_GEO, seed=seed + geom_idx)
            p_true = generate_target(DEFAULT_GEO, seed=seed + 10_000 + geom_idx)
            meas = MeasurementConfig(
                range_=RangeParams(sigma_d_m=SIGMA_D_M, b_true_m=b_true)
            )
            # All variants see the exact same noise and starting points.
            rng = np.random.default_rng(seed + int(b_true) * 1000 + geom_idx)
            measurements = [
                simulate_range_measurements(p_true, anchors, meas.range_, rng)
                for _ in range(n_trials)
            ]
            starts = [p_true + rng.normal(0.0, JITTER_M, 2) for _ in range(n_trials)]

            oracle_bound = range_crlb(p_true, anchors, SIGMA_D_M, joint_bias=False)
            joint_bound = range_crlb(p_true, anchors, SIGMA_D_M, joint_bias=True)

            for name, cfg in configs.items():
                errors: list[float] = []
                deltas_geometry: list[np.ndarray] = []
                raw[name]["bounds"].append(
                    joint_bound.rmse_bound_m if cfg.estimates_nuisance
                    else oracle_bound.rmse_bound_m
                )
                for z, x0 in zip(measurements, starts):
                    result = solve_localization(z, anchors, cfg, meas, x0=x0)
                    if not result.converged:
                        raw[name]["failed"] += 1
                        continue
                    delta = result.position - p_true
                    sq_error = float(delta @ delta)
                    errors.append(sq_error)
                    raw[name]["deltas"].append(delta)
                    deltas_geometry.append(delta)
                    raw[name]["iterations"].append(result.n_iter)
                    raw[name]["objectives"].append(result.objective)
                    if "b" in result.params:
                        b_hat = result.params["b"]
                        raw[name]["b_hats"].append(b_hat)
                        if cfg.uses_nuisance_bounds:
                            raw[name]["at_bound"].append(
                                b_hat <= 1e-5 or b_hat >= cfg.b_max_m - 1e-5
                            )
                raw[name]["errors_by_geometry"].append(np.asarray(errors, dtype=float))
                raw[name]["deltas_by_geometry"].append(
                    np.asarray(deltas_geometry, dtype=float).reshape(-1, 2)
                )

        for name, cfg in configs.items():
            item = raw[name]
            nonempty = [v for v in item["errors_by_geometry"] if len(v)]
            squared = np.concatenate(nonempty) if nonempty else np.array([])
            deltas = np.asarray(item["deltas"], dtype=float).reshape(-1, 2)
            geometry_bias_magnitudes = np.array(
                [
                    np.linalg.norm(v.mean(axis=0))
                    for v in item["deltas_by_geometry"]
                    if len(v)
                ],
                dtype=float,
            )
            if len(squared):
                rmse = float(np.sqrt(np.mean(squared)))
                ci = _bootstrap_rmse_ci(nonempty, rng_boot)
                bias_vec = deltas.mean(axis=0)
            else:
                rmse = float("nan")
                ci = (float("nan"), float("nan"))
                bias_vec = np.array([np.nan, np.nan])
            bound_rms = float(np.sqrt(np.mean(np.square(item["bounds"]))))
            summaries.append({
                "b_true_m": b_true,
                "variant": name,
                "estimates_b": cfg.estimates_nuisance,
                "position_bounded": cfg.uses_position_bounds,
                "nuisance_bounded": cfg.uses_nuisance_bounds,
                "n_attempted": n_geometries * n_trials,
                "n_converged": int(len(squared)),
                "n_failed": int(item["failed"]),
                "rmse_m": rmse,
                "rmse_geometry_bootstrap_ci_m": list(ci),
                "bias_vector_m": [float(v) for v in bias_vec],
                "pooled_bias_magnitude_m": float(np.linalg.norm(bias_vec)),
                "mean_geometry_bias_magnitude_m": float(np.mean(geometry_bias_magnitudes)),
                "rms_geometry_bias_magnitude_m": float(
                    np.sqrt(np.mean(geometry_bias_magnitudes**2))
                ),
                "median_error_m": float(np.median(np.sqrt(squared))) if len(squared) else None,
                "mean_ipopt_iterations": float(np.mean(item["iterations"])) if item["iterations"] else None,
                "mean_weighted_sse": float(np.mean(item["objectives"])) if item["objectives"] else None,
                "mean_b_hat_m": float(np.mean(item["b_hats"])) if item["b_hats"] else None,
                "b_boundary_fraction": float(np.mean(item["at_bound"])) if item["at_bound"] else None,
                "classical_crlb_rms_m": bound_rms,
                "rmse_over_classical_crlb": rmse / bound_rms if len(squared) else None,
                "crlb_interpretation": (
                    "oracle position-only bound"
                    if not cfg.estimates_nuisance
                    else "unconstrained augmented diagnostic; not a bound when box is active"
                ),
            })

    return {
        "meta": {
            "design": "paired factorial range-bias study",
            "n_geometries": n_geometries,
            "trials_per_geometry": n_trials,
            "n_anchors": 10,
            "sigma_d_m": SIGMA_D_M,
            "b_true_values_m": list(B_TRUE_VALUES),
            "b_max_m": B_MAX_M,
            "seed": seed,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summaries": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "experiments" / "factorial_results.json",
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
            f"b={row['b_true_m']:>4.0f}  {row['variant']:<37} "
            f"RMSE={row['rmse_m']:6.2f} m  "
            f"geom-bias={row['mean_geometry_bias_magnitude_m']:6.2f} m  "
            f"fail={row['n_failed']}"
        )


if __name__ == "__main__":
    main()
