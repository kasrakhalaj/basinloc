"""Focused sparse-front-end diagnostic for the Chu et al. multi-source study.

This script intentionally stops *before* K-means and ML refinement.  It asks whether
our sparse solvers produce the coefficient shape that the paper's Eq. (23)

    Thr = max(s_hat) - std(s_hat)

needs in order to leave at least K candidate grid points.

The controlled cases separate four effects:
1. the threshold itself on an exactly K-sparse vector,
2. sparse recovery when sources are exactly on-grid and noiseless,
3. off-grid leakage without shadow fading,
4. off-grid recovery with paired 2 dB / 4 dB shadow fading.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.multisource import (
    MultiSourceConfig,
    localization_dictionary,
    regular_grid,
    sparse_recovery_bcs_em,
    sparse_recovery_bcs_fast_rvm,
    sparse_recovery_fista,
)

SEED = 314159


def _pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.atleast_2d(np.asarray(a, dtype=float))
    bb = np.atleast_2d(np.asarray(b, dtype=float))
    return np.linalg.norm(aa[:, None, :] - bb[None, :, :], axis=2)


def _observed(
    sensors: np.ndarray,
    sources: np.ndarray,
    powers_mw: np.ndarray,
    alpha: float,
    shadow_standard_normal: np.ndarray,
    sigma_db: float,
) -> np.ndarray:
    d = np.maximum(_pairwise_distances(sensors, sources), 1.0)
    shadow_db = float(sigma_db) * np.asarray(shadow_standard_normal, dtype=float)
    return np.sum(
        np.asarray(powers_mw, dtype=float)[None, :]
        * d ** (-float(alpha))
        * 10.0 ** (shadow_db / 10.0),
        axis=1,
    )


def _run_solver(method: str, y: np.ndarray, Phi: np.ndarray, cfg: MultiSourceConfig):
    power_scale = 0.5 * (cfg.power_low_mw + cfg.power_high_mw)
    if method == "bcs_fast_rvm":
        return sparse_recovery_bcs_fast_rvm(
            y,
            Phi,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    if method == "bcs_em":
        return sparse_recovery_bcs_em(
            y,
            Phi,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            alpha_max=cfg.bcs_alpha_max,
            damping=cfg.bcs_damping,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    if method == "fista":
        w = sparse_recovery_fista(
            y,
            Phi,
            cfg.l1_lambda,
            cfg.fista_max_iter,
            cfg.fista_tol,
            coefficient_scale=power_scale,
        )
        # Match the tiny result interface needed by this diagnostic.
        class Result:
            pass
        out = Result()
        out.weights = w
        out.solver = "fista"
        out.iterations = cfg.fista_max_iter
        out.residual_norm = float(np.linalg.norm(Phi @ w - y))
        out.active_count = int(np.count_nonzero(w > max(1e-15, 1e-12 * float(np.max(w)))))
        return out
    raise ValueError(method)


def _threshold_stats(weights: np.ndarray, k: int) -> dict:
    s = np.asarray(weights, dtype=float).reshape(-1)
    threshold = float(np.max(s) - np.std(s))
    mask = s >= threshold
    order = np.argsort(s)[::-1]
    top = s[order[: min(10, len(s))]]
    mx = max(float(top[0]), np.finfo(float).tiny)
    return {
        "threshold": threshold,
        "candidate_count": int(mask.sum()),
        "passes_k_candidate_requirement": bool(mask.sum() >= k),
        "positive_nonzero_count": int(np.count_nonzero(s > max(1e-15, 1e-12 * mx))),
        "max_weight": float(top[0]),
        "second_to_max": float(top[1] / mx) if len(top) > 1 else float("nan"),
        "third_to_max": float(top[2] / mx) if len(top) > 2 else float("nan"),
        "top10_indices": [int(x) for x in order[: min(10, len(s))]],
        "top10_weights": [float(x) for x in top],
    }


def _solver_case(
    case: str,
    sensors: np.ndarray,
    sources: np.ndarray,
    powers: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    cfg: MultiSourceConfig,
) -> list[dict]:
    Phi = localization_dictionary(sensors, grid, cfg.path_loss_exponent)
    rows: list[dict] = []
    for method in ("bcs_fast_rvm", "bcs_em", "fista"):
        result = _run_solver(method, y, Phi, cfg)
        stats = _threshold_stats(result.weights, cfg.n_sources)
        top_idx = stats["top10_indices"]
        nearest = _pairwise_distances(grid[top_idx], sources).min(axis=1)
        rows.append({
            "case": case,
            "method": method,
            "residual_ratio": float(result.residual_norm / max(np.linalg.norm(y), 1e-15)),
            "solver_iterations": int(result.iterations),
            "solver_active_count": int(result.active_count),
            **stats,
            "top10_distance_to_nearest_true_source_m": [float(x) for x in nearest],
        })
    return rows


def run() -> dict:
    cfg = MultiSourceConfig(
        n_sensors=90,
        n_sources=3,
        grid_points=441,
        path_loss_exponent=2.5,
        shadow_sigma_db=4.0,
        power_low_mw=2000.0,
        power_high_mw=4000.0,
        sparse_method="bcs_fast_rvm",
    )
    rng = np.random.default_rng(SEED)
    grid = regular_grid(cfg)
    sensors = np.column_stack([
        rng.uniform(0.0, cfg.roi_width_m, cfg.n_sensors),
        rng.uniform(0.0, cfg.roi_height_m, cfg.n_sensors),
    ])
    powers = np.array([2200.0, 3000.0, 3800.0], dtype=float)

    # Pick three well-separated interior grid points so the noiseless on-grid case is
    # identifiable without edge/pathological coincidences.
    side = int(round(np.sqrt(cfg.grid_points)))
    on_idx = np.array([5 * side + 5, 10 * side + 15, 16 * side + 8], dtype=int)
    on_sources = grid[on_idx].copy()

    # Half-cell offsets produce a deliberately off-grid scene while staying in the ROI.
    cell_x = cfg.roi_width_m / (side - 1)
    cell_y = cfg.roi_height_m / (side - 1)
    offsets = np.array([[0.45, 0.35], [-0.40, 0.30], [0.30, -0.45]]) * np.array([cell_x, cell_y])
    off_sources = on_sources + offsets
    shadow_z = rng.normal(0.0, 1.0, size=(cfg.n_sensors, cfg.n_sources))

    zeros = np.zeros_like(shadow_z)
    cases = [
        (
            "on_grid_no_shadow",
            on_sources,
            _observed(sensors, on_sources, powers, cfg.path_loss_exponent, zeros, 0.0),
        ),
        (
            "off_grid_no_shadow",
            off_sources,
            _observed(sensors, off_sources, powers, cfg.path_loss_exponent, zeros, 0.0),
        ),
        (
            "off_grid_shadow_2db",
            off_sources,
            _observed(sensors, off_sources, powers, cfg.path_loss_exponent, shadow_z, 2.0),
        ),
        (
            "off_grid_shadow_4db",
            off_sources,
            _observed(sensors, off_sources, powers, cfg.path_loss_exponent, shadow_z, 4.0),
        ),
    ]

    rows: list[dict] = []
    for case, sources, y in cases:
        rows.extend(_solver_case(case, sensors, sources, powers, y, grid, cfg))

    # This is not a solver result.  It exposes a property of Eq. (23) itself: on an
    # exactly K-sparse vector with unequal powers and hundreds of zeros, std(s) is small
    # compared with max(s), so the threshold can retain only the largest coefficient.
    ideal = np.zeros(cfg.grid_points, dtype=float)
    ideal[on_idx] = powers
    ideal_stats = _threshold_stats(ideal, cfg.n_sources)

    return {
        "meta": {
            "purpose": "isolate sparse-recovery coefficient shape before K-means/ML",
            "seed": SEED,
            "config": asdict(cfg),
            "paper_threshold": "Thr = max(s_hat) - std(s_hat)",
            "guardrail": "diagnostic only; this does not claim an exact MATLAB BCS_fast_rvm reproduction",
        },
        "ideal_exact_k_sparse_threshold": {
            "nonzero_powers_mw": [float(x) for x in powers],
            **ideal_stats,
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="results/multisource_sparse_diagnostic.json",
        help="JSON output path",
    )
    args = parser.parse_args()
    result = run()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")

    ideal = result["ideal_exact_k_sparse_threshold"]
    print("ideal exact-K sparse threshold:")
    print(json.dumps({
        "candidate_count": ideal["candidate_count"],
        "threshold": ideal["threshold"],
        "top10_weights": ideal["top10_weights"],
    }, indent=2))
    print("\ncontrolled sparse cases:")
    for row in result["rows"]:
        print(json.dumps({
            "case": row["case"],
            "method": row["method"],
            "residual_ratio": row["residual_ratio"],
            "solver_active_count": row["solver_active_count"],
            "positive_nonzero_count": row["positive_nonzero_count"],
            "candidate_count": row["candidate_count"],
            "second_to_max": row["second_to_max"],
            "third_to_max": row["third_to_max"],
            "top3_distance_m": row["top10_distance_to_nearest_true_source_m"][:3],
        }, allow_nan=True))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
