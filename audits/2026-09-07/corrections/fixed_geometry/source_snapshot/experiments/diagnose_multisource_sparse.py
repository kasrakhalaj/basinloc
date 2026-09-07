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
    adaptive_candidate_mask,
    localization_dictionary,
    regular_grid,
    simulate_scene,
    spatial_nms_candidate_mask,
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
    order = np.argsort(s)[::-1]
    top = s[order[: min(10, len(s))]]
    mx = max(float(top[0]), np.finfo(float).tiny)
    eps = max(1e-15, 1e-12 * mx)
    positive = s[s > eps]

    # Literal paper reading on the full N-vector. The paper's experiments are in
    # MATLAB, whose std(vector) default uses N-1 normalization. Therefore ddof=1 is
    # the primary reproduction semantics; ddof=0 is retained only as a historical audit.
    std_full_ddof0 = float(np.std(s, ddof=0))
    std_full_ddof1 = float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    threshold = float(mx - std_full_ddof1)
    mask = s >= threshold
    threshold_ddof0 = float(mx - std_full_ddof0)
    mask_ddof0 = s >= threshold_ddof0

    # Diagnostic-only alternative semantics: compute std only over recovered positive
    # coefficients.  The paper does NOT explicitly say to do this; reporting it helps
    # distinguish a threshold-semantics mismatch from a sparse-recovery mismatch.
    if len(positive):
        std_positive_ddof0 = float(np.std(positive, ddof=0))
        std_positive_ddof1 = float(np.std(positive, ddof=1)) if len(positive) > 1 else 0.0
        thr_pos0 = float(mx - std_positive_ddof0)
        thr_pos1 = float(mx - std_positive_ddof1)
        count_pos0 = int(np.count_nonzero(s >= thr_pos0))
        count_pos1 = int(np.count_nonzero(s >= thr_pos1))
    else:
        std_positive_ddof0 = std_positive_ddof1 = 0.0
        thr_pos0 = thr_pos1 = mx
        count_pos0 = count_pos1 = 0

    kth = float(top[k - 1]) if len(top) >= k else float('nan')
    required_std_for_k = float(mx - kth) if np.isfinite(kth) else float('nan')

    return {
        "threshold": threshold,
        "candidate_count": int(mask.sum()),
        "passes_k_candidate_requirement": bool(mask.sum() >= k),
        "positive_nonzero_count": int(len(positive)),
        "max_weight": float(top[0]),
        "second_to_max": float(top[1] / mx) if len(top) > 1 else float("nan"),
        "third_to_max": float(top[2] / mx) if len(top) > 2 else float("nan"),
        "top10_indices": [int(x) for x in order[: min(10, len(s))]],
        "top10_weights": [float(x) for x in top],
        "threshold_semantics_audit": {
            "full_vector_ddof1_paper_matlab": {
                "std": std_full_ddof1,
                "threshold": threshold,
                "candidate_count": int(mask.sum()),
            },
            "full_vector_ddof0_historical": {
                "std": std_full_ddof0,
                "threshold": threshold_ddof0,
                "candidate_count": int(mask_ddof0.sum()),
            },
            "positive_only_ddof0_diagnostic": {
                "std": std_positive_ddof0,
                "threshold": thr_pos0,
                "candidate_count": count_pos0,
            },
            "positive_only_ddof1_diagnostic": {
                "std": std_positive_ddof1,
                "threshold": thr_pos1,
                "candidate_count": count_pos1,
            },
            "kth_weight": kth,
            "minimum_std_needed_to_retain_kth_weight": required_std_for_k,
            "full_ddof1_std_margin_vs_required": std_full_ddof1 - required_std_for_k,
        },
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
        signed = getattr(result, "signed_weights", None)
        signed_stats = _threshold_stats(signed, cfg.n_sources) if signed is not None else None
        top_idx = stats["top10_indices"]
        nearest = _pairwise_distances(grid[top_idx], sources).min(axis=1)
        spatial_mask = spatial_nms_candidate_mask(
            result.weights,
            grid,
            cfg.n_sources,
            pool_factor=cfg.candidate_pool_factor,
            min_separation_cells=cfg.candidate_min_separation_cells,
        )
        spatial_idx = np.flatnonzero(spatial_mask)
        spatial_nearest = (
            _pairwise_distances(grid[spatial_idx], sources).min(axis=1)
            if len(spatial_idx)
            else np.asarray([], dtype=float)
        )
        row = {
            "case": case,
            "method": method,
            "residual_ratio": float(result.residual_norm / max(np.linalg.norm(y), 1e-15)),
            "solver_iterations": int(result.iterations),
            "solver_active_count": int(result.active_count),
            **stats,
            "top10_distance_to_nearest_true_source_m": [float(x) for x in nearest],
            "experimental_spatial_nms_candidate_count": int(len(spatial_idx)),
            "experimental_spatial_nms_candidate_indices": [int(x) for x in spatial_idx],
            "experimental_spatial_nms_distance_to_nearest_true_source_m": [
                float(x) for x in spatial_nearest
            ],
        }
        if signed_stats is not None:
            signed_arr = np.asarray(signed, dtype=float).reshape(-1)
            signed_eps = max(1e-15, 1e-12 * max(float(np.max(np.abs(signed_arr))), 1e-15))
            signed_active = signed_arr[np.abs(signed_arr) > signed_eps]
            signed_active_std0 = float(np.std(signed_active, ddof=0)) if len(signed_active) else 0.0
            signed_active_std1 = float(np.std(signed_active, ddof=1)) if len(signed_active) > 1 else 0.0
            signed_max = float(np.max(signed_arr))
            row["signed_posterior_threshold_audit"] = signed_stats
            row["signed_active_only_threshold_audit_diagnostic"] = {
                "active_count": int(len(signed_active)),
                "std_ddof0": signed_active_std0,
                "candidate_count_ddof0": int(np.count_nonzero(signed_arr >= signed_max - signed_active_std0)),
                "std_ddof1": signed_active_std1,
                "candidate_count_ddof1": int(np.count_nonzero(signed_arr >= signed_max - signed_active_std1)),
            }
            row["signed_residual_ratio"] = float(
                np.linalg.norm(Phi @ signed_arr - y)
                / max(np.linalg.norm(y), 1e-15)
            )
        rows.append(row)
    return rows


def _ideal_power_range_audit(cfg: MultiSourceConfig, trials: int = 20000) -> dict:
    """How often Eq. (23) retains K entries for a perfect K-sparse power vector."""
    rng = np.random.default_rng(SEED + 1001)
    counts = np.zeros(cfg.n_sources + 1, dtype=int)
    pass_count = 0
    for _ in range(int(trials)):
        powers = rng.uniform(cfg.power_low_mw, cfg.power_high_mw, cfg.n_sources)
        s = np.zeros(cfg.grid_points, dtype=float)
        s[: cfg.n_sources] = powers
        count = int(adaptive_candidate_mask(s, cfg.n_sources).sum())
        counts[min(count, cfg.n_sources)] += 1
        pass_count += int(count >= cfg.n_sources)
    return {
        "trials": int(trials),
        "power_distribution_mw": [cfg.power_low_mw, cfg.power_high_mw],
        "candidate_count_histogram_capped_at_k": {
            str(i): int(counts[i]) for i in range(1, cfg.n_sources + 1)
        },
        "passes_k_rate": float(pass_count / max(int(trials), 1)),
        "fails_k_rate": float(1.0 - pass_count / max(int(trials), 1)),
    }


def _reference_bcs_monte_carlo(cfg: MultiSourceConfig, trials: int = 20) -> dict:
    """Small reproducible stress test of final-paper Eq. (23) after reference BCS."""
    rng = np.random.default_rng(SEED + 2002)
    grid = regular_grid(cfg)
    candidate_counts: list[int] = []
    spatial_candidate_counts: list[int] = []
    active_counts: list[int] = []
    residual_ratios: list[float] = []
    iterations: list[int] = []

    for _ in range(int(trials)):
        scene = simulate_scene(cfg, rng)
        Phi = localization_dictionary(scene.sensors, grid, cfg.path_loss_exponent)
        result = sparse_recovery_bcs_fast_rvm(
            scene.observed_rss_linear,
            Phi,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
        count = int(adaptive_candidate_mask(result.weights, cfg.n_sources).sum())
        spatial_count = int(spatial_nms_candidate_mask(
            result.weights,
            grid,
            cfg.n_sources,
            pool_factor=cfg.candidate_pool_factor,
            min_separation_cells=cfg.candidate_min_separation_cells,
        ).sum())
        candidate_counts.append(count)
        spatial_candidate_counts.append(spatial_count)
        active_counts.append(int(result.active_count))
        residual_ratios.append(
            float(result.residual_norm / max(np.linalg.norm(scene.observed_rss_linear), 1e-15))
        )
        iterations.append(int(result.iterations))

    passed = sum(c >= cfg.n_sources for c in candidate_counts)
    spatial_passed = sum(c >= cfg.n_sources for c in spatial_candidate_counts)
    return {
        "trials": int(trials),
        "candidate_counts": candidate_counts,
        "passes_k": int(passed),
        "passes_k_rate": float(passed / max(int(trials), 1)),
        "experimental_spatial_nms_candidate_counts": spatial_candidate_counts,
        "experimental_spatial_nms_passes_k": int(spatial_passed),
        "experimental_spatial_nms_passes_k_rate": float(
            spatial_passed / max(int(trials), 1)
        ),
        "median_active_count": float(np.median(active_counts)) if active_counts else float("nan"),
        "median_residual_ratio": float(np.median(residual_ratios)) if residual_ratios else float("nan"),
        "median_solver_iterations": float(np.median(iterations)) if iterations else float("nan"),
    }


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
    ideal_power_range_audit = _ideal_power_range_audit(cfg, trials=20000)
    reference_bcs_mc = _reference_bcs_monte_carlo(cfg, trials=20)

    return {
        "meta": {
            "purpose": "isolate sparse-recovery coefficient shape before K-means/ML",
            "seed": SEED,
            "config": asdict(cfg),
            "paper_threshold": "Thr = max(s_hat) - std(s_hat); MATLAB std uses N-1 normalization",
            "bcs_semantics": "reference-semantics port of Ji/Xue/Carin BCS_fast_rvm.m; fixed sigma2 during basis selection; signed full zero-padded weights",
            "guardrail": "active-only and positive-only threshold variants are diagnostics only, never the scientific path",
        },
        "ideal_exact_k_sparse_threshold": {
            "nonzero_powers_mw": [float(x) for x in powers],
            **ideal_stats,
        },
        "ideal_power_range_monte_carlo": ideal_power_range_audit,
        "reference_bcs_monte_carlo": reference_bcs_mc,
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
            "candidate_count_full_ddof1": row["threshold_semantics_audit"]["full_vector_ddof1_paper_matlab"]["candidate_count"],
            "candidate_count_positive_only_ddof0": row["threshold_semantics_audit"]["positive_only_ddof0_diagnostic"]["candidate_count"],
            "candidate_count_positive_only_ddof1": row["threshold_semantics_audit"]["positive_only_ddof1_diagnostic"]["candidate_count"],
            "std_margin_for_k": row["threshold_semantics_audit"]["full_ddof1_std_margin_vs_required"],
            "signed_candidate_count": (row.get("signed_posterior_threshold_audit") or {}).get("candidate_count"),
            "signed_active_candidate_count_ddof1": (row.get("signed_active_only_threshold_audit_diagnostic") or {}).get("candidate_count_ddof1"),
            "signed_residual_ratio": row.get("signed_residual_ratio"),
            "second_to_max": row["second_to_max"],
            "third_to_max": row["third_to_max"],
            "top3_distance_m": row["top10_distance_to_nearest_true_source_m"][:3],
            "spatial_nms_candidate_count": row["experimental_spatial_nms_candidate_count"],
            "spatial_nms_distances_m": row["experimental_spatial_nms_distance_to_nearest_true_source_m"],
        }, allow_nan=True))
    print("\nideal random-power Eq.23 audit:")
    print(json.dumps(result["ideal_power_range_monte_carlo"], indent=2, allow_nan=True))
    print("\nreference BCS + full-vector Eq.23 Monte Carlo:")
    print(json.dumps(result["reference_bcs_monte_carlo"], indent=2, allow_nan=True))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
