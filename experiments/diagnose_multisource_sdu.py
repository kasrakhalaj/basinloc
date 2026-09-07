"""Deep diagnostic for the SDU iteration loop used in the multi-source study.

This script is intentionally *not* a replacement estimator.  It traces one long,
paired SDU trajectory per fixed scene, records every iteration, and reports:

* localization error and ML objective at each iteration,
* sparse candidate/support sizes,
* how often newly injected ML locations survive candidate selection next iteration,
* whether the current P/sigma numerical bounds are active,
* exact same-process repeatability for a fixed scene/seed,
* fixed-cohort checkpoint means so candidate failures cannot create survivor bias.

Ground-truth source locations are used only to compute diagnostic errors after each
iteration; they are never fed to sparse recovery, clustering, ML, or dictionary update.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.multisource import (
    MultiSourceConfig,
    SparseCandidateError,
    _replace_weak_grid_points,
    match_centers_to_reference,
    matched_position_errors,
    refine_ml_slsqp,
    regular_grid,
    relative_rmse,
    sample_scene_latents,
    scene_from_latents,
    sparse_kmeans_initializer,
)
from src.research import provenance

BASE_SEED = 611_035
SIGMAS = (2, 4, 6, 8)
# Match experiments/multisource_paper_validation.py exactly for Fig. 9-type sweeps.
FIG9_SWEEP_CODES = {2: 42, 4: 44, 6: 46, 8: 48}
CHECKPOINTS = (1, 3, 5, 7, 9, 11, 13, 15)


def _seed(*parts: int) -> int:
    ss = np.random.SeedSequence([BASE_SEED, *(int(x) for x in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _changed_rows(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.any(np.asarray(before) != np.asarray(after), axis=1))


def _trace_scene(
    cfg: MultiSourceConfig,
    scene,
    algorithm_seed: int,
    max_iterations: int,
) -> list[dict]:
    grid = regular_grid(cfg)
    powers = np.full(cfg.n_sources, 0.5 * (cfg.power_low_mw + cfg.power_high_mw))
    sigma_db = 0.5 * (cfg.shadow_sigma_low_db + cfg.shadow_sigma_high_db)
    last_positions: np.ndarray | None = None
    injected_rows = np.empty(0, dtype=int)
    trace: list[dict] = []

    for i in range(max_iterations):
        try:
            init = sparse_kmeans_initializer(
                scene.observed_rss_linear,
                scene.sensors,
                grid,
                cfg,
                algorithm_seed + i,
            )
        except SparseCandidateError as exc:
            trace.append({
                "iteration": i + 1,
                "status": "candidate_failure",
                "candidate_count": int(exc.candidate_count),
                "solver_nonzero_count": int(exc.nonzero_count),
                "failure": str(exc),
                "injected_rows_from_previous": int(len(injected_rows)),
                "injected_rows_selected": 0,
                "injected_survival_fraction": 0.0 if len(injected_rows) else None,
            })
            break

        centers = init.centers.copy()
        if last_positions is not None:
            centers, perm = match_centers_to_reference(centers, last_positions)
        else:
            perm = tuple(range(cfg.n_sources))

        selected_injected = int(np.count_nonzero(init.mask[injected_rows])) if len(injected_rows) else 0
        s = np.asarray(init.weights, dtype=float)
        scale = max(float(np.max(np.abs(s))), 1.0)
        eps = max(1e-15, 1e-12 * scale)
        positive_nonzero = int(np.count_nonzero(s > eps))
        signed_nonzero = int(np.count_nonzero(np.abs(s) > eps))

        est = refine_ml_slsqp(
            scene.observed_rss_linear,
            scene.sensors,
            centers,
            powers,
            sigma_db,
            cfg,
        )
        errors = matched_position_errors(scene.sources, est.positions)

        # These are *implementation* bounds.  The paper's printed Eq. (12) only
        # lists ROI constraints on source coordinates; the simulation section later
        # states these P/sigma ranges for random data generation.
        p_tol = max(1e-5, 1e-8 * cfg.power_high_mw)
        s_tol = 1e-7
        p_low_hits = int(np.count_nonzero(np.abs(est.powers_mw - cfg.power_low_mw) <= p_tol))
        p_high_hits = int(np.count_nonzero(np.abs(est.powers_mw - cfg.power_high_mw) <= p_tol))
        sigma_low_hit = bool(abs(est.shadow_sigma_db - cfg.shadow_sigma_low_db) <= s_tol)
        sigma_high_hit = bool(abs(est.shadow_sigma_db - cfg.shadow_sigma_high_db) <= s_tol)

        trace.append({
            "iteration": i + 1,
            "status": "ok" if est.converged else "ml_failure",
            "converged": bool(est.converged),
            "solver_message": est.status_msg,
            "objective": float(est.objective),
            "rrmse": float(relative_rmse(errors, cfg)),
            "rmse_m": float(np.sqrt(np.mean(errors**2))),
            "max_error_m": float(np.max(errors)),
            "estimated_positions_m": np.asarray(est.positions, float).tolist(),
            "estimated_powers_mw": np.asarray(est.powers_mw, float).tolist(),
            "estimated_sigma_db": float(est.shadow_sigma_db),
            "candidate_count": int(init.mask.sum()),
            "positive_nonzero_count": positive_nonzero,
            "signed_nonzero_count": signed_nonzero,
            "solver_nonzero_count": int(init.nonzero_count),
            "solver_iterations": int(init.solver_iterations),
            "center_match_permutation": [int(x) for x in perm],
            "injected_rows_from_previous": int(len(injected_rows)),
            "injected_rows_selected": selected_injected,
            "injected_survival_fraction": (
                float(selected_injected / len(injected_rows)) if len(injected_rows) else None
            ),
            "power_generation_box_hits": p_low_hits + p_high_hits,
            "power_at_generation_lower_bound": p_low_hits,
            "power_at_generation_upper_bound": p_high_hits,
            "sigma_generation_box_hit": bool(sigma_low_hit or sigma_high_hit),
            "sigma_at_generation_lower_bound": sigma_low_hit,
            "sigma_at_generation_upper_bound": sigma_high_hit,
        })

        if not est.converged:
            break
        powers = est.powers_mw.copy()
        sigma_db = float(est.shadow_sigma_db)
        last_positions = est.positions.copy()

        if i + 1 < max_iterations:
            old_grid = grid
            grid = _replace_weak_grid_points(old_grid, init.weights, est.positions)
            injected_rows = _changed_rows(old_grid, grid)

    return trace


def _same_process_repeatability(cfg: MultiSourceConfig, sigma: int) -> dict:
    code = FIG9_SWEEP_CODES[sigma]
    scene_seed = _seed(code, 10_001, 0)
    algorithm_seed = _seed(code, 20_003, 0)
    latents = sample_scene_latents(cfg.n_sensors, cfg.n_sources, np.random.default_rng(scene_seed))
    sigma_cfg = replace(cfg, shadow_sigma_db=float(sigma))
    scene = scene_from_latents(sigma_cfg, latents)
    a = _trace_scene(sigma_cfg, scene, algorithm_seed, 3)
    b = _trace_scene(sigma_cfg, scene, algorithm_seed, 3)
    exact = json.dumps(a, sort_keys=True, allow_nan=True) == json.dumps(b, sort_keys=True, allow_nan=True)
    return {
        "sigma_db": sigma,
        "scene_seed": scene_seed,
        "algorithm_seed": algorithm_seed,
        "exact_repeatability_same_process": bool(exact),
    }


def _summary_for_rows(rows: list[dict], *, n_total: int) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    rr = np.asarray([r["rrmse"] for r in ok], dtype=float)
    rm = np.asarray([r["rmse_m"] for r in ok], dtype=float)
    survival = np.asarray([
        r["injected_survival_fraction"]
        for r in ok
        if r.get("injected_survival_fraction") is not None
    ], dtype=float)
    return {
        "n_total": int(n_total),
        "n_valid": int(len(ok)),
        "valid_rate": float(len(ok) / n_total) if n_total else float("nan"),
        "mean_rrmse": float(np.mean(rr)) if len(rr) else float("nan"),
        "ensemble_rrmse": float(np.sqrt(np.mean(rr**2))) if len(rr) else float("nan"),
        "ensemble_rmse_m": float(np.sqrt(np.mean(rm**2))) if len(rm) else float("nan"),
        "population": "successful trials only; complete-cohort summaries condition on future success",
        "median_rrmse": float(np.median(rr)) if len(rr) else float("nan"),
        "mean_rmse_m": float(np.mean(rm)) if len(rm) else float("nan"),
        "median_injected_survival_fraction": float(np.median(survival)) if len(survival) else float("nan"),
        "power_generation_box_hits": int(sum(r.get("power_generation_box_hits", 0) for r in ok)),
        "sigma_generation_box_hits": int(sum(bool(r.get("sigma_generation_box_hit", False)) for r in ok)),
    }


def _aggregate(records: list[dict], trials: int, max_iterations: int) -> tuple[list[dict], list[dict], list[dict]]:
    all_valid_summary: list[dict] = []
    complete_cohort_summary: list[dict] = []
    cohort_info: list[dict] = []

    for sigma in SIGMAS:
        sigma_rows = [r for r in records if r["sigma_db"] == sigma]
        complete_trials: list[int] = []
        for t in range(trials):
            tr = [r for r in sigma_rows if r["trial"] == t]
            if len(tr) == max_iterations and all(r["status"] == "ok" for r in tr):
                complete_trials.append(t)
        cohort_info.append({
            "sigma_db": sigma,
            "complete_through_max_iteration": len(complete_trials),
            "trials": trials,
            "complete_rate": float(len(complete_trials) / trials) if trials else float("nan"),
            "complete_trial_ids": complete_trials,
        })

        for iteration in range(1, max_iterations + 1):
            rows_i = [r for r in sigma_rows if r["iteration"] == iteration]
            all_valid_summary.append({
                "sigma_db": sigma,
                "iteration": iteration,
                **_summary_for_rows(rows_i, n_total=trials),
            })
            cohort_rows = [r for r in rows_i if r["trial"] in complete_trials]
            complete_cohort_summary.append({
                "sigma_db": sigma,
                "iteration": iteration,
                **_summary_for_rows(cohort_rows, n_total=len(complete_trials)),
            })

    return all_valid_summary, complete_cohort_summary, cohort_info


def _checkpoints(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["iteration"] in CHECKPOINTS]


def run(
    trials: int,
    max_iterations: int,
    *,
    quick: bool = True,
    pool_factor: int = 2,
    min_separation_cells: float = 1.0,
    ml_bounds_mode: str = "generation_box",
) -> dict:
    cfg = MultiSourceConfig(
        n_sensors=120,
        n_sources=3,
        grid_points=121,
        candidate_selection="spatial_nms",
        candidate_pool_factor=pool_factor,
        candidate_min_separation_cells=min_separation_cells,
        bcs_max_iter=80 if quick else 10000,
        ml_max_iter=120 if quick else 400,
        ml_bounds_mode=ml_bounds_mode,
    )
    records: list[dict] = []

    for sigma in SIGMAS:
        code = FIG9_SWEEP_CODES[sigma]
        for trial in range(trials):
            scene_seed = _seed(code, 10_001, trial)
            algorithm_seed = _seed(code, 20_003, trial)
            sigma_cfg = replace(cfg, shadow_sigma_db=float(sigma))
            latents = sample_scene_latents(
                sigma_cfg.n_sensors,
                sigma_cfg.n_sources,
                np.random.default_rng(scene_seed),
            )
            scene = scene_from_latents(sigma_cfg, latents)
            for row in _trace_scene(sigma_cfg, scene, algorithm_seed, max_iterations):
                records.append({
                    "sigma_db": sigma,
                    "trial": trial,
                    "scene_seed": scene_seed,
                    "algorithm_seed": algorithm_seed,
                    **row,
                })

    all_valid, complete_cohort, cohort_info = _aggregate(records, trials, max_iterations)
    return {
        "meta": {
            "provenance": provenance(ROOT),
            "config": asdict(cfg),
            "purpose": "paired per-iteration SDU audit",
            "trials": trials,
            "max_iterations": max_iterations,
            "candidate_selection": "spatial_nms",
            "candidate_pool_factor": int(pool_factor),
            "candidate_min_separation_cells": float(min_separation_cells),
            "quick_solver_caps": bool(quick),
            "ml_bounds_mode": ml_bounds_mode,
            "fig9_seed_compatibility": "uses the same BASE_SEED and sweep codes as multisource_paper_validation.py",
            "truth_guardrail": "true source positions are used only for post-estimation diagnostic errors",
            "paper_constraint_audit": (
                "Printed Eq.12 constrains only source coordinates to the ROI. generation_box "
                "additionally bounds P and sigma to the simulation-generation ranges; "
                "positive_only removes those generation boxes while retaining only the "
                "physical positivity domain for P and sigma."
            ),
        },
        "repeatability_checks": [_same_process_repeatability(cfg, s) for s in SIGMAS],
        "cohort_info": cohort_info,
        "checkpoint_summary_all_currently_valid": _checkpoints(all_valid),
        "checkpoint_summary_fixed_complete_cohort": _checkpoints(complete_cohort),
        "per_iteration_summary_all_currently_valid": all_valid,
        "per_iteration_summary_fixed_complete_cohort": complete_cohort,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--max-iterations", type=int, default=15)
    ap.add_argument("--full-solver-caps", action="store_true")
    ap.add_argument("--candidate-pool-factor", type=int, default=2)
    ap.add_argument("--candidate-min-separation-cells", type=float, default=1.0)
    ap.add_argument(
        "--ml-bounds-mode",
        choices=("generation_box", "positive_only"),
        default="generation_box",
        help="ML parameter-domain audit; default preserves historical reproduction behavior",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "multisource_sdu_audit.json")
    args = ap.parse_args()
    if args.trials <= 0 or args.max_iterations <= 0:
        raise SystemExit("--trials and --max-iterations must be positive")
    result = run(
        args.trials,
        args.max_iterations,
        quick=not args.full_solver_caps,
        pool_factor=args.candidate_pool_factor,
        min_separation_cells=args.candidate_min_separation_cells,
        ml_bounds_mode=args.ml_bounds_mode,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps({
        "meta": result["meta"],
        "repeatability_checks": result["repeatability_checks"],
        "cohort_info": result["cohort_info"],
        "checkpoint_summary_fixed_complete_cohort": result["checkpoint_summary_fixed_complete_cohort"],
    }, indent=2, allow_nan=True))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
