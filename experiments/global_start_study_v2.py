"""Robust global-start study for RSSI localization.

This experiment answers a narrower and more defensible question than the historical
fixed-geometry efficiency runs:

    Does a structured start-selection strategy improve the best local optimum found
    under a fixed local-solve budget, across many geometries and noise realizations?

Key design choices
------------------
* Every dataset gets a fresh 50-point LHS candidate cloud.  Reusing one cloud across
  all noise realizations would understate start-selection variability.
* Geometry/target pairs are randomized and stratified into easy/medium/hard groups
  using RSS Fisher-information and convex-hull diagnostics.
* K-means is tested in two forms: the historical spatial centroid and an
  objective-aware "best member per cluster" representative.
* In nuisance-estimating mode 2, every selected position is lifted to its profiled
  (P0, beta) values before IPOPT.  This isolates *position-start selection* instead of
  confounding it with arbitrary nuisance initialization.
* Differential evolution is evaluated on the active mode's profiled objective; the
  old fixed-(P0,beta) DE helper is not a valid mode-2 comparator.
* A stronger independent reference pool is used only to define a best-known objective.
  It is never described as a proof of global optimality.
* Random starts are a deliberately cheap baseline.  Local IPOPT solve budget is equal;
  selection-stage objective evaluations are reported explicitly rather than hidden.

The primary endpoint is objective regret to the best-known solution.  Position error,
runtime, IPOPT evaluations, and the observed number of distinct optima are secondary.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Callable, Iterable

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anchors import generate_anchors, generate_target
from src.candidates import CandidateSet, generate_candidates, prescreen
from src.clustering import cluster_candidates, select_best_cluster_members
from src.geometry import DEFAULT_GEO
from src.geometry_design import GeometryMetrics, geometry_strata, rssi_geometry_metrics
from src.global_search import StartSelection, select_reduction_starts
from src.initializers import (
    differential_evolution_profiled_starts,
    hu_transformed_ls_initializer,
)
from src.profiling import profile_nuisance_at_position
from src.propagation import MeasurementConfig, RssiParams, simulate_rssi_measurements
from src.solver import SolveResult, SolverConfig, solve_localization


STRATEGIES = (
    "random3",
    "top3_profiled_cost",
    "kmeans_centroid3",
    "kmeans_best_member3",
    "reduction3",
    "hu_plus_top2",
    "differential_evolution3",
)


@dataclass(frozen=True)
class StudyConfig:
    n_geometries: int = 18
    n_trials: int = 20
    n_anchors: int = 10
    anchor_min_separation_m: float = 250.0
    candidate_count: int = 50
    survivor_count: int = 30
    cluster_k: int = 3
    strategy_budget: int = 3
    reference_candidate_count: int = 200
    reference_survivor_count: int = 80
    reference_solve_budget: int = 30
    bootstrap_reps: int = 1000
    seed: int = 84_000

    def __post_init__(self) -> None:
        if self.n_geometries < 3 or self.n_geometries % 3:
            raise ValueError("n_geometries must be a multiple of 3 and at least 3")
        if self.n_trials <= 0 or self.n_anchors < 4:
            raise ValueError("n_trials must be positive and n_anchors must be >= 4")
        if self.anchor_min_separation_m < 0.0:
            raise ValueError("anchor_min_separation_m must be non-negative")
        if self.candidate_count < 10:
            raise ValueError("candidate_count must be at least 10 for the DE comparator")
        if self.survivor_count < 3:
            raise ValueError("survivor_count must be at least 3")
        if not 3 <= self.strategy_budget <= self.survivor_count:
            raise ValueError("strategy_budget must be >=3 and <= survivor_count")
        if self.cluster_k != self.strategy_budget:
            raise ValueError("cluster_k must equal strategy_budget for equal local budgets")
        if self.survivor_count > self.candidate_count:
            raise ValueError("survivor_count cannot exceed candidate_count")
        if self.reference_survivor_count > self.reference_candidate_count:
            raise ValueError("reference_survivor_count cannot exceed reference_candidate_count")
        if self.reference_solve_budget < self.strategy_budget:
            raise ValueError("reference_solve_budget must be >= strategy_budget")
        if self.reference_solve_budget > self.reference_survivor_count:
            raise ValueError("reference_solve_budget cannot exceed reference_survivor_count")
        if self.bootstrap_reps <= 0:
            raise ValueError("bootstrap_reps must be positive")


@dataclass(frozen=True)
class GeometryCase:
    geometry: int
    stratum: str
    anchors: np.ndarray
    target: np.ndarray
    metrics: GeometryMetrics


@dataclass(frozen=True)
class StrategyRun:
    results: list[SolveResult]
    selection_objective_evals: int
    profiling_calls: int
    selection_wall_s: float
    reduction: StartSelection | None = None
    silhouette: float | None = None
    cluster_sizes: tuple[int, ...] | None = None


def _git_metadata() -> dict[str, object]:
    """Best-effort reproducibility metadata; never makes the experiment fail."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def _derived_seed(base: int, *parts: int) -> int:
    """Stable independent child seed, unaffected by loop reordering."""
    ss = np.random.SeedSequence([int(base), *(int(x) for x in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _best(results: Iterable[SolveResult]) -> SolveResult | None:
    converged = [r for r in results if r.converged and np.isfinite(r.objective)]
    return min(converged, key=lambda r: r.objective) if converged else None


def _geometry_cases(config: StudyConfig, meas: MeasurementConfig) -> list[GeometryCase]:
    """Generate random target/anchor pairs then stratify the *pairs* by difficulty."""
    raw: list[tuple[np.ndarray, np.ndarray, GeometryMetrics]] = []
    for geom_idx in range(config.n_geometries):
        anchors = generate_anchors(
            config.n_anchors,
            DEFAULT_GEO,
            seed=_derived_seed(config.seed, 10, geom_idx),
            min_separation_m=config.anchor_min_separation_m,
        )
        target = generate_target(
            DEFAULT_GEO,
            seed=_derived_seed(config.seed, 11, geom_idx),
            margin_frac=0.1,
        )
        metrics = rssi_geometry_metrics(
            target, anchors, meas.rssi.beta, meas.rssi.sigma_db
        )
        raw.append((anchors, target, metrics))

    labels = geometry_strata([metrics for _, _, metrics in raw])
    return [
        GeometryCase(i, labels[i], anchors, target, metrics)
        for i, (anchors, target, metrics) in enumerate(raw)
    ]


def _unique_positions(
    preferred: Iterable[np.ndarray],
    fallback: Iterable[np.ndarray],
    n: int,
    tol_m: float = 1e-6,
    geo=DEFAULT_GEO,
) -> np.ndarray:
    chosen: list[np.ndarray] = []
    for source in (preferred, fallback):
        for point in source:
            p = geo.clip(np.asarray(point, dtype=float).reshape(2))
            if not any(np.linalg.norm(p - q) <= tol_m for q in chosen):
                chosen.append(p)
            if len(chosen) == n:
                return np.asarray(chosen, dtype=float)
    if len(chosen) < n:
        raise RuntimeError(f"could not construct {n} distinct starts")
    return np.asarray(chosen, dtype=float)


def _lift_start(
    position: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
) -> tuple[np.ndarray, int]:
    """Use identical nuisance initialization policy for all position selectors."""
    p = cfg.geo.clip(np.asarray(position, dtype=float).reshape(2))
    if cfg.estimates_nuisance:
        prof = profile_nuisance_at_position(p, z, anchors, cfg, meas)
        return prof.theta, 1
    return p, 0


def _solve_positions(
    positions: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
) -> tuple[list[SolveResult], int]:
    results: list[SolveResult] = []
    profiling_calls = 0
    for p in np.atleast_2d(np.asarray(positions, dtype=float)):
        x0, n_profile = _lift_start(p, z, anchors, cfg, meas)
        profiling_calls += n_profile
        results.append(solve_localization(z, anchors, cfg, meas, x0=x0))
    return results, profiling_calls


def _reduction_positions(cand: CandidateSet, cfg: SolverConfig, budget: int) -> tuple[np.ndarray, StartSelection]:
    selection = select_reduction_starts(cand, cfg.geo, max_starts=budget)
    preferred = [cand.points[i] for i in selection.indices]
    fallback = [cand.points[i] for i in cand.survivor_idx]
    return _unique_positions(preferred, fallback, budget, geo=cfg.geo), selection


def _reference_positions(cand: CandidateSet, cfg: SolverConfig, budget: int) -> np.ndarray:
    """Diverse, objective-aware high-budget starts from an independent point cloud."""
    pieces: list[np.ndarray] = []
    top_n = min(10, budget, len(cand.survivor_idx))
    pieces.extend(cand.points[cand.survivor_idx[:top_n]])

    reduction = select_reduction_starts(cand, cfg.geo, max_starts=min(10, budget))
    pieces.extend(cand.points[reduction.indices])

    k_ref = min(10, budget, len(cand.survivors))
    clusters = cluster_candidates(cand.survivors, k=k_ref, seed=913)
    member_idx = select_best_cluster_members(
        cand.survivors, cand.survivor_costs, clusters
    )
    pieces.extend(cand.survivors[member_idx])

    fallback = [cand.points[i] for i in cand.survivor_idx]
    return _unique_positions(pieces, fallback, budget, geo=cfg.geo)


def _distinct_optima_count(results: list[SolveResult], tol_m: float = 1.0) -> int:
    """Descriptive count of distinct converged local optima in a high-budget probe."""
    reps: list[SolveResult] = []
    for result in sorted(
        (r for r in results if r.converged and np.isfinite(r.objective)),
        key=lambda r: r.objective,
    ):
        same = False
        for rep in reps:
            obj_tol = 1e-6 * (1.0 + abs(rep.objective))
            if (
                np.linalg.norm(result.position - rep.position) <= tol_m
                and abs(result.objective - rep.objective) <= obj_tol
            ):
                same = True
                break
        if not same:
            reps.append(result)
    return len(reps)


def _run_strategies(
    cand: CandidateSet,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
    trial_seed: int,
    budget: int,
) -> dict[str, StrategyRun]:
    if budget != 3:
        raise ValueError("current named strategies assume a budget of exactly 3")

    runs: dict[str, StrategyRun] = {}
    top_positions = cand.points[cand.survivor_idx[:budget]]

    # Random is intentionally cheaper: no screening objective is needed to select it.
    started = time.perf_counter()
    rng = np.random.default_rng(_derived_seed(trial_seed, 100))
    random_idx = rng.choice(len(cand.points), size=budget, replace=False)
    random_positions = cand.points[random_idx]
    selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(
        random_positions, z, anchors, cfg, meas
    )
    runs["random3"] = StrategyRun(
        results, selection_objective_evals=0, profiling_calls=n_profile,
        selection_wall_s=selection_wall,
    )

    # The top-3 ordering was already produced by the common 50-point prescreen.
    results, n_profile = _solve_positions(top_positions, z, anchors, cfg, meas)
    runs["top3_profiled_cost"] = StrategyRun(
        results, selection_objective_evals=len(cand.points), profiling_calls=n_profile,
        selection_wall_s=0.0,
    )

    started = time.perf_counter()
    clusters = cluster_candidates(
        cand.survivors, k=budget, seed=_derived_seed(trial_seed, 101)
    )
    centroid_positions = clusters.centroids.copy()
    kmeans_selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(
        centroid_positions, z, anchors, cfg, meas
    )
    runs["kmeans_centroid3"] = StrategyRun(
        results, selection_objective_evals=len(cand.points), profiling_calls=n_profile,
        selection_wall_s=kmeans_selection_wall,
        silhouette=clusters.silhouette,
        cluster_sizes=tuple(int(x) for x in clusters.sizes()),
    )

    started = time.perf_counter()
    member_idx = select_best_cluster_members(
        cand.survivors, cand.survivor_costs, clusters
    )
    member_positions = cand.survivors[member_idx]
    member_selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(member_positions, z, anchors, cfg, meas)
    runs["kmeans_best_member3"] = StrategyRun(
        results, selection_objective_evals=len(cand.points), profiling_calls=n_profile,
        selection_wall_s=kmeans_selection_wall + member_selection_wall,
        silhouette=clusters.silhouette,
        cluster_sizes=tuple(int(x) for x in clusters.sizes()),
    )

    started = time.perf_counter()
    reduction_positions, selection = _reduction_positions(cand, cfg, budget)
    selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(
        reduction_positions, z, anchors, cfg, meas
    )
    runs["reduction3"] = StrategyRun(
        results, selection_objective_evals=len(cand.points), profiling_calls=n_profile,
        selection_wall_s=selection_wall,
        reduction=selection,
    )

    started = time.perf_counter()
    hu = hu_transformed_ls_initializer(
        z, anchors, meas.rssi.p0_dbm, meas.rssi.beta, meas.rssi.sigma_db,
        meas.rssi.d0_m,
    )
    hu_positions = _unique_positions(
        [hu, *top_positions[: budget - 1]],
        top_positions,
        budget,
        geo=cfg.geo,
    )
    selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(hu_positions, z, anchors, cfg, meas)
    runs["hu_plus_top2"] = StrategyRun(
        results, selection_objective_evals=len(cand.points), profiling_calls=n_profile,
        selection_wall_s=selection_wall,
    )

    started = time.perf_counter()
    de_positions, de_evals = differential_evolution_profiled_starts(
        z, anchors, cfg, meas, max_evals=len(cand.points), n_starts=budget,
        seed=_derived_seed(trial_seed, 102),
    )
    selection_wall = time.perf_counter() - started
    results, n_profile = _solve_positions(de_positions, z, anchors, cfg, meas)
    runs["differential_evolution3"] = StrategyRun(
        results, selection_objective_evals=de_evals, profiling_calls=n_profile,
        selection_wall_s=selection_wall,
    )
    return runs


def _bootstrap_ci_by_geometry(
    rows: list[dict],
    value: Callable[[dict], float | None],
    statistic: Callable[[np.ndarray], float],
    reps: int,
    seed: int,
) -> list[float | None]:
    geometry_ids = sorted({int(r["geometry"]) for r in rows})
    if not geometry_ids:
        return [None, None]
    by_geometry = {g: [r for r in rows if int(r["geometry"]) == g] for g in geometry_ids}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(reps):
        sampled = rng.choice(geometry_ids, size=len(geometry_ids), replace=True)
        vals: list[float] = []
        for g in sampled:
            for row in by_geometry[int(g)]:
                v = value(row)
                if v is not None and np.isfinite(v):
                    vals.append(float(v))
        if vals:
            estimates.append(float(statistic(np.asarray(vals, dtype=float))))
    if not estimates:
        return [None, None]
    return [
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    ]


def _summarize(records: list[dict], config: StudyConfig) -> list[dict]:
    summaries: list[dict] = []
    for mode in (1, 2):
        for strategy in STRATEGIES:
            base = [r for r in records if r["mode"] == mode and r["strategy"] == strategy]
            for stratum in ("all", "easy", "medium", "hard"):
                rows = base if stratum == "all" else [r for r in base if r["geometry_stratum"] == stratum]
                if not rows:
                    continue
                regrets = np.asarray(
                    [r["objective_regret"] for r in rows if r["objective_regret"] is not None],
                    dtype=float,
                )
                errors = np.asarray(
                    [r["position_error_m"] for r in rows if r["position_error_m"] is not None],
                    dtype=float,
                )
                success = np.asarray([float(r["success_best_known"]) for r in rows])
                summary = {
                    "mode": mode,
                    "strategy": strategy,
                    "stratum": stratum,
                    "n_datasets": len(rows),
                    "n_geometries": len({r["geometry"] for r in rows}),
                    "best_known_success_rate": float(np.mean(success)),
                    "success_rate_geometry_bootstrap_95_ci": _bootstrap_ci_by_geometry(
                        rows, lambda r: float(r["success_best_known"]), np.mean,
                        config.bootstrap_reps,
                        _derived_seed(config.seed, 200, mode, STRATEGIES.index(strategy), len(rows)),
                    ),
                    "median_objective_regret": float(np.median(regrets)) if len(regrets) else None,
                    "p90_objective_regret": float(np.percentile(regrets, 90)) if len(regrets) else None,
                    "median_regret_geometry_bootstrap_95_ci": _bootstrap_ci_by_geometry(
                        rows, lambda r: r["objective_regret"], np.median,
                        config.bootstrap_reps,
                        _derived_seed(config.seed, 201, mode, STRATEGIES.index(strategy), len(rows)),
                    ),
                    "median_position_error_m": float(np.median(errors)) if len(errors) else None,
                    "p90_position_error_m": float(np.percentile(errors, 90)) if len(errors) else None,
                    "mean_converged_solves": float(np.mean([r["converged_solves"] for r in rows])),
                    "mean_local_objective_evals": float(np.mean([r["local_objective_evals"] for r in rows])),
                    "mean_ipopt_iterations": float(np.mean([r["ipopt_iterations"] for r in rows])),
                    "mean_local_solver_runtime_s": float(np.mean([r["local_solver_runtime_s"] for r in rows])),
                    "mean_selection_objective_evals": float(np.mean([r["selection_objective_evals"] for r in rows])),
                    "mean_profiling_calls": float(np.mean([r["profiling_calls"] for r in rows])),
                }
                summaries.append(summary)
    return summaries


def _paired_vs_random(records: list[dict], config: StudyConfig) -> list[dict]:
    out: list[dict] = []
    for mode in (1, 2):
        random_rows = {
            (r["geometry"], r["trial"]): r
            for r in records
            if r["mode"] == mode and r["strategy"] == "random3"
        }
        for strategy in STRATEGIES:
            if strategy == "random3":
                continue
            rows = [r for r in records if r["mode"] == mode and r["strategy"] == strategy]
            paired: list[dict] = []
            wins = ties = losses = 0
            for row in rows:
                rnd = random_rows[(row["geometry"], row["trial"])]
                if row["objective_regret"] is None or rnd["objective_regret"] is None:
                    continue
                diff = float(row["objective_regret"] - rnd["objective_regret"])
                tol = max(float(row["objective_tolerance"]), float(rnd["objective_tolerance"]))
                if diff < -tol:
                    wins += 1
                elif diff > tol:
                    losses += 1
                else:
                    ties += 1
                err_diff = None
                if row["position_error_m"] is not None and rnd["position_error_m"] is not None:
                    err_diff = float(row["position_error_m"] - rnd["position_error_m"])
                paired.append({
                    "geometry": row["geometry"],
                    "regret_diff": diff,
                    "error_diff_m": err_diff,
                    "success_diff": float(row["success_best_known"]) - float(rnd["success_best_known"]),
                })
            if not paired:
                continue
            diffs = np.asarray([r["regret_diff"] for r in paired], dtype=float)
            err_diffs = np.asarray(
                [r["error_diff_m"] for r in paired if r["error_diff_m"] is not None],
                dtype=float,
            )
            out.append({
                "mode": mode,
                "strategy": strategy,
                "n_pairs": len(paired),
                "objective_win_rate_vs_random": wins / len(paired),
                "objective_tie_rate_vs_random": ties / len(paired),
                "objective_loss_rate_vs_random": losses / len(paired),
                "mean_regret_difference_vs_random": float(np.mean(diffs)),
                "median_regret_difference_vs_random": float(np.median(diffs)),
                "mean_regret_difference_geometry_bootstrap_95_ci": _bootstrap_ci_by_geometry(
                    paired, lambda r: r["regret_diff"], np.mean, config.bootstrap_reps,
                    _derived_seed(config.seed, 300, mode, STRATEGIES.index(strategy)),
                ),
                "mean_success_rate_delta_vs_random": float(np.mean([r["success_diff"] for r in paired])),
                "median_position_error_difference_m_vs_random": (
                    float(np.median(err_diffs)) if len(err_diffs) else None
                ),
            })
    return out


def _dataset_diagnostics(datasets: list[dict]) -> list[dict]:
    out: list[dict] = []
    for mode in (1, 2):
        for stratum in ("all", "easy", "medium", "hard"):
            rows = [d for d in datasets if d.get("mode") == mode and not d.get("reference_failed")]
            if stratum != "all":
                rows = [d for d in rows if d.get("geometry_stratum") == stratum]
            if not rows:
                continue
            distinct = np.asarray([d["reference_distinct_optima"] for d in rows], dtype=float)
            out.append({
                "mode": mode,
                "stratum": stratum,
                "n_datasets": len(rows),
                "multi_observed_optima_rate": float(np.mean(distinct > 1)),
                "mean_observed_optima": float(np.mean(distinct)),
                "max_observed_optima": int(np.max(distinct)),
                "median_reference_position_spread_m": float(np.median([d["reference_position_spread_m"] for d in rows])),
            })
    return out


def run_study(config: StudyConfig, progress: bool = True) -> dict:
    started = time.perf_counter()
    meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0))
    cases = _geometry_cases(config, meas)
    records: list[dict] = []
    datasets: list[dict] = []

    for case in cases:
        if progress:
            print(
                f"geometry {case.geometry + 1}/{config.n_geometries} "
                f"[{case.stratum}] CRLB={case.metrics.crlb_rmse_m:.1f} m"
            )
        for trial in range(config.n_trials):
            dataset_seed = _derived_seed(config.seed, 20, case.geometry, trial)
            noise_seed = _derived_seed(dataset_seed, 1)
            candidate_seed = _derived_seed(dataset_seed, 2)
            reference_seed = _derived_seed(dataset_seed, 3)
            noise_rng = np.random.default_rng(noise_seed)
            z = simulate_rssi_measurements(case.target, case.anchors, meas.rssi, noise_rng)

            # Fresh position cloud for every dataset; shared across modes for pairing.
            candidate_points = generate_candidates(
                config.candidate_count, DEFAULT_GEO,
                seed=candidate_seed,
            )
            reference_points = generate_candidates(
                config.reference_candidate_count, DEFAULT_GEO,
                seed=reference_seed,
            )

            for mode in (1, 2):
                cfg = SolverConfig(mode=mode, geo=DEFAULT_GEO, screening_nuisance="profiled")
                cand = prescreen(
                    z, case.anchors, cfg, meas, points=candidate_points,
                    n_survivors=config.survivor_count,
                )
                ref_cand = prescreen(
                    z, case.anchors, cfg, meas, points=reference_points,
                    n_survivors=config.reference_survivor_count,
                )

                ref_positions = _reference_positions(
                    ref_cand, cfg, config.reference_solve_budget
                )
                ref_results, ref_profile_calls = _solve_positions(
                    ref_positions, z, case.anchors, cfg, meas
                )

                strategy_runs = _run_strategies(
                    cand, z, case.anchors, cfg, meas,
                    trial_seed=_derived_seed(dataset_seed, 4, mode),
                    budget=config.strategy_budget,
                )

                all_results = list(ref_results)
                for run in strategy_runs.values():
                    all_results.extend(run.results)
                reference = _best(all_results)
                if reference is None:
                    datasets.append({
                        "geometry": case.geometry,
                        "trial": trial,
                        "mode": mode,
                        "geometry_stratum": case.stratum,
                        "dataset_seed": dataset_seed,
                        "noise_seed": noise_seed,
                        "candidate_seed": candidate_seed,
                        "reference_seed": reference_seed,
                        "reference_failed": True,
                    })
                    continue

                tol = 1e-6 * (1.0 + abs(reference.objective))
                n_distinct = _distinct_optima_count(ref_results)
                ref_positions_conv = np.asarray(
                    [r.position for r in ref_results if r.converged], dtype=float
                )
                ref_spread = 0.0
                if len(ref_positions_conv) > 1:
                    ref_spread = float(np.max(
                        np.linalg.norm(
                            ref_positions_conv[:, None, :] - ref_positions_conv[None, :, :],
                            axis=2,
                        )
                    ))

                datasets.append({
                    "geometry": case.geometry,
                    "trial": trial,
                    "mode": mode,
                    "geometry_stratum": case.stratum,
                    "dataset_seed": dataset_seed,
                    "noise_seed": noise_seed,
                    "candidate_seed": candidate_seed,
                    "reference_seed": reference_seed,
                    "reference_failed": False,
                    "best_known_objective": float(reference.objective),
                    "reference_solve_budget": len(ref_results),
                    "reference_converged_solves": int(sum(r.converged for r in ref_results)),
                    "reference_profiling_calls": ref_profile_calls,
                    "reference_distinct_optima": n_distinct,
                    "reference_position_spread_m": ref_spread,
                    "candidate_best_cost": float(cand.best_cost),
                    "candidate_median_cost": float(cand.median_cost),
                })

                for strategy, run in strategy_runs.items():
                    winner = _best(run.results)
                    winner_obj = float(winner.objective) if winner is not None else None
                    regret = (
                        max(0.0, winner_obj - float(reference.objective))
                        if winner_obj is not None else None
                    )
                    records.append({
                        "geometry": case.geometry,
                        "geometry_stratum": case.stratum,
                        "trial": trial,
                        "mode": mode,
                        "dataset_seed": dataset_seed,
                        "strategy": strategy,
                        "solve_budget_used": len(run.results),
                        "selection_objective_evals": run.selection_objective_evals,
                        "profiling_calls": run.profiling_calls,
                        "selection_wall_s": float(run.selection_wall_s),
                        "local_objective_evals": int(sum(max(0, r.n_objective_evals) for r in run.results)),
                        "local_gradient_evals": int(sum(max(0, r.n_gradient_evals) for r in run.results)),
                        "ipopt_iterations": int(sum(max(0, r.n_iter) for r in run.results)),
                        "local_solver_runtime_s": float(sum(r.runtime_s for r in run.results)),
                        "converged_solves": int(sum(r.converged for r in run.results)),
                        "success_best_known": bool(
                            winner is not None and winner.objective <= reference.objective + tol
                        ),
                        "winner_objective": winner_obj,
                        "best_known_objective": float(reference.objective),
                        "objective_tolerance": float(tol),
                        "objective_regret": regret,
                        "position_error_m": (
                            float(np.linalg.norm(winner.position - case.target))
                            if winner is not None else None
                        ),
                        "winner_x_m": float(winner.position[0]) if winner is not None else None,
                        "winner_y_m": float(winner.position[1]) if winner is not None else None,
                        "reduction_radius_m": (
                            float(run.reduction.radius_m) if run.reduction is not None else None
                        ),
                        "sample_local_minima": (
                            int(run.reduction.n_sample_local_minima) if run.reduction is not None else None
                        ),
                        "kmeans_silhouette": run.silhouette,
                        "kmeans_cluster_sizes": list(run.cluster_sizes) if run.cluster_sizes else None,
                        "reference_distinct_optima": n_distinct,
                        "observed_basin_regime": ("multi" if n_distinct > 1 else "single"),
                    })

    summaries = _summarize(records, config)
    paired = _paired_vs_random(records, config)
    dataset_diagnostics = _dataset_diagnostics(datasets)
    return {
        "meta": {
            "schema_version": 2,
            "design": "random-geometry, fresh-candidate, equal-local-solve-budget RSSI start study",
            **asdict(config),
            "modes": [1, 2],
            "strategies": list(STRATEGIES),
            "planned_local_solves": (
                config.n_geometries
                * config.n_trials
                * 2
                * (config.reference_solve_budget + len(STRATEGIES) * config.strategy_budget)
            ),
            "measurement": {
                "p0_dbm": meas.rssi.p0_dbm,
                "beta": meas.rssi.beta,
                "sigma_db": meas.rssi.sigma_db,
                "d0_m": meas.rssi.d0_m,
            },
            "important_notes": [
                "candidate clouds are regenerated for every geometry/trial dataset",
                "mode-2 starts use profiled nuisance initialization for every strategy",
                "best-known reference is high-budget and independent, not a proof of globality",
                "random3 has zero screening-objective cost by design; selection cost is reported explicitly",
                "geometry-level bootstrap preserves within-geometry trial dependence",
            ],
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                **_git_metadata(),
            },
            "elapsed_seconds": time.perf_counter() - started,
        },
        "geometries": [
            {
                "geometry": c.geometry,
                "stratum": c.stratum,
                "target_m": c.target.tolist(),
                "anchors_m": c.anchors.tolist(),
                "metrics": asdict(c.metrics),
            }
            for c in cases
        ],
        "summaries": summaries,
        "paired_vs_random": paired,
        "dataset_diagnostics": dataset_diagnostics,
        "datasets": datasets,
        "records": records,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            flat = {
                key: json.dumps(value) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            }
            writer.writerow(flat)


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _markdown_report(result: dict) -> str:
    meta = result["meta"]
    lines = [
        "# Global-start study V2 results",
        "",
        "This report is generated from `experiments/global_start_study_v2.py`.",
        "The primary endpoint is objective regret to a **best-known** solution; the",
        "reference is intentionally not called a proven global optimum.",
        "",
        "## Design",
        "",
        f"- geometries: {meta['n_geometries']} (stratified easy / medium / hard)",
        f"- noise realizations per geometry: {meta['n_trials']}",
        f"- candidate cloud: {meta['candidate_count']} fresh LHS points per dataset",
        f"- prescreen survivors: {meta['survivor_count']}",
        f"- local-solve budget per strategy: {meta['strategy_budget']}",
        f"- independent reference pool: {meta['reference_candidate_count']} candidates, "
        f"{meta['reference_solve_budget']} local solves",
        "- modes: 1 (fixed P0,beta) and 2 (joint P0,beta)",
        "",
        "## Overall summary",
        "",
        "| Mode | Strategy | Success | Median regret | P90 regret | Median error (m) | Local evals |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["summaries"]:
        if row["stratum"] != "all":
            continue
        lines.append(
            f"| {row['mode']} | {row['strategy']} | "
            f"{100*row['best_known_success_rate']:.1f}% | "
            f"{_fmt(row['median_objective_regret'])} | "
            f"{_fmt(row['p90_objective_regret'])} | "
            f"{_fmt(row['median_position_error_m'])} | "
            f"{_fmt(row['mean_local_objective_evals'])} |"
        )

    lines += [
        "",
        "## Observed multimodality diagnostic",
        "",
        "The high-budget reference probe is descriptive: multiple observed optima indicate",
        "datasets where initialization can genuinely matter.",
        "",
        "| Mode | Subset | Multi-optima datasets | Mean observed optima | Max |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in result["dataset_diagnostics"]:
        lines.append(
            f"| {row['mode']} | {row['stratum']} | "
            f"{100*row['multi_observed_optima_rate']:.1f}% | "
            f"{row['mean_observed_optima']:.2f} | {row['max_observed_optima']} |"
        )

    lines += [
        "",
        "## Paired comparison with random3",
        "",
        "Negative regret difference is better than random.",
        "",
        "| Mode | Strategy | Win | Tie | Loss | Mean regret diff | 95% CI |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in result["paired_vs_random"]:
        ci = row["mean_regret_difference_geometry_bootstrap_95_ci"]
        lines.append(
            f"| {row['mode']} | {row['strategy']} | "
            f"{100*row['objective_win_rate_vs_random']:.1f}% | "
            f"{100*row['objective_tie_rate_vs_random']:.1f}% | "
            f"{100*row['objective_loss_rate_vs_random']:.1f}% | "
            f"{_fmt(row['mean_regret_difference_vs_random'])} | "
            f"[{_fmt(ci[0])}, {_fmt(ci[1])}] |"
        )

    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- A strategy is useful only if it improves objective discovery relative to random starts",
        "  on geometries where the high-budget probe actually observes multiple optima.",
        "- Similar localization error with lower objective is not contradictory: noisy RSS data can",
        "  make the likelihood optimum differ from the ground-truth position.",
        "- If every strategy ties on easy geometries, that is expected and should not be framed as a",
        "  failure of the experiment. The hard stratum is where start selection has room to matter.",
        "- Mode 2 remains an identifiability problem; profiled nuisance starts control initialization",
        "  but do not create information that the RSS snapshot does not contain.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(result: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    stem = output.with_suffix("")
    _write_csv(stem.with_name(stem.name + "_records.csv"), result["records"])
    _write_csv(stem.with_name(stem.name + "_summary.csv"), result["summaries"])
    _write_csv(stem.with_name(stem.name + "_paired_vs_random.csv"), result["paired_vs_random"])
    _write_csv(stem.with_name(stem.name + "_dataset_diagnostics.csv"), result["dataset_diagnostics"])
    stem.with_name(stem.name + "_report.md").write_text(
        _markdown_report(result), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small smoke-study design")
    parser.add_argument("--n-geometries", type=int)
    parser.add_argument("--n-trials", type=int)
    parser.add_argument("--seed", type=int, default=84_000)
    parser.add_argument("--bootstrap-reps", type=int)
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--survivor-count", type=int)
    parser.add_argument("--reference-candidate-count", type=int)
    parser.add_argument("--reference-solve-budget", type=int)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "experiments" / "global_start_v2_results.json",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.quick:
        defaults = dict(
            n_geometries=6,
            n_trials=3,
            reference_candidate_count=80,
            reference_survivor_count=40,
            reference_solve_budget=12,
            bootstrap_reps=200,
        )
    else:
        defaults = dict(
            n_geometries=18,
            n_trials=20,
            reference_candidate_count=200,
            reference_survivor_count=80,
            reference_solve_budget=30,
            bootstrap_reps=1000,
        )
    if args.n_geometries is not None:
        defaults["n_geometries"] = args.n_geometries
    if args.n_trials is not None:
        defaults["n_trials"] = args.n_trials
    if args.bootstrap_reps is not None:
        defaults["bootstrap_reps"] = args.bootstrap_reps
    if args.candidate_count is not None:
        defaults["candidate_count"] = args.candidate_count
    if args.survivor_count is not None:
        defaults["survivor_count"] = args.survivor_count
    if args.reference_candidate_count is not None:
        defaults["reference_candidate_count"] = args.reference_candidate_count
        defaults["reference_survivor_count"] = min(
            defaults["reference_survivor_count"], args.reference_candidate_count
        )
    if args.reference_solve_budget is not None:
        defaults["reference_solve_budget"] = args.reference_solve_budget

    config = StudyConfig(seed=args.seed, **defaults)
    result = run_study(config, progress=not args.quiet)
    write_outputs(result, args.output)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + '_summary.csv')}")
    print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + '_paired_vs_random.csv')}")
    print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + '_dataset_diagnostics.csv')}")
    print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + '_report.md')}")
    for row in result["summaries"]:
        if row["stratum"] == "all":
            print(
                f"mode={row['mode']} {row['strategy']:<27} "
                f"success={row['best_known_success_rate']:.1%} "
                f"median_regret={_fmt(row['median_objective_regret'])}"
            )


if __name__ == "__main__":
    main()
