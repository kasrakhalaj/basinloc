"""Global-start study V3: budget, basin and cost-aware RSSI initialization study.

V3 is a follow-up to ``global_start_study_v2.py``.  The V2 quick run exposed the
important distinction between *information difficulty* and *optimization difficulty*:
three random starts often reached the best-known objective even when the independent
reference probe observed multiple optima.  V3 therefore asks a sharper question:

    Under genuinely limited local-solve budgets (1, 2, 3), and especially on datasets
    where the best basin is not dominant, does structured start selection improve the
    probability of discovering the best-known objective at a justified computational
    cost?

Main changes from V2
--------------------
* Budgets 1/2/3 are evaluated as nested prefixes of the same three selected starts.
  This makes budget curves paired and guarantees that adding a start cannot worsen the
  best objective found by a strategy.
* ``easy/medium/hard`` geometry labels are explicitly renamed *information strata*.
  They describe FIM/CRLB/hull quality, not optimizer basin difficulty.
* An independent high-budget probe yields descriptive optimization diagnostics:
  observed optimum count, best-objective hit fraction, second-optimum gap, and a basin
  regime (single / multi-best-common / multi-best-rare).
* Results are reported overall, by information stratum, and by basin regime.  The
  multi-optimum subsets are the scientifically relevant place to judge initialization.
* Screening work is no longer hidden.  Selection objective evaluations, conditional
  nuisance-profile calls, selection wall time, local objective evaluations, IPOPT
  iterations and local-solver wall time are all recorded separately and together.
* K-means centroid remains a historical baseline.  The primary clustering variant is
  the objective-aware best sampled member from each cluster.
* An optional full hyperparameter grid varies candidate count, survivor fraction and K
  for the best-member K-means policy, at a fixed three-local-solve budget.
* A leakage-conscious pre-solver feature table is exported for a possible later ML
  policy selector.  V3 intentionally does not train ML/DL before a useful signal is
  demonstrated.

The core localization objective, derivatives and IPOPT solver are unchanged.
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

# Reuse the V2 low-level, already-audited experiment helpers rather than duplicate
# solver-facing code.  V3 changes experimental design and reporting, not the solver.
from experiments import global_start_study_v2 as v2
from src.candidates import CandidateSet, prescreen
from src.clustering import cluster_candidates, select_best_cluster_members
from src.geometry import DEFAULT_GEO
from src.propagation import MeasurementConfig, RssiParams, simulate_rssi_measurements
from src.solver import SolveResult, SolverConfig


FAMILY_BY_V2_NAME = {
    "random3": "random",
    "top3_profiled_cost": "top_profiled_cost",
    "kmeans_centroid3": "kmeans_centroid",
    "kmeans_best_member3": "kmeans_best_member",
    "reduction3": "reduction",
    "hu_plus_top2": "hu_plus_top",
    "differential_evolution3": "differential_evolution",
}
STRATEGY_FAMILIES = tuple(FAMILY_BY_V2_NAME.values())
SCREENED_FAMILIES = frozenset({
    "top_profiled_cost",
    "kmeans_centroid",
    "kmeans_best_member",
    "reduction",
    "hu_plus_top",
})
PRIMARY_CLUSTERING_FAMILY = "kmeans_best_member"
PAIR_SUBSETS = (
    "all",
    "basin_multi",
    "basin_multi_best_rare",
    "info_hard_basin_multi",
)
SUMMARY_SUBSETS = (
    "all",
    "info_easy",
    "info_medium",
    "info_hard",
    "basin_single",
    "basin_multi",
    "basin_multi_best_common",
    "basin_multi_best_rare",
    "info_hard_basin_multi",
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
    budgets: tuple[int, ...] = (1, 2, 3)
    reference_candidate_count: int = 200
    reference_survivor_count: int = 80
    reference_solve_budget: int = 30
    bootstrap_reps: int = 1000
    seed: int = 84_000
    hyper_sweep: bool = False
    hyper_candidate_counts: tuple[int, ...] = (30, 50, 80)
    hyper_survivor_fractions: tuple[float, ...] = (0.4, 0.6, 0.8)
    hyper_k_values: tuple[int, ...] = (3, 4, 5)
    hyper_budget: int = 3

    def __post_init__(self) -> None:
        if self.n_geometries < 3 or self.n_geometries % 3:
            raise ValueError("n_geometries must be a multiple of 3 and at least 3")
        if self.n_trials <= 0 or self.n_anchors < 4:
            raise ValueError("n_trials must be positive and n_anchors must be >= 4")
        if self.anchor_min_separation_m < 0:
            raise ValueError("anchor_min_separation_m must be non-negative")
        if self.candidate_count < 10:
            raise ValueError("candidate_count must be at least 10")
        if not 1 <= self.survivor_count <= self.candidate_count:
            raise ValueError("survivor_count must be in [1, candidate_count]")
        budgets = tuple(sorted(set(int(b) for b in self.budgets)))
        if budgets != self.budgets or not budgets or budgets[0] < 1:
            raise ValueError("budgets must be a nonempty increasing tuple of positive ints")
        if budgets[-1] != 3:
            raise ValueError("V3 currently uses the audited V2 three-start selector; max budget must be 3")
        if self.cluster_k != 3:
            raise ValueError("main V3 budget sweep currently fixes cluster_k=3")
        if self.reference_survivor_count > self.reference_candidate_count:
            raise ValueError("reference_survivor_count cannot exceed reference_candidate_count")
        if self.reference_solve_budget < budgets[-1]:
            raise ValueError("reference_solve_budget must be >= max budget")
        if self.reference_solve_budget > self.reference_survivor_count:
            raise ValueError("reference_solve_budget cannot exceed reference_survivor_count")
        if self.bootstrap_reps <= 0:
            raise ValueError("bootstrap_reps must be positive")
        if self.hyper_budget != 3:
            raise ValueError("hyper_budget is fixed at 3 in V3")
        if any(n < 10 for n in self.hyper_candidate_counts):
            raise ValueError("all hyper candidate counts must be >= 10")
        if any(not 0 < f <= 1 for f in self.hyper_survivor_fractions):
            raise ValueError("hyper survivor fractions must be in (0, 1]")
        if any(k < self.hyper_budget for k in self.hyper_k_values):
            raise ValueError("hyper K values must be >= hyper_budget")


@dataclass(frozen=True)
class ReferenceDiagnostics:
    distinct_optima: int
    best_objective_hit_rate: float
    second_optimum_gap: float | None
    position_spread_m: float
    optimization_regime: str


def _git_metadata() -> dict[str, object]:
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


def _best(results: Iterable[SolveResult]) -> SolveResult | None:
    return v2._best(results)


def _objective_tolerance(objective: float) -> float:
    return 1e-6 * (1.0 + abs(float(objective)))


def _pairwise_spread(points: np.ndarray) -> float:
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    if len(pts) <= 1:
        return 0.0
    return float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))


def _start_spread(results: list[SolveResult]) -> float:
    if not results:
        return 0.0
    return _pairwise_spread(np.asarray([r.x0[:2] for r in results], dtype=float))


def _distinct_optimum_reps(results: list[SolveResult], tol_m: float = 1.0) -> list[SolveResult]:
    reps: list[SolveResult] = []
    for result in sorted(
        (r for r in results if r.converged and np.isfinite(r.objective)),
        key=lambda r: r.objective,
    ):
        same = False
        for rep in reps:
            obj_tol = _objective_tolerance(rep.objective)
            if (
                np.linalg.norm(result.position - rep.position) <= tol_m
                and abs(result.objective - rep.objective) <= obj_tol
            ):
                same = True
                break
        if not same:
            reps.append(result)
    return reps


def _reference_diagnostics(results: list[SolveResult]) -> ReferenceDiagnostics | None:
    best = _best(results)
    if best is None:
        return None
    converged = [r for r in results if r.converged and np.isfinite(r.objective)]
    reps = _distinct_optimum_reps(results)
    tol = _objective_tolerance(best.objective)
    best_hits = sum(r.objective <= best.objective + tol for r in converged)
    hit_rate = float(best_hits / len(converged)) if converged else 0.0
    second_gap = None
    if len(reps) > 1:
        second_gap = float(reps[1].objective - reps[0].objective)
    spread = _pairwise_spread(np.asarray([r.position for r in converged], dtype=float))
    if len(reps) <= 1:
        regime = "single_observed"
    elif hit_rate < 0.5:
        regime = "multi_best_rare"
    else:
        regime = "multi_best_common"
    return ReferenceDiagnostics(
        distinct_optima=len(reps),
        best_objective_hit_rate=hit_rate,
        second_optimum_gap=second_gap,
        position_spread_m=spread,
        optimization_regime=regime,
    )


def _subset_match(row: dict, subset: str) -> bool:
    if subset == "all":
        return True
    if subset.startswith("info_") and subset != "info_hard_basin_multi":
        return row["information_stratum"] == subset.removeprefix("info_")
    if subset == "basin_single":
        return row["optimization_regime"] == "single_observed"
    if subset == "basin_multi":
        return row["optimization_regime"].startswith("multi_")
    if subset == "basin_multi_best_common":
        return row["optimization_regime"] == "multi_best_common"
    if subset == "basin_multi_best_rare":
        return row["optimization_regime"] == "multi_best_rare"
    if subset == "info_hard_basin_multi":
        return (
            row["information_stratum"] == "hard"
            and row["optimization_regime"].startswith("multi_")
        )
    raise ValueError(f"unknown subset {subset!r}")


def _bootstrap_ci_by_geometry(
    rows: list[dict],
    value: Callable[[dict], float | None],
    statistic: Callable[[np.ndarray], float],
    reps: int,
    seed: int,
) -> list[float | None]:
    return v2._bootstrap_ci_by_geometry(rows, value, statistic, reps, seed)


def _anchor_only_features(anchors: np.ndarray) -> dict[str, float]:
    a = np.atleast_2d(np.asarray(anchors, dtype=float))
    diffs = a[:, None, :] - a[None, :, :]
    d = np.linalg.norm(diffs, axis=2)
    tri = d[np.triu_indices(len(a), k=1)]
    center = np.mean(a, axis=0)
    radial = np.linalg.norm(a - center, axis=1)
    cov = np.cov(a.T) if len(a) > 1 else np.zeros((2, 2))
    eig = np.linalg.eigvalsh(cov)
    anisotropy = float(eig[-1] / max(eig[0], 1e-12))
    return {
        "anchor_pair_min_m": float(np.min(tri)) if len(tri) else 0.0,
        "anchor_pair_mean_m": float(np.mean(tri)) if len(tri) else 0.0,
        "anchor_pair_max_m": float(np.max(tri)) if len(tri) else 0.0,
        "anchor_radial_mean_m": float(np.mean(radial)),
        "anchor_radial_std_m": float(np.std(radial)),
        "anchor_cov_anisotropy": anisotropy,
    }


def _candidate_features(cand: CandidateSet, kmeans_run: v2.StrategyRun | None) -> dict[str, object]:
    costs = np.asarray(cand.costs, dtype=float)
    finite = costs[np.isfinite(costs)]
    if len(finite):
        q10, q25, q50, q75, q90 = np.percentile(finite, [10, 25, 50, 75, 90])
        best = float(np.min(finite))
    else:
        q10 = q25 = q50 = q75 = q90 = best = float("nan")
    top = np.sort(finite)[: min(5, len(finite))]
    top_gap = float(top[1] - top[0]) if len(top) > 1 else 0.0
    sizes = list(kmeans_run.cluster_sizes) if kmeans_run and kmeans_run.cluster_sizes else []
    return {
        "candidate_cost_best": best,
        "candidate_cost_q10": float(q10),
        "candidate_cost_q25": float(q25),
        "candidate_cost_q50": float(q50),
        "candidate_cost_q75": float(q75),
        "candidate_cost_q90": float(q90),
        "candidate_top2_gap": top_gap,
        "candidate_cost_iqr": float(q75 - q25),
        "kmeans_silhouette": kmeans_run.silhouette if kmeans_run else None,
        "kmeans_cluster_min_size": min(sizes) if sizes else None,
        "kmeans_cluster_max_size": max(sizes) if sizes else None,
        "kmeans_cluster_sizes": sizes or None,
    }


def _measurement_features(z: np.ndarray) -> dict[str, float]:
    z = np.asarray(z, dtype=float)
    return {
        "rss_mean_dbm": float(np.mean(z)),
        "rss_std_db": float(np.std(z)),
        "rss_min_dbm": float(np.min(z)),
        "rss_max_dbm": float(np.max(z)),
        "rss_range_db": float(np.ptp(z)),
    }



def _quality_order_kmeans_runs(
    cand: CandidateSet,
    centroid_run: v2.StrategyRun,
    member_run: v2.StrategyRun,
    cluster_seed: int,
) -> tuple[v2.StrategyRun, v2.StrategyRun]:
    """Order K-means starts by the best sampled cost represented by each cluster.

    V2 solved clusters in implementation cluster-id order.  That is harmless when the
    budget is exactly K, but arbitrary for V3 prefix budgets 1 and 2.  V3 therefore
    ranks clusters by their lowest screening cost and applies the same order to both
    the centroid baseline and the best-member policy.
    """
    clusters = cluster_candidates(cand.survivors, k=3, seed=cluster_seed)
    best_cost_by_cluster = []
    for cid in range(clusters.k):
        members = np.flatnonzero(clusters.labels == cid)
        best_cost_by_cluster.append(float(np.min(cand.survivor_costs[members])))
    order = np.argsort(np.asarray(best_cost_by_cluster), kind="stable")

    def reordered(run: v2.StrategyRun) -> v2.StrategyRun:
        return v2.StrategyRun(
            results=[run.results[int(i)] for i in order],
            selection_objective_evals=run.selection_objective_evals,
            profiling_calls=run.profiling_calls,
            selection_wall_s=run.selection_wall_s,
            reduction=run.reduction,
            silhouette=run.silhouette,
            cluster_sizes=run.cluster_sizes,
        )

    return reordered(centroid_run), reordered(member_run)

def _record_prefix(
    *,
    case,
    trial: int,
    mode: int,
    dataset_seed: int,
    family: str,
    budget: int,
    run: v2.StrategyRun,
    reference: SolveResult,
    ref_diag: ReferenceDiagnostics,
    prescreen_wall_s: float,
    target: np.ndarray,
) -> dict:
    prefix = run.results[:budget]
    winner = _best(prefix)
    winner_obj = float(winner.objective) if winner is not None else None
    regret = max(0.0, winner_obj - reference.objective) if winner_obj is not None else None
    tol = _objective_tolerance(reference.objective)

    screening_wall = float(run.selection_wall_s)
    if family in SCREENED_FAMILIES:
        screening_wall += float(prescreen_wall_s)

    selection_evals = int(run.selection_objective_evals)
    # In mode 2, every profiled screening/DE objective evaluation solves the small
    # conditional (P0,beta) subproblem.  Keep this separate from raw objective counts.
    selection_profile_calls = selection_evals if mode == 2 else 0
    local_profile_calls = budget if mode == 2 else 0
    local_obj = int(sum(max(0, r.n_objective_evals) for r in prefix))
    local_grad = int(sum(max(0, r.n_gradient_evals) for r in prefix))
    iterations = int(sum(max(0, r.n_iter) for r in prefix))
    local_wall = float(sum(r.runtime_s for r in prefix))

    return {
        "geometry": case.geometry,
        "information_stratum": case.stratum,
        "trial": trial,
        "mode": mode,
        "dataset_seed": dataset_seed,
        "strategy_family": family,
        "budget": budget,
        "solve_budget_used": len(prefix),
        "selection_objective_evals": selection_evals,
        "selection_profiling_calls": selection_profile_calls,
        "local_start_profiling_calls": local_profile_calls,
        "total_profiling_calls": selection_profile_calls + local_profile_calls,
        "selection_wall_s": screening_wall,
        "local_objective_evals": local_obj,
        "local_gradient_evals": local_grad,
        "total_counted_objective_evals": selection_evals + local_obj,
        "ipopt_iterations": iterations,
        "local_solver_runtime_s": local_wall,
        "total_strategy_wall_s": screening_wall + local_wall,
        "converged_solves": int(sum(r.converged for r in prefix)),
        "success_best_known": bool(winner is not None and winner.objective <= reference.objective + tol),
        "winner_objective": winner_obj,
        "best_known_objective": float(reference.objective),
        "objective_tolerance": float(tol),
        "objective_regret": regret,
        "position_error_m": (
            float(np.linalg.norm(winner.position - target)) if winner is not None else None
        ),
        "winner_x_m": float(winner.position[0]) if winner is not None else None,
        "winner_y_m": float(winner.position[1]) if winner is not None else None,
        "start_spread_m": _start_spread(prefix),
        "reduction_radius_m": float(run.reduction.radius_m) if run.reduction else None,
        "sample_local_minima": int(run.reduction.n_sample_local_minima) if run.reduction else None,
        "kmeans_silhouette": run.silhouette,
        "kmeans_cluster_sizes": list(run.cluster_sizes) if run.cluster_sizes else None,
        "reference_distinct_optima": ref_diag.distinct_optima,
        "reference_best_objective_hit_rate": ref_diag.best_objective_hit_rate,
        "reference_second_optimum_gap": ref_diag.second_optimum_gap,
        "reference_position_spread_m": ref_diag.position_spread_m,
        "optimization_regime": ref_diag.optimization_regime,
    }


def _summaries(records: list[dict], config: StudyConfig) -> list[dict]:
    out: list[dict] = []
    for mode in (1, 2):
        for family in STRATEGY_FAMILIES:
            for budget in config.budgets:
                base = [
                    r for r in records
                    if r["mode"] == mode
                    and r["strategy_family"] == family
                    and r["budget"] == budget
                ]
                for subset in SUMMARY_SUBSETS:
                    rows = [r for r in base if _subset_match(r, subset)]
                    if not rows:
                        continue
                    regrets = np.asarray([
                        r["objective_regret"] for r in rows if r["objective_regret"] is not None
                    ], dtype=float)
                    errors = np.asarray([
                        r["position_error_m"] for r in rows if r["position_error_m"] is not None
                    ], dtype=float)
                    success = np.asarray([float(r["success_best_known"]) for r in rows])
                    out.append({
                        "mode": mode,
                        "strategy_family": family,
                        "budget": budget,
                        "subset": subset,
                        "n_datasets": len(rows),
                        "n_geometries": len({r["geometry"] for r in rows}),
                        "best_known_success_rate": float(np.mean(success)),
                        "success_rate_geometry_bootstrap_95_ci": _bootstrap_ci_by_geometry(
                            rows,
                            lambda r: float(r["success_best_known"]),
                            np.mean,
                            config.bootstrap_reps,
                            v2._derived_seed(
                                config.seed, 500, mode, STRATEGY_FAMILIES.index(family), budget,
                                SUMMARY_SUBSETS.index(subset),
                            ),
                        ),
                        "median_objective_regret": float(np.median(regrets)) if len(regrets) else None,
                        "p90_objective_regret": float(np.percentile(regrets, 90)) if len(regrets) else None,
                        "median_position_error_m": float(np.median(errors)) if len(errors) else None,
                        "p90_position_error_m": float(np.percentile(errors, 90)) if len(errors) else None,
                        "mean_total_counted_objective_evals": float(np.mean([
                            r["total_counted_objective_evals"] for r in rows
                        ])),
                        "mean_total_profiling_calls": float(np.mean([
                            r["total_profiling_calls"] for r in rows
                        ])),
                        "mean_ipopt_iterations": float(np.mean([r["ipopt_iterations"] for r in rows])),
                        "mean_total_strategy_wall_s": float(np.mean([
                            r["total_strategy_wall_s"] for r in rows
                        ])),
                        "median_start_spread_m": float(np.median([
                            r["start_spread_m"] for r in rows
                        ])),
                    })
    return out


def _paired_vs_random(records: list[dict], config: StudyConfig) -> list[dict]:
    out: list[dict] = []
    for mode in (1, 2):
        for budget in config.budgets:
            random_rows = {
                (r["geometry"], r["trial"]): r
                for r in records
                if r["mode"] == mode
                and r["budget"] == budget
                and r["strategy_family"] == "random"
            }
            for family in STRATEGY_FAMILIES:
                if family == "random":
                    continue
                family_rows = [
                    r for r in records
                    if r["mode"] == mode
                    and r["budget"] == budget
                    and r["strategy_family"] == family
                ]
                for subset in PAIR_SUBSETS:
                    rows = [r for r in family_rows if _subset_match(r, subset)]
                    paired: list[dict] = []
                    wins = ties = losses = 0
                    for row in rows:
                        rnd = random_rows.get((row["geometry"], row["trial"]))
                        if rnd is None or not _subset_match(rnd, subset):
                            continue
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
                        paired.append({
                            "geometry": row["geometry"],
                            "regret_diff": diff,
                            "success_diff": float(row["success_best_known"]) - float(rnd["success_best_known"]),
                            "eval_diff": float(row["total_counted_objective_evals"] - rnd["total_counted_objective_evals"]),
                            "wall_diff": float(row["total_strategy_wall_s"] - rnd["total_strategy_wall_s"]),
                        })
                    if not paired:
                        continue
                    diffs = np.asarray([p["regret_diff"] for p in paired], dtype=float)
                    out.append({
                        "mode": mode,
                        "budget": budget,
                        "strategy_family": family,
                        "subset": subset,
                        "n_pairs": len(paired),
                        "objective_win_rate_vs_random": wins / len(paired),
                        "objective_tie_rate_vs_random": ties / len(paired),
                        "objective_loss_rate_vs_random": losses / len(paired),
                        "mean_regret_difference_vs_random": float(np.mean(diffs)),
                        "median_regret_difference_vs_random": float(np.median(diffs)),
                        "mean_regret_difference_geometry_bootstrap_95_ci": _bootstrap_ci_by_geometry(
                            paired,
                            lambda r: r["regret_diff"],
                            np.mean,
                            config.bootstrap_reps,
                            v2._derived_seed(
                                config.seed, 600, mode, budget,
                                STRATEGY_FAMILIES.index(family), PAIR_SUBSETS.index(subset),
                            ),
                        ),
                        "mean_success_rate_delta_vs_random": float(np.mean([
                            p["success_diff"] for p in paired
                        ])),
                        "mean_counted_objective_eval_delta_vs_random": float(np.mean([
                            p["eval_diff"] for p in paired
                        ])),
                        "mean_wall_s_delta_vs_random": float(np.mean([
                            p["wall_diff"] for p in paired
                        ])),
                    })
    return out


def _dataset_diagnostics(datasets: list[dict]) -> list[dict]:
    out: list[dict] = []
    for mode in (1, 2):
        mode_rows = [d for d in datasets if d.get("mode") == mode and not d.get("reference_failed")]
        for subset in (
            "all", "info_easy", "info_medium", "info_hard",
            "basin_single", "basin_multi", "basin_multi_best_common", "basin_multi_best_rare",
        ):
            rows = [d for d in mode_rows if _subset_match(d, subset)]
            if not rows:
                continue
            distinct = np.asarray([d["reference_distinct_optima"] for d in rows], dtype=float)
            hits = np.asarray([d["reference_best_objective_hit_rate"] for d in rows], dtype=float)
            out.append({
                "mode": mode,
                "subset": subset,
                "n_datasets": len(rows),
                "n_geometries": len({d["geometry"] for d in rows}),
                "multi_observed_optima_rate": float(np.mean(distinct > 1)),
                "mean_observed_optima": float(np.mean(distinct)),
                "max_observed_optima": int(np.max(distinct)),
                "median_best_objective_hit_rate": float(np.median(hits)),
                "median_reference_position_spread_m": float(np.median([
                    d["reference_position_spread_m"] for d in rows
                ])),
            })
    return out


def _budget_monotonicity_audit(records: list[dict], config: StudyConfig) -> list[dict]:
    """Every family uses nested start prefixes, so regret must be non-increasing."""
    out: list[dict] = []
    for mode in (1, 2):
        for family in STRATEGY_FAMILIES:
            groups: dict[tuple[int, int], list[dict]] = {}
            for row in records:
                if row["mode"] == mode and row["strategy_family"] == family:
                    groups.setdefault((row["geometry"], row["trial"]), []).append(row)
            violations = 0
            checked = 0
            for rows in groups.values():
                ordered = sorted(rows, key=lambda r: r["budget"])
                regrets = [r["objective_regret"] for r in ordered]
                if any(v is None for v in regrets):
                    continue
                checked += 1
                for a, b in zip(regrets, regrets[1:]):
                    if float(b) > float(a) + max(r["objective_tolerance"] for r in ordered):
                        violations += 1
                        break
            out.append({
                "mode": mode,
                "strategy_family": family,
                "datasets_checked": checked,
                "monotonicity_violations": violations,
            })
    return out


def _rank_cluster_representatives(
    cand: CandidateSet,
    k: int,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, object]:
    clusters = cluster_candidates(cand.survivors, k=k, seed=seed)
    member_idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)
    representative_costs = cand.survivor_costs[member_idx]
    order = np.argsort(representative_costs, kind="stable")
    preferred = cand.survivors[member_idx[order]]
    fallback = cand.survivors
    positions = v2._unique_positions(preferred, fallback, budget, geo=DEFAULT_GEO)
    return positions, clusters


def _hyper_grid_records(
    *,
    config: StudyConfig,
    case,
    trial: int,
    mode: int,
    dataset_seed: int,
    z: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
    main_best_known: SolveResult,
) -> list[dict]:
    if not config.hyper_sweep:
        return []
    out: list[dict] = []
    for n_candidates in config.hyper_candidate_counts:
        points = v2.generate_candidates(
            n_candidates,
            DEFAULT_GEO,
            seed=v2._derived_seed(dataset_seed, 700, mode, n_candidates),
        )
        started = time.perf_counter()
        full = prescreen(
            z, case.anchors, cfg, meas,
            points=points,
            n_survivors=n_candidates,
        )
        screening_wall = time.perf_counter() - started
        for fraction in config.hyper_survivor_fractions:
            n_survivors = max(
                config.hyper_budget,
                max(config.hyper_k_values),
                int(round(n_candidates * fraction)),
            )
            n_survivors = min(n_candidates, n_survivors)
            cand = CandidateSet(
                points=full.points,
                costs=full.costs,
                survivor_idx=full.survivor_idx[:n_survivors],
            )
            for k in config.hyper_k_values:
                if k > n_survivors:
                    continue
                started = time.perf_counter()
                positions, clusters = _rank_cluster_representatives(
                    cand,
                    k=k,
                    budget=config.hyper_budget,
                    seed=v2._derived_seed(dataset_seed, 701, mode, n_candidates, n_survivors, k),
                )
                cluster_wall = time.perf_counter() - started
                results, local_profile = v2._solve_positions(
                    positions, z, case.anchors, cfg, meas
                )
                winner = _best(results)
                gap = (
                    float(winner.objective - main_best_known.objective)
                    if winner is not None else None
                )
                out.append({
                    "geometry": case.geometry,
                    "information_stratum": case.stratum,
                    "trial": trial,
                    "mode": mode,
                    "dataset_seed": dataset_seed,
                    "candidate_count": n_candidates,
                    "survivor_fraction": float(fraction),
                    "survivor_count": n_survivors,
                    "cluster_k": k,
                    "budget": config.hyper_budget,
                    "winner_objective": float(winner.objective) if winner else None,
                    "main_best_known_objective": float(main_best_known.objective),
                    "objective_gap_to_main_best_known": gap,
                    "beats_main_best_known": bool(
                        winner is not None
                        and winner.objective < main_best_known.objective - _objective_tolerance(main_best_known.objective)
                    ),
                    "position_error_m": (
                        float(np.linalg.norm(winner.position - case.target)) if winner else None
                    ),
                    "selection_objective_evals": n_candidates,
                    "selection_profiling_calls": n_candidates if mode == 2 else 0,
                    "local_start_profiling_calls": local_profile,
                    "local_objective_evals": int(sum(max(0, r.n_objective_evals) for r in results)),
                    "ipopt_iterations": int(sum(max(0, r.n_iter) for r in results)),
                    "selection_wall_s": float(screening_wall + cluster_wall),
                    "local_solver_runtime_s": float(sum(r.runtime_s for r in results)),
                    "kmeans_silhouette": clusters.silhouette,
                    "kmeans_cluster_sizes": [int(x) for x in clusters.sizes()],
                })
    return out


def _hyper_summaries(records: list[dict], config: StudyConfig) -> list[dict]:
    if not records:
        return []
    baseline_key = (50, 0.6, 3)
    by_dataset_baseline = {
        (r["geometry"], r["trial"], r["mode"]): r
        for r in records
        if (
            r["candidate_count"], round(float(r["survivor_fraction"]), 6), r["cluster_k"]
        ) == baseline_key
    }
    grouped: dict[tuple[int, int, float, int], list[dict]] = {}
    for row in records:
        key = (
            row["mode"], row["candidate_count"],
            round(float(row["survivor_fraction"]), 6), row["cluster_k"],
        )
        grouped.setdefault(key, []).append(row)

    out: list[dict] = []
    for (mode, n_candidates, fraction, k), rows in sorted(grouped.items()):
        diffs: list[float] = []
        wins = ties = losses = 0
        for row in rows:
            base = by_dataset_baseline.get((row["geometry"], row["trial"], row["mode"]))
            if base is None or row["winner_objective"] is None or base["winner_objective"] is None:
                continue
            diff = float(row["winner_objective"] - base["winner_objective"])
            tol = _objective_tolerance(base["winner_objective"])
            diffs.append(diff)
            if diff < -tol:
                wins += 1
            elif diff > tol:
                losses += 1
            else:
                ties += 1
        gaps = np.asarray([
            r["objective_gap_to_main_best_known"]
            for r in rows if r["objective_gap_to_main_best_known"] is not None
        ], dtype=float)
        out.append({
            "mode": mode,
            "candidate_count": n_candidates,
            "survivor_fraction": fraction,
            "cluster_k": k,
            "n_datasets": len(rows),
            "success_vs_main_best_known_rate": float(np.mean([
                float(
                    r["objective_gap_to_main_best_known"] is not None
                    and r["objective_gap_to_main_best_known"] <= _objective_tolerance(
                        r["main_best_known_objective"]
                    )
                )
                for r in rows
            ])),
            "beats_main_best_known_rate": float(np.mean([float(r["beats_main_best_known"]) for r in rows])),
            "median_gap_to_main_best_known": float(np.median(gaps)) if len(gaps) else None,
            "paired_win_rate_vs_50_0.6_k3": wins / len(diffs) if diffs else None,
            "paired_tie_rate_vs_50_0.6_k3": ties / len(diffs) if diffs else None,
            "paired_loss_rate_vs_50_0.6_k3": losses / len(diffs) if diffs else None,
            "mean_objective_difference_vs_50_0.6_k3": float(np.mean(diffs)) if diffs else None,
            "mean_selection_objective_evals": float(np.mean([r["selection_objective_evals"] for r in rows])),
            "mean_ipopt_iterations": float(np.mean([r["ipopt_iterations"] for r in rows])),
            "mean_total_wall_s": float(np.mean([
                r["selection_wall_s"] + r["local_solver_runtime_s"] for r in rows
            ])),
        })
    return out


def _ml_feature_rows(datasets: list[dict], records: list[dict]) -> list[dict]:
    """Export pre-solver features plus outcome labels; no target-dependent inputs.

    The information stratum and reference diagnostics are intentionally excluded from
    feature columns because they depend on ground truth or expensive local solves and
    would leak unavailable information into a future policy selector.
    """
    out: list[dict] = []
    dataset_by_key = {
        (d["geometry"], d["trial"], d["mode"]): d
        for d in datasets if not d.get("reference_failed")
    }
    for key, data in dataset_by_key.items():
        rows = [
            r for r in records
            if (r["geometry"], r["trial"], r["mode"]) == key
            and r["budget"] == 1
        ]
        valid = [r for r in rows if r["winner_objective"] is not None]
        if not valid:
            continue
        best_obj = min(r["winner_objective"] for r in valid)
        tol = _objective_tolerance(best_obj)
        tied = sorted(r["strategy_family"] for r in valid if r["winner_objective"] <= best_obj + tol)
        feature_row = {
            "geometry": data["geometry"],
            "trial": data["trial"],
            "mode": data["mode"],
            **data["pre_solver_features"],
            "label_best_budget1_families": tied,
            "label_best_budget1_objective": float(best_obj),
            # Diagnostics below are labels/audit only, not allowed ML inputs.
            "audit_information_stratum": data["information_stratum"],
            "audit_optimization_regime": data["optimization_regime"],
        }
        out.append(feature_row)
    return out


def run_study(config: StudyConfig, progress: bool = True) -> dict:
    started = time.perf_counter()
    meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0))
    # V2 geometry generator/stratifier is reused; its labels are information labels.
    cases = v2._geometry_cases(config, meas)
    records: list[dict] = []
    datasets: list[dict] = []
    hyper_records: list[dict] = []

    max_budget = max(config.budgets)
    for case in cases:
        if progress:
            print(
                f"geometry {case.geometry + 1}/{config.n_geometries} "
                f"[information={case.stratum}] CRLB={case.metrics.crlb_rmse_m:.1f} m"
            )
        anchor_features = _anchor_only_features(case.anchors)
        for trial in range(config.n_trials):
            dataset_seed = v2._derived_seed(config.seed, 20, case.geometry, trial)
            noise_seed = v2._derived_seed(dataset_seed, 1)
            candidate_seed = v2._derived_seed(dataset_seed, 2)
            reference_seed = v2._derived_seed(dataset_seed, 3)
            noise_rng = np.random.default_rng(noise_seed)
            z = simulate_rssi_measurements(case.target, case.anchors, meas.rssi, noise_rng)
            measurement_features = _measurement_features(z)

            candidate_points = v2.generate_candidates(
                config.candidate_count, DEFAULT_GEO, seed=candidate_seed
            )
            reference_points = v2.generate_candidates(
                config.reference_candidate_count, DEFAULT_GEO, seed=reference_seed
            )

            for mode in (1, 2):
                cfg = SolverConfig(mode=mode, geo=DEFAULT_GEO, screening_nuisance="profiled")
                screen_started = time.perf_counter()
                cand = prescreen(
                    z, case.anchors, cfg, meas,
                    points=candidate_points,
                    n_survivors=config.survivor_count,
                )
                prescreen_wall_s = time.perf_counter() - screen_started
                ref_cand = prescreen(
                    z, case.anchors, cfg, meas,
                    points=reference_points,
                    n_survivors=config.reference_survivor_count,
                )
                ref_positions = v2._reference_positions(
                    ref_cand, cfg, config.reference_solve_budget
                )
                ref_results, ref_profile_calls = v2._solve_positions(
                    ref_positions, z, case.anchors, cfg, meas
                )
                ref_diag = _reference_diagnostics(ref_results)

                strategy_trial_seed = v2._derived_seed(dataset_seed, 4, mode)
                strategy_runs = v2._run_strategies(
                    cand, z, case.anchors, cfg, meas,
                    trial_seed=strategy_trial_seed,
                    budget=max_budget,
                )
                # Make K-means prefix budgets meaningful: cluster 1 is the cluster
                # containing the best screened member, not an arbitrary label id.
                km_centroid, km_member = _quality_order_kmeans_runs(
                    cand,
                    strategy_runs["kmeans_centroid3"],
                    strategy_runs["kmeans_best_member3"],
                    cluster_seed=v2._derived_seed(strategy_trial_seed, 101),
                )
                strategy_runs["kmeans_centroid3"] = km_centroid
                strategy_runs["kmeans_best_member3"] = km_member
                all_results = list(ref_results)
                for run in strategy_runs.values():
                    all_results.extend(run.results)
                reference = _best(all_results)
                if reference is None or ref_diag is None:
                    datasets.append({
                        "geometry": case.geometry,
                        "trial": trial,
                        "mode": mode,
                        "information_stratum": case.stratum,
                        "dataset_seed": dataset_seed,
                        "noise_seed": noise_seed,
                        "candidate_seed": candidate_seed,
                        "reference_seed": reference_seed,
                        "reference_failed": True,
                    })
                    continue

                k_run = strategy_runs["kmeans_best_member3"]
                pre_solver_features = {
                    **anchor_features,
                    **measurement_features,
                    **_candidate_features(cand, k_run),
                }
                dataset_row = {
                    "geometry": case.geometry,
                    "trial": trial,
                    "mode": mode,
                    "information_stratum": case.stratum,
                    "dataset_seed": dataset_seed,
                    "noise_seed": noise_seed,
                    "candidate_seed": candidate_seed,
                    "reference_seed": reference_seed,
                    "reference_failed": False,
                    "best_known_objective": float(reference.objective),
                    "reference_solve_budget": len(ref_results),
                    "reference_converged_solves": int(sum(r.converged for r in ref_results)),
                    "reference_profiling_calls": ref_profile_calls,
                    "reference_distinct_optima": ref_diag.distinct_optima,
                    "reference_best_objective_hit_rate": ref_diag.best_objective_hit_rate,
                    "reference_second_optimum_gap": ref_diag.second_optimum_gap,
                    "reference_position_spread_m": ref_diag.position_spread_m,
                    "optimization_regime": ref_diag.optimization_regime,
                    "candidate_best_cost": float(cand.best_cost),
                    "candidate_median_cost": float(cand.median_cost),
                    "pre_solver_features": pre_solver_features,
                }
                datasets.append(dataset_row)

                for old_name, run in strategy_runs.items():
                    family = FAMILY_BY_V2_NAME[old_name]
                    for budget in config.budgets:
                        records.append(_record_prefix(
                            case=case,
                            trial=trial,
                            mode=mode,
                            dataset_seed=dataset_seed,
                            family=family,
                            budget=budget,
                            run=run,
                            reference=reference,
                            ref_diag=ref_diag,
                            prescreen_wall_s=prescreen_wall_s,
                            target=case.target,
                        ))

                hyper_records.extend(_hyper_grid_records(
                    config=config,
                    case=case,
                    trial=trial,
                    mode=mode,
                    dataset_seed=dataset_seed,
                    z=z,
                    cfg=cfg,
                    meas=meas,
                    main_best_known=reference,
                ))

    summaries = _summaries(records, config)
    paired = _paired_vs_random(records, config)
    diagnostics = _dataset_diagnostics(datasets)
    monotonicity = _budget_monotonicity_audit(records, config)
    hyper_summaries = _hyper_summaries(hyper_records, config)
    ml_features = _ml_feature_rows(datasets, records)

    return {
        "meta": {
            "schema_version": 3,
            "design": "budget-sweep, basin-conditioned, cost-accounted random-geometry RSSI start study",
            **asdict(config),
            "modes": [1, 2],
            "strategy_families": list(STRATEGY_FAMILIES),
            "primary_clustering_family": PRIMARY_CLUSTERING_FAMILY,
            "planned_main_local_solves": (
                config.n_geometries * config.n_trials * 2
                * (config.reference_solve_budget + len(STRATEGY_FAMILIES) * max_budget)
            ),
            "planned_hyper_local_solves": (
                config.n_geometries * config.n_trials * 2
                * len(config.hyper_candidate_counts)
                * len(config.hyper_survivor_fractions)
                * len(config.hyper_k_values)
                * config.hyper_budget
                if config.hyper_sweep else 0
            ),
            "measurement": {
                "p0_dbm": meas.rssi.p0_dbm,
                "beta": meas.rssi.beta,
                "sigma_db": meas.rssi.sigma_db,
                "d0_m": meas.rssi.d0_m,
            },
            "important_notes": [
                "budget 1/2/3 outcomes are nested prefixes of one three-start selection",
                "easy/medium/hard labels describe information geometry, not optimization hardness",
                "optimization regime is descriptive and derived only from the independent reference probe",
                "selection objective evaluations and nuisance-profile calls are counted explicitly",
                "random has no prescreen objective cost by design",
                "kmeans_best_member is the primary clustering variant; centroid is historical baseline",
                "pre-solver ML feature export excludes target-dependent CRLB/FIM and reference-solver diagnostics",
                "best-known reference is a strong empirical union, not a proof of global optimality",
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
                "information_stratum": c.stratum,
                "target_m": c.target.tolist(),
                "anchors_m": c.anchors.tolist(),
                "information_metrics": asdict(c.metrics),
            }
            for c in cases
        ],
        "summaries": summaries,
        "paired_vs_random": paired,
        "dataset_diagnostics": diagnostics,
        "budget_monotonicity_audit": monotonicity,
        "datasets": datasets,
        "records": records,
        "hyperparameter_records": hyper_records,
        "hyperparameter_summaries": hyper_summaries,
        "ml_pre_solver_features": ml_features,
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
            writer.writerow({
                key: json.dumps(value) if isinstance(value, (list, dict, tuple)) else value
                for key, value in row.items()
            })


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _markdown_report(result: dict) -> str:
    meta = result["meta"]
    lines = [
        "# Global-start study V3 results",
        "",
        "The primary endpoint is best-known objective discovery under nested local-solve budgets.",
        "Information difficulty (FIM/CRLB geometry) and optimization/basin difficulty are reported separately.",
        "",
        "## Design",
        "",
        f"- geometries: {meta['n_geometries']} (information strata: easy / medium / hard)",
        f"- noise realizations per geometry: {meta['n_trials']}",
        f"- candidate cloud: {meta['candidate_count']} fresh LHS points per dataset",
        f"- survivors: {meta['survivor_count']}",
        f"- nested local budgets: {meta['budgets']}",
        f"- independent reference: {meta['reference_candidate_count']} candidates, {meta['reference_solve_budget']} solves",
        f"- optional K-means hyperparameter grid enabled: {meta['hyper_sweep']}",
        "",
        "## Budget sweep: overall",
        "",
        "| Mode | Budget | Strategy | Success | Median regret | P90 regret | Counted evals | Profile calls | Wall (s) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["summaries"]:
        if row["subset"] != "all":
            continue
        lines.append(
            f"| {row['mode']} | {row['budget']} | {row['strategy_family']} | "
            f"{100*row['best_known_success_rate']:.1f}% | {_fmt(row['median_objective_regret'])} | "
            f"{_fmt(row['p90_objective_regret'])} | {_fmt(row['mean_total_counted_objective_evals'])} | "
            f"{_fmt(row['mean_total_profiling_calls'])} | {_fmt(row['mean_total_strategy_wall_s'])} |"
        )

    lines += [
        "",
        "## Initialization-relevant subset: observed multiple optima",
        "",
        "| Mode | Budget | Strategy | N | Success | Median regret |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for row in result["summaries"]:
        if row["subset"] != "basin_multi":
            continue
        lines.append(
            f"| {row['mode']} | {row['budget']} | {row['strategy_family']} | {row['n_datasets']} | "
            f"{100*row['best_known_success_rate']:.1f}% | {_fmt(row['median_objective_regret'])} |"
        )

    lines += [
        "",
        "## Basin diagnostics",
        "",
        "`multi_best_rare` means the independent reference probe observed multiple optima and fewer than half",
        "of its converged starts reached the best objective. This is a descriptive optimization-hard subset,",
        "not a theorem about the true number or volume of basins.",
        "",
        "| Mode | Subset | N | Multi-optima | Mean optima | Median best-hit rate |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in result["dataset_diagnostics"]:
        if row["subset"] not in {"all", "basin_multi", "basin_multi_best_rare"}:
            continue
        lines.append(
            f"| {row['mode']} | {row['subset']} | {row['n_datasets']} | "
            f"{100*row['multi_observed_optima_rate']:.1f}% | {row['mean_observed_optima']:.2f} | "
            f"{100*row['median_best_objective_hit_rate']:.1f}% |"
        )

    lines += [
        "",
        "## Paired with random on multi-optimum datasets",
        "",
        "Negative regret difference is better than random. Selection cost is shown elsewhere and must be",
        "considered before claiming practical superiority.",
        "",
        "| Mode | Budget | Strategy | Win | Tie | Loss | Mean regret diff | 95% CI |",
        "|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in result["paired_vs_random"]:
        if row["subset"] != "basin_multi":
            continue
        ci = row["mean_regret_difference_geometry_bootstrap_95_ci"]
        lines.append(
            f"| {row['mode']} | {row['budget']} | {row['strategy_family']} | "
            f"{100*row['objective_win_rate_vs_random']:.1f}% | "
            f"{100*row['objective_tie_rate_vs_random']:.1f}% | "
            f"{100*row['objective_loss_rate_vs_random']:.1f}% | "
            f"{_fmt(row['mean_regret_difference_vs_random'])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] |"
        )

    lines += [
        "",
        "## Budget-prefix correctness audit",
        "",
        "Because budgets are nested prefixes, best objective regret should never increase with budget.",
        "Any nonzero violation below is a red flag for the experiment implementation.",
        "",
        "| Mode | Strategy | Datasets checked | Violations |",
        "|---:|---|---:|---:|",
    ]
    for row in result["budget_monotonicity_audit"]:
        lines.append(
            f"| {row['mode']} | {row['strategy_family']} | {row['datasets_checked']} | "
            f"{row['monotonicity_violations']} |"
        )

    if result["hyperparameter_summaries"]:
        lines += [
            "",
            "## K-means best-member hyperparameter sweep",
            "",
            "Fixed local budget = 3. Grid axes are candidate count, survivor fraction and K.",
            "The paired baseline is (50 candidates, 0.6 survivors, K=3).",
            "",
            "| Mode | N | Survivor frac | K | Median gap to main best | Win vs baseline | Tie | Loss |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in result["hyperparameter_summaries"]:
            lines.append(
                f"| {row['mode']} | {row['candidate_count']} | {row['survivor_fraction']:.2f} | "
                f"{row['cluster_k']} | {_fmt(row['median_gap_to_main_best_known'])} | "
                f"{_fmt(None if row['paired_win_rate_vs_50_0.6_k3'] is None else 100*row['paired_win_rate_vs_50_0.6_k3'])}% | "
                f"{_fmt(None if row['paired_tie_rate_vs_50_0.6_k3'] is None else 100*row['paired_tie_rate_vs_50_0.6_k3'])}% | "
                f"{_fmt(None if row['paired_loss_rate_vs_50_0.6_k3'] is None else 100*row['paired_loss_rate_vs_50_0.6_k3'])}% |"
            )

    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- `easy/medium/hard` is **information geometry**, not optimizer difficulty.",
        "- Judge start selection primarily on `basin_multi` and especially `basin_multi_best_rare`.",
        "- A lower likelihood objective can coexist with a larger ground-truth position error under noisy RSSI.",
        "- A strategy that ties random but spends 50 profiling evaluations is not a practical improvement.",
        "- K-means centroid is a baseline; `kmeans_best_member` is the objective-aware clustering policy.",
        "- Mode 2 identifiability is a measurement-information issue; better initialization cannot manufacture information.",
        "- The ML feature table is preparation only. Do not train/deploy a learned selector until V3 shows a",
        "  repeatable policy-selection signal on held-out geometries.",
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
    _write_csv(stem.with_name(stem.name + "_budget_audit.csv"), result["budget_monotonicity_audit"])
    _write_csv(stem.with_name(stem.name + "_hyper_records.csv"), result["hyperparameter_records"])
    _write_csv(stem.with_name(stem.name + "_hyper_summary.csv"), result["hyperparameter_summaries"])
    _write_csv(stem.with_name(stem.name + "_ml_features.csv"), result["ml_pre_solver_features"])
    stem.with_name(stem.name + "_report.md").write_text(
        _markdown_report(result), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small smoke study")
    parser.add_argument("--hyper-sweep", action="store_true", help="also run the 27-cell K-means hyperparameter grid")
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
        default=ROOT / "experiments" / "global_start_v3_results.json",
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

    config = StudyConfig(seed=args.seed, hyper_sweep=args.hyper_sweep, **defaults)
    result = run_study(config, progress=not args.quiet)
    write_outputs(result, args.output)

    print(f"Wrote {args.output}")
    for suffix in (
        "_summary.csv", "_paired_vs_random.csv", "_dataset_diagnostics.csv",
        "_budget_audit.csv", "_report.md", "_ml_features.csv",
    ):
        print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + suffix)}")
    if args.hyper_sweep:
        print(f"Wrote {args.output.with_suffix('').with_name(args.output.stem + '_hyper_summary.csv')}")

    for row in result["summaries"]:
        if row["subset"] == "all" and row["budget"] in config.budgets:
            print(
                f"mode={row['mode']} budget={row['budget']} {row['strategy_family']:<24} "
                f"success={row['best_known_success_rate']:.1%} "
                f"median_regret={_fmt(row['median_objective_regret'])} "
                f"evals={row['mean_total_counted_objective_evals']:.1f}"
            )

    violations = sum(r["monotonicity_violations"] for r in result["budget_monotonicity_audit"])
    if violations:
        raise RuntimeError(f"budget-prefix monotonicity audit failed with {violations} violation(s)")


if __name__ == "__main__":
    main()
