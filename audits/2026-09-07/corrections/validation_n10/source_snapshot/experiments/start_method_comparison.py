"""Focused RSS start-method comparison.

This is the only headline experiment on the clean research branch.  It compares:

1. TOP3: objective prescreening only (best 3 of 50 LHS candidates),
2. PRE+KMEANS3: the same prescreen, then K-means on the 30 survivors and the
   best-cost member of each of three clusters,
3. PRE+KMEANS-MEAN3: the same prescreen and K-means, but the three
   arithmetic cluster means themselves initialize IPOPT (diagnostic ablation),
4. HU2STEP: the standalone two-step estimator of Hu et al. (2025): the
   bias-corrected transformed LS estimate followed by one Gauss--Newton step.

The first three methods use exactly three IPOPT local solves. HU2STEP is a literature
estimator rather than a multistart policy, so its compute is reported separately and
never disguised as an equal-budget local-search method.

Scope is deliberately Mode 1 only: RSSI with known P0 and path-loss exponent. That is
also the assumption set of the Hu et al. known-variance estimator, so the comparison is
clean and interpretable.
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
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anchors import generate_anchors, generate_target
from src.candidates import CandidateSet, generate_candidates, prescreen_rssi
from src.clustering import cluster_candidates, select_best_cluster_members
from src.geometry import DEFAULT_GEO
from src.initializers import hu_two_step_estimator
from src.research import provenance
from src.propagation import MeasurementConfig, RssiParams, rssi_mean, simulate_rssi_measurements
from src.solver import SolveResult, SolverConfig, solve_localization


STRATEGIES = ("top3", "prescreen_kmeans3", "prescreen_kmeans_mean3", "hu_two_step")


@dataclass(frozen=True)
class StudyConfig:
    n_geometries: int = 18
    n_trials: int = 20
    n_anchors: int = 10
    anchor_min_separation_m: float = 250.0
    candidate_count: int = 50
    survivor_count: int = 30
    local_budget: int = 3
    reference_candidate_count: int = 200
    reference_solve_budget: int = 30
    seed: int = 84_100

    def __post_init__(self) -> None:
        if self.n_geometries <= 0 or self.n_trials <= 0:
            raise ValueError("n_geometries and n_trials must be positive")
        if self.n_anchors < 4:
            raise ValueError("n_anchors must be at least 4")
        if self.candidate_count < 3 or self.survivor_count < 3:
            raise ValueError("candidate_count and survivor_count must be at least 3")
        if self.survivor_count > self.candidate_count:
            raise ValueError("survivor_count cannot exceed candidate_count")
        if self.local_budget != 3:
            raise ValueError("the focused comparison fixes the local budget at 3")
        if self.reference_solve_budget < self.local_budget:
            raise ValueError("reference_solve_budget must be >= local_budget")


@dataclass(frozen=True)
class StrategyOutcome:
    position: np.ndarray
    objective: float
    converged: bool
    selection_objective_evals: int
    local_solves: int
    local_objective_evals: int
    local_gradient_evals: int
    selection_wall_s: float
    local_wall_s: float
    silhouette: float | None = None


def _seed(base: int, *parts: int) -> int:
    ss = np.random.SeedSequence([int(base), *(int(p) for p in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _git_metadata() -> dict[str, object]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def _rss_objective(position: np.ndarray, z: np.ndarray, anchors: np.ndarray, meas: MeasurementConfig) -> float:
    p = np.asarray(position, dtype=float).reshape(2)
    d = np.linalg.norm(np.asarray(anchors, dtype=float) - p, axis=1)
    pred = rssi_mean(d, meas.rssi.p0_dbm, meas.rssi.beta, meas.rssi.d0_m)
    residual = (np.asarray(z, dtype=float) - pred) / (meas.rssi.sigma_db or 1.0)
    return float(residual @ residual)


def _best(results: Iterable[SolveResult]) -> SolveResult | None:
    good = [r for r in results if r.converged and np.isfinite(r.objective)]
    return min(good, key=lambda r: r.objective) if good else None


def _empirical_best_known_objective(reference: SolveResult, outcomes: dict[str, StrategyOutcome]) -> float:
    """Best objective actually observed anywhere in the dataset run.

    The independent high-budget reference remains recorded separately.  Calling the
    minimum over the reference and all tested methods "best-known" avoids the
    misleading case where a tested method beats the reference but its regret is merely
    clipped to zero.  This is still empirical and is not a proof of global optimality.
    """
    values = [float(reference.objective)]
    values.extend(float(out.objective) for out in outcomes.values()
                  if out.converged and np.isfinite(out.objective))
    return float(min(values))


def _solve_three(starts: np.ndarray, z: np.ndarray, anchors: np.ndarray, cfg: SolverConfig, meas: MeasurementConfig) -> tuple[SolveResult | None, list[SolveResult], float]:
    results: list[SolveResult] = []
    t0 = time.perf_counter()
    for start in np.asarray(starts, dtype=float):
        results.append(solve_localization(z, anchors, cfg, meas, x0=start))
    wall = time.perf_counter() - t0
    return _best(results), results, wall


def _reference_starts(cand: CandidateSet, budget: int, seed: int) -> np.ndarray:
    """Diverse starts from an independent high-count candidate cloud."""
    selected: list[np.ndarray] = []

    def add(point: np.ndarray) -> None:
        p = np.asarray(point, dtype=float).reshape(2)
        if not any(np.linalg.norm(p - q) <= 1e-8 for q in selected):
            selected.append(p)

    # Strong objective starts.
    for idx in cand.survivor_idx[: min(10, budget)]:
        add(cand.points[idx])

    # Spatially diverse survivors. This is reference construction only, not a tested method.
    k = min(10, len(cand.survivors), budget)
    if k >= 2:
        clusters = cluster_candidates(cand.survivors, k=k, seed=seed)
        idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)
        for j in idx:
            add(cand.survivors[j])

    # Fill remaining budget from objective order.
    for idx in cand.survivor_idx:
        add(cand.points[idx])
        if len(selected) >= budget:
            break
    return np.asarray(selected[:budget], dtype=float)


def _run_top3(cand: CandidateSet, prescreen_wall: float, z: np.ndarray, anchors: np.ndarray, cfg: SolverConfig, meas: MeasurementConfig) -> StrategyOutcome:
    starts = cand.points[cand.survivor_idx[:3]]
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    if best is None:
        return StrategyOutcome(np.full(2, np.nan), np.inf, False, len(cand.points), 3,
                               sum(max(0, r.n_objective_evals) for r in results),
                               sum(max(0, r.n_gradient_evals) for r in results),
                               prescreen_wall, local_wall)
    return StrategyOutcome(best.position.copy(), float(best.objective), True, len(cand.points), 3,
                           sum(max(0, r.n_objective_evals) for r in results),
                           sum(max(0, r.n_gradient_evals) for r in results),
                           prescreen_wall, local_wall)


def _run_kmeans(cand: CandidateSet, prescreen_wall: float, z: np.ndarray, anchors: np.ndarray, cfg: SolverConfig, meas: MeasurementConfig, seed: int) -> StrategyOutcome:
    t0 = time.perf_counter()
    clusters = cluster_candidates(cand.survivors, k=3, seed=seed)
    idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)
    starts = cand.survivors[idx]
    cluster_wall = time.perf_counter() - t0
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    if best is None:
        return StrategyOutcome(np.full(2, np.nan), np.inf, False, len(cand.points), 3,
                               sum(max(0, r.n_objective_evals) for r in results),
                               sum(max(0, r.n_gradient_evals) for r in results),
                               prescreen_wall + cluster_wall, local_wall, clusters.silhouette)
    return StrategyOutcome(best.position.copy(), float(best.objective), True, len(cand.points), 3,
                           sum(max(0, r.n_objective_evals) for r in results),
                           sum(max(0, r.n_gradient_evals) for r in results),
                           prescreen_wall + cluster_wall, local_wall, clusters.silhouette)


def _run_kmeans_means(cand: CandidateSet, prescreen_wall: float, z: np.ndarray, anchors: np.ndarray, cfg: SolverConfig, meas: MeasurementConfig, seed: int) -> StrategyOutcome:
    """Use the three K-means arithmetic means themselves as IPOPT starts.

    This diagnostic mirrors the literal mean-start interpretation of K-means.
    It intentionally uses the same 50 candidates, same 30 survivors, same K=3, and
    same three-local-solve budget as the best-member K-means ablation.
    """
    t0 = time.perf_counter()
    clusters = cluster_candidates(cand.survivors, k=3, seed=seed)
    starts = clusters.centroids.copy()
    cluster_wall = time.perf_counter() - t0
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    if best is None:
        return StrategyOutcome(np.full(2, np.nan), np.inf, False, len(cand.points), 3,
                               sum(max(0, r.n_objective_evals) for r in results),
                               sum(max(0, r.n_gradient_evals) for r in results),
                               prescreen_wall + cluster_wall, local_wall, clusters.silhouette)
    return StrategyOutcome(best.position.copy(), float(best.objective), True, len(cand.points), 3,
                           sum(max(0, r.n_objective_evals) for r in results),
                           sum(max(0, r.n_gradient_evals) for r in results),
                           prescreen_wall + cluster_wall, local_wall, clusters.silhouette)


def _run_hu(z: np.ndarray, anchors: np.ndarray, meas: MeasurementConfig) -> StrategyOutcome:
    t0 = time.perf_counter()
    p = hu_two_step_estimator(z, anchors, meas.rssi.p0_dbm, meas.rssi.beta,
                              sigma_db=meas.rssi.sigma_db, d0_m=meas.rssi.d0_m)
    obj = _rss_objective(p, z, anchors, meas)
    wall = time.perf_counter() - t0
    return StrategyOutcome(np.asarray(p, float), obj, bool(np.all(np.isfinite(p))), 0, 0, 0, 0, wall, 0.0)


def _summary(records: list[dict], strategies: tuple[str, ...] = STRATEGIES) -> list[dict]:
    rows: list[dict] = []
    for strategy in strategies:
        rr = [r for r in records if r["strategy"] == strategy]
        errors = np.asarray([r["position_error_m"] for r in rr if np.isfinite(r["position_error_m"])])
        regrets = np.asarray([r["objective_regret"] for r in rr if np.isfinite(r["objective_regret"])])
        rows.append({
            "strategy": strategy,
            "n": len(rr),
            "error_population": "finite returned estimates; failures reported separately, not an unconditional RMSE",
            "convergence_rate": float(np.mean([r["converged"] for r in rr])),
            "best_known_hit_rate": float(np.mean([r["success_best_known"] for r in rr])),
            "median_error_m": float(np.median(errors)) if len(errors) else float("nan"),
            "rmse_m": float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan"),
            "p90_error_m": float(np.percentile(errors, 90)) if len(errors) else float("nan"),
            "median_objective_regret": float(np.median(regrets)) if len(regrets) else float("nan"),
            "p90_objective_regret": float(np.percentile(regrets, 90)) if len(regrets) else float("nan"),
            "mean_selection_objective_evals": float(np.mean([r["selection_objective_evals"] for r in rr])),
            "mean_local_solves": float(np.mean([r["local_solves"] for r in rr])),
            "mean_local_objective_evals": float(np.mean([r["local_objective_evals"] for r in rr])),
            "mean_total_wall_s": float(np.mean([r["selection_wall_s"] + r["local_wall_s"] for r in rr])),
        })
    return rows


def _paired(records: list[dict], strategies: tuple[str, ...] = STRATEGIES) -> list[dict]:
    by = {(r["geometry"], r["trial"], r["strategy"]): r for r in records}
    out: list[dict] = []
    for strategy in strategies:
        if strategy == "top3":
            continue
        diffs_regret, diffs_error = [], []
        wins = ties = losses = 0
        for g, t, s in sorted(by):
            if s != "top3":
                continue
            base = by[(g, t, "top3")]
            other = by[(g, t, strategy)]
            if not base.get("converged", True) or not other.get("converged", True):
                continue
            if not np.all(np.isfinite([base["winner_objective"], other["winner_objective"]])):
                continue
            # Win/tie/loss must compare the actual attained objectives.  Regret is
            # clipped at zero against the empirical best-known objective, so using
            # regret here can turn two genuinely different objectives into a false tie.
            d_obj = other["winner_objective"] - base["winner_objective"]
            tol = max(other["objective_tolerance"], base["objective_tolerance"])
            if d_obj < -tol:
                wins += 1
            elif d_obj > tol:
                losses += 1
            else:
                ties += 1
            diffs_regret.append(other["objective_regret"] - base["objective_regret"])
            diffs_error.append(other["position_error_m"] - base["position_error_m"])
        n = wins + ties + losses
        out.append({
            "strategy_vs_top3": strategy,
            "n_pairs": n,
            "objective_win_rate": wins / n if n else np.nan,
            "objective_tie_rate": ties / n if n else np.nan,
            "objective_loss_rate": losses / n if n else np.nan,
            "mean_regret_delta": float(np.mean(diffs_regret)) if diffs_regret else np.nan,
            "median_error_delta_m": float(np.median(diffs_error)) if diffs_error else np.nan,
        })
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def _pct(x: float) -> str:
    return f"{100*x:.1f}\\%"


def _latex_report(summary: list[dict], paired: list[dict], meta: dict) -> str:
    by = {r["strategy"]: r for r in summary}
    labels = {
        "top3": "Prescreen Top-3",
        "prescreen_kmeans3": "Prescreen + K-means (best member)",
        "prescreen_kmeans_mean3": "Prescreen + K-means (arithmetic means)",
        "hu_two_step": "Hu two-step",
    }
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{siunitx}",
        r"\usepackage{hyperref}",
        r"\title{Focused Comparison of RSS Localization Start Methods}",
        r"\author{BasinLoc experiment report}",
        r"\date{}",
        r"\begin{document}", r"\maketitle",
        r"\section{Question}",
        "Under the known-channel RSS model, does K-means add value beyond objective prescreening, does using the literal K-means arithmetic means change the result, and how do the multistart methods compare with the two-step estimator of Hu et al. (2025)?",
        r"\section{Design}",
        f"The study uses {meta['n_geometries']} geometries, {meta['n_trials']} noise realizations per geometry, {meta['n_anchors']} anchors, and a three-IPOPT-solve budget for all three multistart methods. Candidate selection uses {meta['candidate_count']} Latin-hypercube points and keeps {meta['survivor_count']} after objective prescreening. The arithmetic-mean variant is a diagnostic of the literal cluster-mean start rule. The Hu method is a standalone estimator and therefore uses no IPOPT solves.",
        r"\section{Results}",
        r"\begin{table}[h]\centering",
        r"\caption{Accuracy and empirical best-known objective recovery.}",
        r"\begin{tabular}{lrrrrr}\toprule",
        r"Method & Hit rate & Median error (m) & RMSE (m) & P90 error (m) & P90 regret \\ \midrule",
    ]
    for strategy in STRATEGIES:
        row = by[strategy]
        lines.append(f"{labels[strategy]} & {_pct(row['best_known_hit_rate'])} & {row['median_error_m']:.2f} & {row['rmse_m']:.2f} & {row['p90_error_m']:.2f} & {row['p90_objective_regret']:.3g} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              r"\begin{table}[h]\centering", r"\caption{Paired comparison against prescreen Top-3. Win/tie/loss uses the attained objective directly.}",
              r"\begin{tabular}{lrrrrr}\toprule", r"Method & Win & Tie & Loss & Mean regret delta & Median error delta (m) \\ \midrule"]
    for row in paired:
        lines.append(f"{labels[row['strategy_vs_top3']]} & {_pct(row['objective_win_rate'])} & {_pct(row['objective_tie_rate'])} & {_pct(row['objective_loss_rate'])} & {row['mean_regret_delta']:.3g} & {row['median_error_delta_m']:.2f} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              r"\begin{table}[h]\centering", r"\caption{Mean computational cost per dataset.}",
              r"\begin{tabular}{lrrrr}\toprule", r"Method & Selection evals & IPOPT solves & IPOPT objective evals & Wall time (s) \\ \midrule"]
    for strategy in STRATEGIES:
        row = by[strategy]
        lines.append(f"{labels[strategy]} & {row['mean_selection_objective_evals']:.1f} & {row['mean_local_solves']:.1f} & {row['mean_local_objective_evals']:.1f} & {row['mean_total_wall_s']:.4f} \\\\")
    lines += [
        r"\bottomrule\end{tabular}\end{table}",
        r"\section{Interpretation guardrails}",
        r"The independent high-budget reference is recorded separately. The empirical best-known objective is the minimum objective observed across that reference and all tested methods; it is not a proof of global optimality. All three multistart methods have equal local-solve budgets and share the same candidate cloud and objective prescreen. The mean row is diagnostic: it tests the literal use of K-means arithmetic means as starts, while the best-member row isolates diversity without moving starts away from sampled low-cost candidates. The Hu estimator is not an equal-budget multistart method; it is included as an external literature baseline and its runtime is reported explicitly.",
        r"\end{document}", ""
    ]
    return "\n".join(lines)


def run(
    config: StudyConfig,
    progress: bool = True,
    strategies: tuple[str, ...] = STRATEGIES,
) -> dict:
    strategies = tuple(strategies)
    allowed = set(STRATEGIES)
    unknown = set(strategies) - allowed
    if unknown:
        raise ValueError(f"unknown strategies: {sorted(unknown)}")
    if "top3" not in strategies:
        raise ValueError("top3 must be included as the paired baseline")

    meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0))
    cfg = SolverConfig(mode=1, geo=DEFAULT_GEO)
    records: list[dict] = []
    started = time.perf_counter()

    for g in range(config.n_geometries):
        anchors = generate_anchors(config.n_anchors, DEFAULT_GEO,
                                   seed=_seed(config.seed, 10, g),
                                   min_separation_m=config.anchor_min_separation_m)
        target = generate_target(DEFAULT_GEO, seed=_seed(config.seed, 11, g), margin_frac=0.1)
        if progress:
            print(f"geometry {g+1}/{config.n_geometries}")
        for trial in range(config.n_trials):
            dataset_seed = _seed(config.seed, 20, g, trial)
            rng = np.random.default_rng(_seed(dataset_seed, 1))
            z = simulate_rssi_measurements(target, anchors, meas.rssi, rng)

            points = generate_candidates(config.candidate_count, DEFAULT_GEO, seed=_seed(dataset_seed, 2))
            t0 = time.perf_counter()
            cand = prescreen_rssi(z, anchors, meas.rssi, points=points, n_survivors=config.survivor_count)
            prescreen_wall = time.perf_counter() - t0

            ref_points = generate_candidates(config.reference_candidate_count, DEFAULT_GEO, seed=_seed(dataset_seed, 3))
            ref_cand = prescreen_rssi(z, anchors, meas.rssi, points=ref_points,
                                      n_survivors=min(max(config.reference_solve_budget, 30), config.reference_candidate_count))
            ref_starts = _reference_starts(ref_cand, config.reference_solve_budget, _seed(dataset_seed, 4))
            ref_results = [solve_localization(z, anchors, cfg, meas, x0=p) for p in ref_starts]
            reference = _best(ref_results)
            if reference is None:
                raise RuntimeError(f"reference failed for geometry={g}, trial={trial}")
            outcomes: dict[str, StrategyOutcome] = {}
            if "top3" in strategies:
                outcomes["top3"] = _run_top3(cand, prescreen_wall, z, anchors, cfg, meas)
            if "prescreen_kmeans3" in strategies:
                outcomes["prescreen_kmeans3"] = _run_kmeans(
                    cand, prescreen_wall, z, anchors, cfg, meas, _seed(dataset_seed, 5)
                )
            if "prescreen_kmeans_mean3" in strategies:
                outcomes["prescreen_kmeans_mean3"] = _run_kmeans_means(
                    cand, prescreen_wall, z, anchors, cfg, meas, _seed(dataset_seed, 5)
                )
            if "hu_two_step" in strategies:
                outcomes["hu_two_step"] = _run_hu(z, anchors, meas)
            best_known = _empirical_best_known_objective(reference, outcomes)
            tol = 1e-6 * (1.0 + abs(best_known))
            for strategy, out in outcomes.items():
                regret = max(0.0, float(out.objective - best_known)) if np.isfinite(out.objective) else np.inf
                records.append({
                    "geometry": g, "trial": trial, "dataset_seed": dataset_seed,
                    "strategy": strategy, "converged": bool(out.converged),
                    "position_error_m": float(np.linalg.norm(out.position - target)) if out.converged else np.inf,
                    "winner_objective": float(out.objective),
                    "independent_reference_objective": float(reference.objective),
                    "best_known_objective": float(best_known),
                    "objective_regret": float(regret), "objective_tolerance": float(tol),
                    "success_best_known": bool(out.converged and out.objective <= best_known + tol),
                    "selection_objective_evals": out.selection_objective_evals,
                    "local_solves": out.local_solves,
                    "local_objective_evals": out.local_objective_evals,
                    "local_gradient_evals": out.local_gradient_evals,
                    "selection_wall_s": float(out.selection_wall_s), "local_wall_s": float(out.local_wall_s),
                    "kmeans_silhouette": out.silhouette,
                })

    summary = _summary(records, strategies)
    paired = _paired(records, strategies)
    meta = {
        "provenance": provenance(ROOT),
        **asdict(config),
        "scope": "Mode 1 RSSI, known P0 and beta",
        "strategies": list(strategies),
        "measurement": asdict(meas.rssi),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), **_git_metadata()},
        "elapsed_seconds": time.perf_counter() - started,
        "reference_note": "independent high-budget reference recorded separately; empirical best-known is the minimum objective observed across the reference and tested methods, not a global-optimality proof",
    }
    return {"meta": meta, "summary": summary, "paired_vs_top3": paired, "records": records}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    config = StudyConfig(n_geometries=4, n_trials=5, reference_solve_budget=12) if args.quick else StudyConfig()
    result = run(config)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "start_method_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_csv(out / "start_method_summary.csv", result["summary"])
    _write_csv(out / "start_method_paired.csv", result["paired_vs_top3"])
    _write_csv(out / "start_method_records.csv", result["records"])
    (out / "start_method_report.tex").write_text(_latex_report(result["summary"], result["paired_vs_top3"], result["meta"]), encoding="utf-8")
    print(json.dumps({"summary": result["summary"], "paired_vs_top3": result["paired_vs_top3"]}, indent=2))
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()
