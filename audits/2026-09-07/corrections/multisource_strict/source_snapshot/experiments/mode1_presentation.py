"""Presentation-ready Mode-1 experiment.

This script keeps the single-source known-channel RSS problem isolated from Mode 2 and
uses the project configuration requested for the presentation:

* 5 km x 5 km Tehran-centred ROI,
* 6 random anchors per scene,
* a fresh random anchor geometry and target for every scene,
* paired noise sweep at sigma={2,4,6,8} dB,
* four equal-budget IPOPT initialization policies,
* position-only RSS CRLB reported beside empirical localization error.

The four headline initialization policies are:

1. ``top3``: best three of 50 Latin-hypercube candidates after objective prescreening,
2. ``prescreen_kmeans3``: best-cost member of each of K=3 survivor clusters,
3. ``prescreen_kmeans_mean3``: the three arithmetic cluster means,
4. ``geometry_neighborhood3``: the best screened candidate plus two starts displaced
   along the locally weakest Fisher-information direction induced by the anchor geometry.

The geometry-neighborhood method uses no ground-truth information. It uses only the
anchor coordinates, the known RSS channel parameters and the prescreened candidate.
All four headline methods therefore share the same 50 candidate objective evaluations
and exactly three IPOPT local solves per dataset.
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

from src.anchors import generate_anchors, generate_target, anchor_geometry_summary
from src.candidates import CandidateSet, generate_candidates, prescreen_rssi
from src.clustering import cluster_candidates, select_best_cluster_members
from src.crlb import SingularFIMError, rssi_crlb, rssi_fim_position
from src.geometry import GeoConfig, TEHRAN_LAT, TEHRAN_LON
from src.initializers import hu_two_step_estimator
from src.research import provenance
from src.propagation import MeasurementConfig, RssiParams, rssi_mean
from src.solver import SolveResult, SolverConfig, solve_localization


MODE1_GEO = GeoConfig(
    name="Tehran-5km",
    ref_lat=TEHRAN_LAT,
    ref_lon=TEHRAN_LON,
    extent_e_m=5_000.0,
    extent_n_m=5_000.0,
)

HEADLINE_STRATEGIES = (
    "top3",
    "prescreen_kmeans3",
    "prescreen_kmeans_mean3",
    "geometry_neighborhood3",
)
OPTIONAL_STRATEGIES = ("hu_two_step",)


@dataclass(frozen=True)
class StudyConfig:
    n_scenes: int = 100
    n_anchors: int = 6
    anchor_min_separation_m: float = 250.0
    candidate_count: int = 50
    survivor_count: int = 30
    local_budget: int = 3
    reference_candidate_count: int = 200
    reference_solve_budget: int = 20
    noise_levels_db: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0)
    geometry_neighborhood_radius_frac: float = 0.08
    seed: int = 84_200
    include_hu: bool = False

    def __post_init__(self) -> None:
        if self.n_scenes <= 0:
            raise ValueError("n_scenes must be positive")
        if self.n_anchors < 4:
            raise ValueError("n_anchors must be at least 4")
        if self.anchor_min_separation_m < 0.0:
            raise ValueError("anchor_min_separation_m must be non-negative")
        if self.candidate_count < 3 or self.survivor_count < 3:
            raise ValueError("candidate_count and survivor_count must be at least 3")
        if self.survivor_count > self.candidate_count:
            raise ValueError("survivor_count cannot exceed candidate_count")
        if self.local_budget != 3:
            raise ValueError("the presentation comparison fixes the local budget at 3")
        if self.reference_solve_budget < self.local_budget:
            raise ValueError("reference_solve_budget must be >= local_budget")
        if not self.noise_levels_db or any(s <= 0.0 for s in self.noise_levels_db):
            raise ValueError("noise_levels_db must contain positive values")
        if not 0.0 < self.geometry_neighborhood_radius_frac < 0.5:
            raise ValueError("geometry_neighborhood_radius_frac must be in (0, 0.5)")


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
    bound_violation_m: float = 0.0
    boundary_hit: bool = False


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


def _solve_three(
    starts: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
) -> tuple[SolveResult | None, list[SolveResult], float]:
    results: list[SolveResult] = []
    t0 = time.perf_counter()
    for start in np.asarray(starts, dtype=float):
        results.append(solve_localization(z, anchors, cfg, meas, x0=start))
    wall = time.perf_counter() - t0
    return _best(results), results, wall


def _outcome_from_results(
    best: SolveResult | None,
    results: list[SolveResult],
    selection_evals: int,
    selection_wall: float,
    local_wall: float,
    silhouette: float | None = None,
) -> StrategyOutcome:
    if best is None:
        return StrategyOutcome(
            np.full(2, np.nan), np.inf, False, selection_evals, 3,
            sum(max(0, r.n_objective_evals) for r in results),
            sum(max(0, r.n_gradient_evals) for r in results),
            selection_wall, local_wall, silhouette, 0.0, False,
        )
    return StrategyOutcome(
        best.position.copy(), float(best.objective), True, selection_evals, 3,
        sum(max(0, r.n_objective_evals) for r in results),
        sum(max(0, r.n_gradient_evals) for r in results),
        selection_wall, local_wall, silhouette,
        float(best.bound_violation_m), bool(best.boundary_hit),
    )


def _run_top3(cand: CandidateSet, prescreen_wall: float, z: np.ndarray, anchors: np.ndarray,
              cfg: SolverConfig, meas: MeasurementConfig) -> StrategyOutcome:
    starts = cand.points[cand.survivor_idx[:3]]
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    return _outcome_from_results(best, results, len(cand.points), prescreen_wall, local_wall)


def _run_kmeans(cand: CandidateSet, prescreen_wall: float, z: np.ndarray, anchors: np.ndarray,
                cfg: SolverConfig, meas: MeasurementConfig, seed: int) -> StrategyOutcome:
    t0 = time.perf_counter()
    clusters = cluster_candidates(cand.survivors, k=3, seed=seed)
    idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)
    starts = cand.survivors[idx]
    selection_wall = prescreen_wall + (time.perf_counter() - t0)
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    return _outcome_from_results(
        best, results, len(cand.points), selection_wall, local_wall, clusters.silhouette
    )


def _run_kmeans_means(cand: CandidateSet, prescreen_wall: float, z: np.ndarray,
                      anchors: np.ndarray, cfg: SolverConfig, meas: MeasurementConfig,
                      seed: int) -> StrategyOutcome:
    t0 = time.perf_counter()
    clusters = cluster_candidates(cand.survivors, k=3, seed=seed)
    starts = MODE1_GEO.clip(clusters.centroids.copy())
    selection_wall = prescreen_wall + (time.perf_counter() - t0)
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    return _outcome_from_results(
        best, results, len(cand.points), selection_wall, local_wall, clusters.silhouette
    )


def geometry_neighborhood_starts(
    cand: CandidateSet,
    anchors: np.ndarray,
    rssi: RssiParams,
    *,
    geo: GeoConfig = MODE1_GEO,
    radius_frac: float = 0.08,
) -> np.ndarray:
    """Three starts centred on the best candidate and aligned to weak Fisher geometry.

    The local 2x2 RSS Fisher-information matrix is evaluated at the best prescreened
    candidate. Its smallest-eigenvalue eigenvector is the direction in which the anchor
    geometry provides the least local information. We deliberately probe that direction
    with plus/minus offsets while retaining the best screened point itself.

    This is an experimental initialization policy, not a literature baseline.
    """
    center = np.asarray(cand.points[cand.survivor_idx[0]], dtype=float).reshape(2)
    radius = float(radius_frac * min(geo.extent_e_m, geo.extent_n_m))

    try:
        fim = rssi_fim_position(center, anchors, sigma_db=1.0, beta=rssi.beta)
        eigvals, eigvecs = np.linalg.eigh(fim)
        direction = eigvecs[:, int(np.argmin(eigvals))]
    except Exception:
        # Geometry-only fallback: principal axis of the anchor cloud.
        centered = np.asarray(anchors, dtype=float) - np.mean(anchors, axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        direction = vh[0]

    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm <= 1e-12:
        direction = np.array([1.0, 0.0])
    else:
        direction = direction / norm

    starts = np.vstack([center, center + radius * direction, center - radius * direction])
    starts = geo.clip(starts)

    # Clipping near a boundary can collapse one perturbation onto the centre. If so,
    # probe the perpendicular direction instead, still using only anchor geometry.
    if np.linalg.norm(starts[1] - starts[0]) < 1e-8 or np.linalg.norm(starts[2] - starts[0]) < 1e-8:
        perp = np.array([-direction[1], direction[0]])
        starts = np.vstack([center, center + radius * perp, center - radius * perp])
        starts = geo.clip(starts)
    return starts


def _run_geometry_neighborhood(
    cand: CandidateSet,
    prescreen_wall: float,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
    radius_frac: float,
) -> StrategyOutcome:
    t0 = time.perf_counter()
    starts = geometry_neighborhood_starts(
        cand, anchors, meas.rssi, geo=cfg.geo, radius_frac=radius_frac
    )
    selection_wall = prescreen_wall + (time.perf_counter() - t0)
    best, results, local_wall = _solve_three(starts, z, anchors, cfg, meas)
    return _outcome_from_results(best, results, len(cand.points), selection_wall, local_wall)


def _run_hu(z: np.ndarray, anchors: np.ndarray, meas: MeasurementConfig) -> StrategyOutcome:
    t0 = time.perf_counter()
    p = hu_two_step_estimator(
        z, anchors, meas.rssi.p0_dbm, meas.rssi.beta,
        sigma_db=meas.rssi.sigma_db, d0_m=meas.rssi.d0_m,
    )
    p = MODE1_GEO.clip(np.asarray(p, dtype=float))
    obj = _rss_objective(p, z, anchors, meas)
    wall = time.perf_counter() - t0
    return StrategyOutcome(p, obj, bool(np.all(np.isfinite(p))), 0, 0, 0, 0, wall, 0.0)


def _reference_starts(cand: CandidateSet, budget: int, seed: int) -> np.ndarray:
    selected: list[np.ndarray] = []

    def add(point: np.ndarray) -> None:
        p = np.asarray(point, dtype=float).reshape(2)
        if not any(np.linalg.norm(p - q) <= 1e-8 for q in selected):
            selected.append(p)

    for idx in cand.survivor_idx[: min(10, budget)]:
        add(cand.points[idx])
    k = min(10, len(cand.survivors), budget)
    if k >= 2:
        clusters = cluster_candidates(cand.survivors, k=k, seed=seed)
        idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)
        for j in idx:
            add(cand.survivors[j])
    for idx in cand.survivor_idx:
        add(cand.points[idx])
        if len(selected) >= budget:
            break
    return np.asarray(selected[:budget], dtype=float)


def _strategy_names(config: StudyConfig) -> tuple[str, ...]:
    return HEADLINE_STRATEGIES + OPTIONAL_STRATEGIES if config.include_hu else HEADLINE_STRATEGIES


def _empirical_best_known_objective(reference: SolveResult, outcomes: dict[str, StrategyOutcome]) -> float:
    values = [float(reference.objective)]
    values.extend(
        float(out.objective) for out in outcomes.values()
        if out.converged and np.isfinite(out.objective)
    )
    return float(min(values))


def _summary(records: list[dict], strategies: tuple[str, ...]) -> list[dict]:
    rows: list[dict] = []
    for sigma in sorted({float(r["sigma_db"]) for r in records}):
        for strategy in strategies:
            rr = [r for r in records if float(r["sigma_db"]) == sigma and r["strategy"] == strategy]
            ok = [r for r in rr if r["converged"] and np.isfinite(r["position_error_m"])]
            errors = np.asarray([r["position_error_m"] for r in ok], dtype=float)
            crlbs = np.asarray([r["crlb_rmse_m"] for r in ok if np.isfinite(r["crlb_rmse_m"])], dtype=float)
            regrets = np.asarray([r["objective_regret"] for r in rr if np.isfinite(r["objective_regret"])], dtype=float)
            rmse = float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")
            rms_crlb = float(np.sqrt(np.mean(crlbs**2))) if len(crlbs) else float("nan")
            rows.append({
                "sigma_db": sigma,
                "strategy": strategy,
                "n": len(rr),
                "error_population": "successful trials only; use corrected large-scale runner for explicit fallback-policy RMSE",
                "failure_rate": float(np.mean([not r["converged"] for r in rr])) if rr else float("nan"),
                "convergence_rate": float(np.mean([r["converged"] for r in rr])) if rr else float("nan"),
                "best_known_hit_rate": float(np.mean([r["success_best_known"] for r in rr])) if rr else float("nan"),
                "boundary_hit_rate": float(np.mean([r.get("boundary_hit", False) for r in rr])) if rr else float("nan"),
                "median_error_m": float(np.median(errors)) if len(errors) else float("nan"),
                "rmse_m": rmse,
                "p90_error_m": float(np.percentile(errors, 90)) if len(errors) else float("nan"),
                "rms_crlb_m": rms_crlb,
                "rmse_over_rms_crlb": float(rmse / rms_crlb) if np.isfinite(rmse) and rms_crlb > 0 else float("nan"),
                "median_error_over_crlb": float(np.median([
                    r["position_error_m"] / r["crlb_rmse_m"] for r in ok
                    if np.isfinite(r["crlb_rmse_m"]) and r["crlb_rmse_m"] > 0
                ])) if ok else float("nan"),
                "median_objective_regret": float(np.median(regrets)) if len(regrets) else float("nan"),
                "p90_objective_regret": float(np.percentile(regrets, 90)) if len(regrets) else float("nan"),
                "mean_selection_objective_evals": float(np.mean([r["selection_objective_evals"] for r in rr])) if rr else float("nan"),
                "mean_local_solves": float(np.mean([r["local_solves"] for r in rr])) if rr else float("nan"),
                "mean_local_objective_evals": float(np.mean([r["local_objective_evals"] for r in rr])) if rr else float("nan"),
                "mean_total_wall_s": float(np.mean([r["selection_wall_s"] + r["local_wall_s"] for r in rr])) if rr else float("nan"),
            })
    return rows


def _paired(records: list[dict], strategies: tuple[str, ...]) -> list[dict]:
    by = {(int(r["scene"]), float(r["sigma_db"]), r["strategy"]): r for r in records}
    rows: list[dict] = []
    for sigma in sorted({float(r["sigma_db"]) for r in records}):
        for strategy in strategies:
            if strategy == "top3":
                continue
            wins = ties = losses = 0
            d_err: list[float] = []
            d_regret: list[float] = []
            for scene in sorted({int(r["scene"]) for r in records}):
                base = by.get((scene, sigma, "top3"))
                other = by.get((scene, sigma, strategy))
                if base is None or other is None:
                    continue
                if not base.get("converged", True) or not other.get("converged", True):
                    continue
                if not np.all(np.isfinite([base["winner_objective"], other["winner_objective"]])):
                    continue
                d_obj = float(other["winner_objective"] - base["winner_objective"])
                tol = max(float(other["objective_tolerance"]), float(base["objective_tolerance"]))
                if d_obj < -tol:
                    wins += 1
                elif d_obj > tol:
                    losses += 1
                else:
                    ties += 1
                d_err.append(float(other["position_error_m"] - base["position_error_m"]))
                d_regret.append(float(other["objective_regret"] - base["objective_regret"]))
            n = wins + ties + losses
            rows.append({
                "sigma_db": sigma,
                "strategy_vs_top3": strategy,
                "n_pairs": n,
                "objective_win_rate": wins / n if n else float("nan"),
                "objective_tie_rate": ties / n if n else float("nan"),
                "objective_loss_rate": losses / n if n else float("nan"),
                "mean_regret_delta": float(np.mean(d_regret)) if d_regret else float("nan"),
                "median_error_delta_m": float(np.median(d_err)) if d_err else float("nan"),
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _write_plot(path: Path, summary: list[dict], strategies: tuple[str, ...]) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for strategy in strategies:
        rows = sorted((r for r in summary if r["strategy"] == strategy), key=lambda r: r["sigma_db"])
        ax.plot([r["sigma_db"] for r in rows], [r["rmse_m"] for r in rows], marker="o", label=strategy)
    crlb_rows = sorted((r for r in summary if r["strategy"] == "top3"), key=lambda r: r["sigma_db"])
    ax.plot([r["sigma_db"] for r in crlb_rows], [r["rms_crlb_m"] for r in crlb_rows], marker="s", linestyle="--", label="CRLB")
    ax.set_xlabel("RSS shadowing sigma (dB)")
    ax.set_ylabel("Position RMSE (m)")
    ax.set_title("Mode 1: localization RMSE vs RSS noise")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_markdown(path: Path, meta: dict, summary: list[dict], strategies: tuple[str, ...]) -> None:
    labels = {
        "top3": "Top-3 prescreen",
        "prescreen_kmeans3": "K-means best member",
        "prescreen_kmeans_mean3": "K-means mean",
        "geometry_neighborhood3": "Geometry-aware neighborhood",
        "hu_two_step": "Hu two-step + ROI projection (legacy key)",
    }
    lines = [
        "# Mode 1 presentation summary",
        "",
        f"- ROI: {meta['geo']['extent_e_m']:.0f} m x {meta['geo']['extent_n_m']:.0f} m",
        f"- ENU bounds: E=[{meta['enu_bounds_m']['east_min']:.0f}, {meta['enu_bounds_m']['east_max']:.0f}] m, N=[{meta['enu_bounds_m']['north_min']:.0f}, {meta['enu_bounds_m']['north_max']:.0f}] m",
        "- Candidate sampling: 2-D Latin Hypercube scaled to those exact ENU bounds.",
        f"- Random anchors per scene: {meta['n_anchors']}",
        f"- Independent random scenes: {meta['n_scenes']}",
        f"- Candidate / survivor / IPOPT budget: {meta['candidate_count']} / {meta['survivor_count']} / {meta['local_budget']}",
        f"- RSS model: P0={meta['measurement']['p0_dbm']} dBm, beta={meta['measurement']['beta']}",
        f"- Noise sweep: {meta['noise_levels_db']} dB",
        "- CRLB: position-only RSS CRLB with known P0 and beta, evaluated at the true target for each random scene.",
        "",
        "## Headline table",
        "",
        "| sigma (dB) | method | RMSE (m) | RMS CRLB (m) | RMSE/CRLB | best-known hit | boundary hit |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["strategy"] not in strategies:
            continue
        lines.append(
            f"| {row['sigma_db']:.0f} | {labels[row['strategy']]} | {row['rmse_m']:.1f} | "
            f"{row['rms_crlb_m']:.1f} | {row['rmse_over_rms_crlb']:.2f} | "
            f"{100*row['best_known_hit_rate']:.1f}% | {100*row['boundary_hit_rate']:.1f}% |"
        )
    lines += [
        "",
        "## Presentation guardrails",
        "",
        "- The CRLB is a theoretical local benchmark, not a guarantee that every noisy realization lies above it.",
        "- The empirical best-known objective is the best objective observed among the high-budget reference and tested methods; it is not a proof of global optimality.",
        "- All four headline initialization methods use the same random scene, same measurements, same candidate cloud, same prescreen, and exactly three IPOPT local solves.",
        "- Anchor positions are random across scenes but identical across methods within a scene; changing anchors between methods would make the comparison unfair.",
        "- Boundary-hit rate reports how often the bounded IPOPT optimum lands on the ROI edge; those cases are important when interpreting the unconstrained/local CRLB benchmark.",
        "- Geometry-aware neighborhood is an experimental method introduced in this project, not a literature baseline.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config: StudyConfig, progress: bool = True) -> dict:
    strategies = _strategy_names(config)
    cfg = SolverConfig(mode=1, geo=MODE1_GEO, position_bounded=True)
    records: list[dict] = []
    anchor_rows: list[dict] = []
    scene_rows: list[dict] = []
    started = time.perf_counter()

    for scene in range(config.n_scenes):
        anchor_seed = _seed(config.seed, 10, scene)
        target_seed = _seed(config.seed, 11, scene)
        noise_seed = _seed(config.seed, 12, scene)
        candidate_seed = _seed(config.seed, 13, scene)
        reference_seed = _seed(config.seed, 14, scene)

        anchors = generate_anchors(
            config.n_anchors, MODE1_GEO, seed=anchor_seed,
            min_separation_m=config.anchor_min_separation_m,
        )
        target = generate_target(MODE1_GEO, seed=target_seed, margin_frac=0.1)
        standard_noise = np.random.default_rng(noise_seed).normal(0.0, 1.0, size=config.n_anchors)
        candidate_points = generate_candidates(config.candidate_count, MODE1_GEO, seed=candidate_seed)
        reference_points = generate_candidates(config.reference_candidate_count, MODE1_GEO, seed=reference_seed)

        geom = anchor_geometry_summary(anchors, target)
        scene_rows.append({
            "scene": scene,
            "anchor_seed": anchor_seed,
            "target_seed": target_seed,
            "noise_seed": noise_seed,
            "target_e_m": float(target[0]),
            "target_n_m": float(target[1]),
            **geom,
        })
        for j, anchor in enumerate(anchors):
            anchor_rows.append({
                "scene": scene,
                "anchor_index": j,
                "anchor_e_m": float(anchor[0]),
                "anchor_n_m": float(anchor[1]),
            })

        if progress:
            print(f"scene {scene+1}/{config.n_scenes}  gdop_proxy={geom['gdop_proxy']:.2f}")

        clean = rssi_mean(
            np.linalg.norm(anchors - target, axis=1), -30.0, 3.0, 1.0
        )

        for sigma in config.noise_levels_db:
            meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=float(sigma)))
            z = clean + float(sigma) * standard_noise

            try:
                crlb = rssi_crlb(
                    target, anchors, sigma_db=float(sigma), beta=meas.rssi.beta,
                    joint_p0_beta=False, d0_m=meas.rssi.d0_m,
                )
                crlb_rmse_m = float(crlb.rmse_bound_m)
                crlb_condition = float(crlb.condition_number)
            except SingularFIMError as exc:
                crlb_rmse_m = float("inf")
                crlb_condition = float(exc.condition_number or np.inf)

            t0 = time.perf_counter()
            cand = prescreen_rssi(
                z, anchors, meas.rssi, points=candidate_points,
                n_survivors=config.survivor_count, geo=MODE1_GEO,
            )
            prescreen_wall = time.perf_counter() - t0

            ref_cand = prescreen_rssi(
                z, anchors, meas.rssi, points=reference_points,
                n_survivors=min(max(config.reference_solve_budget, 30), config.reference_candidate_count),
                geo=MODE1_GEO,
            )
            ref_starts = _reference_starts(
                ref_cand, config.reference_solve_budget,
                _seed(config.seed, 15, scene, int(round(10 * sigma))),
            )
            ref_results = [solve_localization(z, anchors, cfg, meas, x0=p) for p in ref_starts]
            reference = _best(ref_results)
            if reference is None:
                raise RuntimeError(f"reference failed for scene={scene}, sigma={sigma}")

            outcomes: dict[str, StrategyOutcome] = {
                "top3": _run_top3(cand, prescreen_wall, z, anchors, cfg, meas),
                "prescreen_kmeans3": _run_kmeans(
                    cand, prescreen_wall, z, anchors, cfg, meas,
                    _seed(config.seed, 16, scene, int(round(10 * sigma))),
                ),
                "prescreen_kmeans_mean3": _run_kmeans_means(
                    cand, prescreen_wall, z, anchors, cfg, meas,
                    _seed(config.seed, 16, scene, int(round(10 * sigma))),
                ),
                "geometry_neighborhood3": _run_geometry_neighborhood(
                    cand, prescreen_wall, z, anchors, cfg, meas,
                    config.geometry_neighborhood_radius_frac,
                ),
            }
            if config.include_hu:
                outcomes["hu_two_step"] = _run_hu(z, anchors, meas)

            best_known = _empirical_best_known_objective(reference, outcomes)
            tol = 1e-6 * (1.0 + abs(best_known))
            for strategy, out in outcomes.items():
                err = float(np.linalg.norm(out.position - target)) if out.converged else float("inf")
                regret = max(0.0, float(out.objective - best_known)) if np.isfinite(out.objective) else float("inf")
                records.append({
                    "scene": scene,
                    "sigma_db": float(sigma),
                    "strategy": strategy,
                    "converged": bool(out.converged),
                    "position_error_m": err,
                    "crlb_rmse_m": crlb_rmse_m,
                    "error_over_crlb": float(err / crlb_rmse_m) if np.isfinite(err) and np.isfinite(crlb_rmse_m) and crlb_rmse_m > 0 else float("nan"),
                    "crlb_condition_number": crlb_condition,
                    "winner_objective": float(out.objective),
                    "independent_reference_objective": float(reference.objective),
                    "best_known_objective": float(best_known),
                    "objective_regret": float(regret),
                    "objective_tolerance": float(tol),
                    "success_best_known": bool(out.converged and out.objective <= best_known + tol),
                    "selection_objective_evals": int(out.selection_objective_evals),
                    "local_solves": int(out.local_solves),
                    "local_objective_evals": int(out.local_objective_evals),
                    "local_gradient_evals": int(out.local_gradient_evals),
                    "selection_wall_s": float(out.selection_wall_s),
                    "local_wall_s": float(out.local_wall_s),
                    "kmeans_silhouette": out.silhouette,
                    "target_e_m": float(target[0]),
                    "target_n_m": float(target[1]),
                    "estimate_e_m": float(out.position[0]) if out.converged else float("nan"),
                    "estimate_n_m": float(out.position[1]) if out.converged else float("nan"),
                    "estimate_inside_roi": bool(MODE1_GEO.contains(out.position)) if out.converged else False,
                    "boundary_hit": bool(out.boundary_hit),
                    "bound_violation_m": float(out.bound_violation_m),
                    "anchor_seed": anchor_seed,
                    "target_seed": target_seed,
                    "noise_seed": noise_seed,
                    "candidate_seed": candidate_seed,
                })

    summary = _summary(records, strategies)
    paired = _paired(records, strategies)
    meta = {
        "provenance": provenance(ROOT),
        **asdict(config),
        "scope": "Mode 1 presentation: single-source RSS, known P0 and beta",
        "geo": asdict(MODE1_GEO),
        "enu_bounds_m": {
            "east_min": float(MODE1_GEO.lower_bounds[0]),
            "east_max": float(MODE1_GEO.upper_bounds[0]),
            "north_min": float(MODE1_GEO.lower_bounds[1]),
            "north_max": float(MODE1_GEO.upper_bounds[1]),
        },
        "candidate_sampling": "2-D SciPy LatinHypercube scaled from the unit square to the exact ENU ROI bounds; generated candidates are validated to stay inside the ROI",
        "bounds_handling": "all IPOPT starts are clipped to the configured ROI; returned solutions are checked for numerical bound violation and boundary hits are recorded",
        "anchor_randomization": "fresh random anchor geometry for every scene; shared across all methods and noise levels within that scene",
        "noise_pairing": "one standard-normal noise vector per scene, scaled by each sigma so the noise sweep is paired",
        "position_bounded": True,
        "headline_strategies": list(HEADLINE_STRATEGIES),
        "strategies": list(strategies),
        "measurement": asdict(RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0)),
        "crlb_note": "regular unbiased covariance benchmark at truth, not an inequality-constrained RMSE floor or pure efficiency",
        "hu_note": "legacy key hu_two_step includes ROI projection; corrected large-scale runner separates raw and projected estimators",
        "geometry_neighborhood_note": "experimental: best screened point plus +/- displacement along weakest local RSS Fisher-information direction; no ground-truth use",
        "reference_note": "independent high-budget reference recorded separately; empirical best-known is the minimum objective observed across the reference and tested methods, not a global-optimality proof",
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), **_git_metadata()},
        "elapsed_seconds": time.perf_counter() - started,
    }
    return {
        "meta": meta,
        "summary": summary,
        "paired_vs_top3": paired,
        "scenes": scene_rows,
        "anchors": anchor_rows,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="12 random scenes, reference budget 8")
    ap.add_argument("--scenes", type=int, default=None, help="override number of random scenes")
    ap.add_argument("--seed", type=int, default=84_200, help="base seed; change it for a fresh reproducible batch")
    ap.add_argument("--fresh-seed", action="store_true", help="draw a fresh OS-random base seed and record it in the output metadata")
    ap.add_argument("--include-hu", action="store_true", help="append Hu two-step as an external non-IPOPT baseline")
    ap.add_argument("--noise-db", type=float, nargs="+", default=(2.0, 4.0, 6.0, 8.0), help="paired RSS noise levels")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "mode1_presentation")
    args = ap.parse_args()

    n_scenes = args.scenes if args.scenes is not None else (12 if args.quick else 100)
    ref_budget = 8 if args.quick else 20
    seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0]) if args.fresh_seed else int(args.seed)
    if args.fresh_seed:
        print(f"Fresh reproducible batch seed: {seed}")
    config = StudyConfig(
        n_scenes=n_scenes,
        reference_solve_budget=ref_budget,
        noise_levels_db=tuple(float(x) for x in args.noise_db),
        seed=seed,
        include_hu=bool(args.include_hu),
    )
    result = run(config)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "mode1_presentation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_csv(out / "mode1_summary.csv", result["summary"])
    _write_csv(out / "mode1_paired.csv", result["paired_vs_top3"])
    _write_csv(out / "mode1_records.csv", result["records"])
    _write_csv(out / "mode1_scenes.csv", result["scenes"])
    _write_csv(out / "mode1_anchor_layouts.csv", result["anchors"])
    _write_plot(out / "mode1_rmse_vs_noise.png", result["summary"], _strategy_names(config))
    _write_markdown(out / "mode1_presentation_summary.md", result["meta"], result["summary"], _strategy_names(config))

    print(json.dumps({"meta": result["meta"], "summary": result["summary"], "paired_vs_top3": result["paired_vs_top3"]}, indent=2))
    print(f"Wrote presentation-ready Mode 1 results to {out}")


if __name__ == "__main__":
    main()
