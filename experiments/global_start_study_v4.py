"""Global-start study V4: decision-space clustering as a *diversity add-on*.

V3 established that objective prescreening is useful, but plain spatial K-means does
not beat simply taking the lowest-cost candidates.  V4 tests a narrower, falsifiable
hypothesis without changing the localization solver:

    In Mode 2, clustering should see the full profiled decision state (x, y, P0, beta),
    not only (x, y), and clustering is most defensible as the *third diverse start*
    after preserving the two strongest top-cost starts.

The first benchmark reuses the committed V3 datasets and V3 best-known objectives.
That makes the comparison paired and cheap: no 30-solve reference probe is repeated.
If V4 looks promising, it must later be confirmed on fresh geometry/noise seeds.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import global_start_study_v2 as v2
from experiments import global_start_study_v3 as v3
from src.candidates import CandidateSet, generate_candidates, prescreen
from src.geometry import DEFAULT_GEO
from src.profiling import profile_nuisance_at_position
from src.propagation import MeasurementConfig, RssiParams, simulate_rssi_measurements
from src.solver import SolverConfig


STRATEGIES = (
    "top_profiled_cost",
    "xy_kmeans_best_member",
    "theta_kmeans_best_member",
    "top2_xy_diverse",
    "top2_theta_diverse",
)
BUDGETS = (1, 2, 3)


@dataclass(frozen=True)
class FeatureClusters:
    labels: np.ndarray
    centroids: np.ndarray
    k: int
    silhouette: float | None

    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.k)


def _kmeans_nd(
    features: np.ndarray,
    k: int,
    seed: int,
    n_init: int = 20,
) -> FeatureClusters:
    """Small NumPy K-means++ implementation that accepts any feature dimension."""
    x = np.atleast_2d(np.asarray(features, dtype=float))
    if len(x) == 0:
        raise ValueError("cannot cluster an empty feature matrix")
    if not np.all(np.isfinite(x)):
        raise ValueError("clustering features must be finite")
    k = max(1, min(int(k), len(x)))
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray] | None = None

    for _ in range(n_init):
        centers = [x[rng.integers(len(x))]]
        while len(centers) < k:
            d2 = np.min(
                np.sum((x[:, None, :] - np.asarray(centers)[None, :, :]) ** 2, axis=2),
                axis=1,
            )
            total = float(np.sum(d2))
            idx = rng.choice(len(x), p=d2 / total) if total > 0 else rng.integers(len(x))
            centers.append(x[int(idx)])
        c = np.asarray(centers, dtype=float)
        for _ in range(100):
            labels = np.argmin(
                np.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=2), axis=1
            )
            updated = np.asarray([
                np.mean(x[labels == cid], axis=0) if np.any(labels == cid) else c[cid]
                for cid in range(k)
            ])
            if np.allclose(updated, c, rtol=0.0, atol=1e-10):
                c = updated
                break
            c = updated
        inertia = float(np.sum((x - c[labels]) ** 2))
        if best is None or inertia < best[0]:
            best = inertia, labels.copy(), c.copy()

    assert best is not None
    labels, centroids = best[1], best[2]
    silhouette = _silhouette(x, labels, k) if 2 <= k < len(x) else None
    return FeatureClusters(labels=labels.astype(int), centroids=centroids, k=k, silhouette=silhouette)


def _silhouette(features: np.ndarray, labels: np.ndarray, k: int) -> float:
    x = np.asarray(features, dtype=float)
    dist = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    scores = np.zeros(len(x), dtype=float)
    for i, cid in enumerate(labels):
        own = labels == cid
        if int(np.sum(own)) <= 1:
            continue
        a = float(np.sum(dist[i, own]) / (np.sum(own) - 1))
        other_means = [float(np.mean(dist[i, labels == c])) for c in range(k) if c != cid]
        b = min(other_means)
        denom = max(a, b)
        scores[i] = (b - a) / denom if denom else 0.0
    return float(np.mean(scores))


def _normalize_xy(points: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(np.asarray(points, dtype=float))
    lo = np.asarray(DEFAULT_GEO.lower_bounds, dtype=float)
    hi = np.asarray(DEFAULT_GEO.upper_bounds, dtype=float)
    return (p - lo) / np.maximum(hi - lo, 1e-12)


def _profiled_theta_features(
    cand: CandidateSet,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
) -> tuple[np.ndarray, int, float]:
    """Return scaled survivor decision states and the *extra* profiling work.

    Mode 1 has only (x,y), so its feature matrix is just normalized position and costs
    no extra profiles.  Mode 2 re-profiles the 30 survivors to recover the conditional
    (P0,beta) values that current CandidateSet does not cache.  Those calls are
    explicitly reported as cacheable overhead: prescreen already solved the same small
    conditional problems to obtain the candidate costs.
    """
    xy = _normalize_xy(cand.survivors)
    if not cfg.estimates_nuisance:
        return xy, 0, 0.0

    started = time.perf_counter()
    thetas: list[np.ndarray] = []
    for p, expected_cost in zip(cand.survivors, cand.survivor_costs):
        prof = profile_nuisance_at_position(p, z, anchors, cfg, meas)
        tol = 1e-8 * (1.0 + abs(float(expected_cost)))
        if abs(float(prof.objective) - float(expected_cost)) > tol:
            raise RuntimeError("re-profiled survivor cost disagrees with prescreen cost")
        thetas.append(np.asarray(prof.theta, dtype=float))
    wall = time.perf_counter() - started
    theta = np.asarray(thetas, dtype=float)

    # Position is normalized by the geographic box. Nuisance is normalized by the
    # configured physical bounds so metres, dBm and beta are comparable in K-means.
    if theta.shape[1] != 4:
        raise ValueError(f"Mode 2 theta features must be 4-D, got {theta.shape}")
    lb, ub = cfg.bounds()
    nuisance_span = np.maximum(ub[2:4] - lb[2:4], 1e-12)
    nuisance = (theta[:, 2:4] - lb[2:4]) / nuisance_span
    return np.column_stack([xy, nuisance]), len(theta), wall


def _best_member_indices(cand: CandidateSet, clusters: FeatureClusters) -> np.ndarray:
    chosen: list[int] = []
    for cid in range(clusters.k):
        members = np.flatnonzero(clusters.labels == cid)
        if not len(members):
            raise RuntimeError(f"empty cluster {cid}")
        costs = cand.survivor_costs[members]
        chosen.append(int(members[int(np.argmin(costs))]))
    chosen_arr = np.asarray(chosen, dtype=int)
    order = np.argsort(cand.survivor_costs[chosen_arr], kind="stable")
    return chosen_arr[order]


def _unique_local_indices(preferred: Iterable[int], n_survivors: int, n: int = 3) -> np.ndarray:
    out: list[int] = []
    for idx in [*preferred, *range(n_survivors)]:
        i = int(idx)
        if i not in out:
            out.append(i)
        if len(out) == n:
            return np.asarray(out, dtype=int)
    raise RuntimeError(f"could not construct {n} distinct survivor starts")


def _standalone_cluster_indices(cand: CandidateSet, clusters: FeatureClusters) -> np.ndarray:
    reps = _best_member_indices(cand, clusters)
    return _unique_local_indices(reps, len(cand.survivors), n=3)


def _top2_plus_diverse_indices(cand: CandidateSet, clusters: FeatureClusters) -> np.ndarray:
    """Keep top-1/top-2 exactly, then use clustering only to diversify start 3."""
    if len(cand.survivors) < 3:
        raise ValueError("need at least three survivors")
    top = [0, 1]
    represented = {int(clusters.labels[i]) for i in top}
    reps = _best_member_indices(cand, clusters)

    # Prefer the lowest-cost representative from a cluster not already represented by
    # the two top-cost points. This is the only place clustering changes the baseline.
    diverse = [int(i) for i in reps if int(clusters.labels[int(i)]) not in represented]
    preferred = [*top, *diverse, *reps]
    return _unique_local_indices(preferred, len(cand.survivors), n=3)


def _solve_strategy(
    positions: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas: MeasurementConfig,
):
    return v2._solve_positions(positions, z, anchors, cfg, meas)


def _record_prefix(
    *,
    geometry: int,
    trial: int,
    mode: int,
    strategy: str,
    budget: int,
    results,
    v3_reference: float,
    target: np.ndarray,
    optimization_regime: str,
    selection_objective_evals: int,
    selection_profile_calls: int,
    cacheable_extra_profile_calls: int,
    selection_wall_s: float,
    silhouette: float | None,
) -> dict:
    prefix = results[:budget]
    winner = v2._best(prefix)
    tol = v3._objective_tolerance(v3_reference)
    winner_obj = float(winner.objective) if winner is not None else None
    raw_diff = winner_obj - v3_reference if winner_obj is not None else None
    regret = max(0.0, raw_diff) if raw_diff is not None else None
    local_obj = int(sum(max(0, r.n_objective_evals) for r in prefix))
    local_iter = int(sum(max(0, r.n_iter) for r in prefix))
    local_wall = float(sum(r.runtime_s for r in prefix))
    local_profiles = budget if mode == 2 else 0
    return {
        "geometry": geometry,
        "trial": trial,
        "mode": mode,
        "strategy": strategy,
        "budget": budget,
        "optimization_regime": optimization_regime,
        "success_vs_v3_best_known": bool(winner_obj is not None and winner_obj <= v3_reference + tol),
        "beats_v3_best_known": bool(winner_obj is not None and winner_obj < v3_reference - tol),
        "winner_objective": winner_obj,
        "v3_best_known_objective": float(v3_reference),
        "objective_regret_vs_v3": regret,
        "position_error_m": (
            float(np.linalg.norm(winner.position - target)) if winner is not None else None
        ),
        "selection_objective_evals": int(selection_objective_evals),
        "selection_profiling_calls": int(selection_profile_calls),
        "cacheable_extra_profile_calls": int(cacheable_extra_profile_calls),
        "local_start_profiling_calls": int(local_profiles),
        "total_profiling_calls": int(selection_profile_calls + local_profiles),
        "local_objective_evals": local_obj,
        "total_counted_objective_evals": int(selection_objective_evals + local_obj),
        "ipopt_iterations": local_iter,
        "selection_wall_s": float(selection_wall_s),
        "local_solver_runtime_s": local_wall,
        "total_strategy_wall_s": float(selection_wall_s + local_wall),
        "converged_solves": int(sum(bool(r.converged) for r in prefix)),
        "silhouette": silhouette,
    }


def _summary(records: list[dict]) -> list[dict]:
    out: list[dict] = []
    subsets = {
        "all": lambda r: True,
        "basin_multi": lambda r: str(r["optimization_regime"]).startswith("multi_"),
        "basin_multi_best_rare": lambda r: r["optimization_regime"] == "multi_best_rare",
    }
    for mode in sorted({int(r["mode"]) for r in records}):
        for budget in BUDGETS:
            for strategy in STRATEGIES:
                base = [r for r in records if r["mode"] == mode and r["budget"] == budget and r["strategy"] == strategy]
                for subset, match in subsets.items():
                    rows = [r for r in base if match(r)]
                    if not rows:
                        continue
                    regrets = np.asarray([r["objective_regret_vs_v3"] for r in rows if r["objective_regret_vs_v3"] is not None], dtype=float)
                    out.append({
                        "mode": mode,
                        "budget": budget,
                        "strategy": strategy,
                        "subset": subset,
                        "n": len(rows),
                        "n_geometries": len({int(r["geometry"]) for r in rows}),
                        "success_rate": float(np.mean([float(r["success_vs_v3_best_known"]) for r in rows])),
                        "beats_v3_count": int(sum(bool(r["beats_v3_best_known"]) for r in rows)),
                        "median_regret": float(np.median(regrets)) if len(regrets) else None,
                        "p90_regret": float(np.percentile(regrets, 90)) if len(regrets) else None,
                        "mean_total_evals": float(np.mean([r["total_counted_objective_evals"] for r in rows])),
                        "mean_total_profiles": float(np.mean([r["total_profiling_calls"] for r in rows])),
                        "mean_wall_s": float(np.mean([r["total_strategy_wall_s"] for r in rows])),
                    })
    return out


def _top2_rescue(records: list[dict]) -> list[dict]:
    out: list[dict] = []
    for mode in sorted({int(r["mode"]) for r in records}):
        base = {
            (r["geometry"], r["trial"]): r
            for r in records
            if r["mode"] == mode and r["strategy"] == "top_profiled_cost" and r["budget"] == 2
        }
        failed = {k: r for k, r in base.items() if not r["success_vs_v3_best_known"]}
        for strategy in ("top_profiled_cost", "top2_xy_diverse", "top2_theta_diverse"):
            rows = {
                (r["geometry"], r["trial"]): r
                for r in records
                if r["mode"] == mode and r["strategy"] == strategy and r["budget"] == 3
            }
            frows = [rows[k] for k in failed if k in rows]
            out.append({
                "mode": mode,
                "strategy_budget3": strategy,
                "top2_failures": len(failed),
                "rescued": int(sum(bool(r["success_vs_v3_best_known"]) for r in frows)),
                "rescue_rate": float(np.mean([float(r["success_vs_v3_best_known"]) for r in frows])) if frows else None,
            })
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _report(meta: dict, summaries: list[dict], rescue: list[dict]) -> str:
    lines = [
        "# Global-start V4: decision-space clustering benchmark",
        "",
        "V4 reuses the fixed V3 benchmark/reference. It tests whether clustering adds value as",
        "a *diversity add-on* rather than replacing the strongest top-cost starts.",
        "",
        "## Design",
        "",
        f"- benchmark: `{meta['v3_path']}`",
        f"- modes: {meta['modes']}",
        f"- datasets evaluated: {meta['n_datasets']}",
        "- candidate cloud/survivors: same deterministic V3 seeds",
        "- `theta_kmeans_best_member`: Mode 2 clusters scaled `(x,y,P0,beta)` profiled states",
        "- `top2_theta_diverse`: starts 1-2 are exactly Top-Cost; only start 3 is cluster-diverse",
        "- theta re-profiling overhead is reported and is cacheable in a production implementation",
        "",
        "## Overall success versus V3 best-known objective",
        "",
        "| Mode | Budget | Strategy | Success | P90 regret | evals | profiles |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in summaries:
        if r["subset"] != "all":
            continue
        p90 = "n/a" if r["p90_regret"] is None else f"{r['p90_regret']:.3g}"
        lines.append(
            f"| {r['mode']} | {r['budget']} | {r['strategy']} | {100*r['success_rate']:.1f}% | {p90} | {r['mean_total_evals']:.1f} | {r['mean_total_profiles']:.1f} |"
        )
    lines += [
        "",
        "## Conditional rescue of Top-Cost budget-2 failures",
        "",
        "This is the cleanest clustering test: all compared policies have already spent the same",
        "two Top-Cost solves; the question is what the third solve adds.",
        "",
        "| Mode | Third-start policy | Top2 failures | Rescued | Rescue rate |",
        "|---:|---|---:|---:|---:|",
    ]
    for r in rescue:
        rate = "n/a" if r["rescue_rate"] is None else f"{100*r['rescue_rate']:.1f}%"
        lines.append(f"| {r['mode']} | {r['strategy_budget3']} | {r['top2_failures']} | {r['rescued']} | {rate} |")
    lines += [
        "",
        "## Guardrails",
        "",
        "- This is a development benchmark on the same V3 datasets that motivated V4.",
        "- If a V4 policy wins here, confirm it on fresh geometry/noise seeds before making a paper claim.",
        "- A `beats_v3_best_known` event means the empirical V3 reference should be strengthened for that dataset.",
        "- If full-theta clustering does not beat the Top-Cost third start, do not tune K until it does so reproducibly.",
    ]
    return "\n".join(lines) + "\n"


def run(
    v3_path: Path,
    *,
    quick: bool = False,
    both_modes: bool = False,
    output_prefix: Path | None = None,
) -> dict:
    payload = json.loads(v3_path.read_text(encoding="utf-8"))
    meta3 = payload["meta"]
    candidate_count = int(meta3["candidate_count"])
    survivor_count = int(meta3["survivor_count"])
    cluster_k = int(meta3.get("cluster_k", 3))
    if cluster_k != 3:
        raise ValueError("V4 currently assumes V3 cluster_k=3")

    meas3 = meta3["measurement"]
    meas = MeasurementConfig(rssi=RssiParams(
        p0_dbm=float(meas3["p0_dbm"]),
        beta=float(meas3["beta"]),
        sigma_db=float(meas3["sigma_db"]),
        d0_m=float(meas3["d0_m"]),
    ))
    geometry_map = {int(g["geometry"]): g for g in payload["geometries"]}
    dataset_rows = [d for d in payload["datasets"] if not d.get("reference_failed")]
    modes = (1, 2) if both_modes else (2,)
    dataset_rows = [d for d in dataset_rows if int(d["mode"]) in modes]
    if quick:
        dataset_rows = [d for d in dataset_rows if int(d["geometry"]) < 6 and int(d["trial"]) < 3]

    records: list[dict] = []
    start_time = time.perf_counter()
    for i, d in enumerate(dataset_rows, 1):
        geometry = int(d["geometry"])
        trial = int(d["trial"])
        mode = int(d["mode"])
        g = geometry_map[geometry]
        anchors = np.asarray(g["anchors_m"], dtype=float)
        target = np.asarray(g["target_m"], dtype=float)
        noise_rng = np.random.default_rng(int(d["noise_seed"]))
        z = simulate_rssi_measurements(target, anchors, meas.rssi, noise_rng)
        points = generate_candidates(candidate_count, DEFAULT_GEO, seed=int(d["candidate_seed"]))
        cfg = SolverConfig(mode=mode, geo=DEFAULT_GEO, screening_nuisance="profiled")

        screen_started = time.perf_counter()
        cand = prescreen(z, anchors, cfg, meas, points=points, n_survivors=survivor_count)
        prescreen_wall = time.perf_counter() - screen_started
        if abs(float(cand.best_cost) - float(d["candidate_best_cost"])) > 1e-8 * (1 + abs(float(d["candidate_best_cost"]))):
            raise RuntimeError(f"V4 failed to reproduce V3 candidate costs for geometry={geometry}, trial={trial}, mode={mode}")

        xy_features = _normalize_xy(cand.survivors)
        xy_started = time.perf_counter()
        xy_clusters = _kmeans_nd(xy_features, 3, seed=v2._derived_seed(int(d["dataset_seed"]), 4, mode, 201))
        xy_wall = time.perf_counter() - xy_started

        theta_features, extra_profiles, theta_profile_wall = _profiled_theta_features(cand, z, anchors, cfg, meas)
        theta_started = time.perf_counter()
        theta_clusters = _kmeans_nd(theta_features, 3, seed=v2._derived_seed(int(d["dataset_seed"]), 4, mode, 202))
        theta_wall = time.perf_counter() - theta_started

        selections = {
            "top_profiled_cost": np.array([0, 1, 2], dtype=int),
            "xy_kmeans_best_member": _standalone_cluster_indices(cand, xy_clusters),
            "theta_kmeans_best_member": _standalone_cluster_indices(cand, theta_clusters),
            "top2_xy_diverse": _top2_plus_diverse_indices(cand, xy_clusters),
            "top2_theta_diverse": _top2_plus_diverse_indices(cand, theta_clusters),
        }
        selection_meta = {
            "top_profiled_cost": (0, 0.0, None),
            "xy_kmeans_best_member": (0, xy_wall, xy_clusters.silhouette),
            "theta_kmeans_best_member": (extra_profiles, theta_profile_wall + theta_wall, theta_clusters.silhouette),
            "top2_xy_diverse": (0, xy_wall, xy_clusters.silhouette),
            "top2_theta_diverse": (extra_profiles, theta_profile_wall + theta_wall, theta_clusters.silhouette),
        }

        for strategy, idx in selections.items():
            positions = cand.survivors[idx]
            results, _ = _solve_strategy(positions, z, anchors, cfg, meas)
            extra, extra_wall, silhouette = selection_meta[strategy]
            for budget in BUDGETS:
                records.append(_record_prefix(
                    geometry=geometry,
                    trial=trial,
                    mode=mode,
                    strategy=strategy,
                    budget=budget,
                    results=results,
                    v3_reference=float(d["best_known_objective"]),
                    target=target,
                    optimization_regime=str(d["optimization_regime"]),
                    selection_objective_evals=candidate_count,
                    selection_profile_calls=(candidate_count if mode == 2 else 0) + extra,
                    cacheable_extra_profile_calls=extra,
                    selection_wall_s=prescreen_wall + extra_wall,
                    silhouette=silhouette,
                ))
        if i % 25 == 0 or i == len(dataset_rows):
            print(f"dataset {i}/{len(dataset_rows)}")

    summaries = _summary(records)
    rescue = _top2_rescue(records)
    out_meta = {
        "schema_version": 4,
        "design": "paired V3 benchmark; full-decision-state clustering and top2-preserving diversity",
        "v3_path": str(v3_path),
        "modes": list(modes),
        "quick": quick,
        "n_datasets": len(dataset_rows),
        "candidate_count": candidate_count,
        "survivor_count": survivor_count,
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "elapsed_seconds": time.perf_counter() - start_time,
    }
    result = {"meta": out_meta, "summaries": summaries, "top2_rescue": rescue, "records": records}

    prefix = output_prefix or v3_path.with_name("global_start_v4_results")
    json_path = prefix.with_suffix(".json")
    records_path = prefix.with_name(prefix.name + "_records.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    rescue_path = prefix.with_name(prefix.name + "_top2_rescue.csv")
    report_path = prefix.with_name(prefix.name + "_report.md")
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_csv(records_path, records)
    _write_csv(summary_path, summaries)
    _write_csv(rescue_path, rescue)
    report_path.write_text(_report(out_meta, summaries, rescue), encoding="utf-8")
    for p in (json_path, records_path, summary_path, rescue_path, report_path):
        print(f"Wrote {p}")

    for row in summaries:
        if row["subset"] == "all" and row["budget"] == 3:
            print(
                f"mode={row['mode']} budget=3 {row['strategy']:<26} "
                f"success={100*row['success_rate']:.1f}% p90_regret={row['p90_regret']:.3g}"
            )
    print("Top2-failure rescue:")
    for row in rescue:
        print(
            f"mode={row['mode']} {row['strategy_budget3']:<26} "
            f"{row['rescued']}/{row['top2_failures']} rescued"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v3-results",
        type=Path,
        default=ROOT / "experiments" / "global_start_v3_results.json",
        help="Committed full V3 JSON benchmark",
    )
    parser.add_argument("--quick", action="store_true", help="first 6 geometries x first 3 trials")
    parser.add_argument("--both-modes", action="store_true", help="also run Mode 1 control; default is Mode 2 only")
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args()
    run(args.v3_results, quick=args.quick, both_modes=args.both_modes, output_prefix=args.output_prefix)


if __name__ == "__main__":
    main()
