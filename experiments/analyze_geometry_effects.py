"""Exploratory anchor-geometry diagnostic for the focused RSS start study.

This script does **not** rerun localization.  It consumes an existing
``start_method_comparison.json``, regenerates the exact anchor/target geometry from
its recorded seed, and asks a narrower question:

    Are the rare K-means wins/losses concentrated in particular anchor geometries?

For each geometry it records target-anchor distance summaries, anchor separation,
a bearing-balance diagnostic, the existing ``gdop_proxy``, and the analytical Mode-1
RSS CRLB.  It then aggregates paired objective outcomes against ``top3`` over the
noise realizations belonging to that geometry.

The association table is deliberately labeled exploratory: with the default 18
geometries and very sparse non-ties it is a diagnostic, not an inferential claim.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anchors import anchor_geometry_summary, generate_anchors, generate_target
from src.crlb import SingularFIMError, rssi_crlb
from src.geometry import DEFAULT_GEO


CLUSTER_STRATEGIES = ("prescreen_kmeans3", "prescreen_kmeans_mean3")
LEGACY_MEAN_STRATEGY = "prescreen_kmeans_centroid3"
GEOMETRY_METRICS = (
    "min_dist_m",
    "max_dist_m",
    "mean_dist_m",
    "mean_pairwise_sep_m",
    "gdop_proxy",
    "bearing_resultant",
    "max_bearing_gap_deg",
    "rssi_crlb_rmse_m",
    "rssi_fim_condition_number",
    "crlb_axis_ratio",
)


def _seed(base: int, *parts: int) -> int:
    """Reproduce the SeedSequence convention used by the headline experiment."""
    ss = np.random.SeedSequence([int(base), *(int(p) for p in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _bearing_geometry(anchors: np.ndarray, target: np.ndarray) -> dict[str, float | bool]:
    """Directional balance of anchors around the target using only NumPy.

    ``bearing_resultant`` is the norm of the mean unit bearing vector: zero is
    perfectly balanced around the target, while values near one mean anchors lie
    mostly on one side.

    ``max_bearing_gap_deg`` is the largest empty angular sector around the target.
    A value <= 180 degrees is equivalent (up to degenerate boundary cases) to the
    target lying inside the anchors' convex hull.
    """
    vec = np.asarray(anchors, dtype=float) - np.asarray(target, dtype=float)[None, :]
    dist = np.linalg.norm(vec, axis=1)
    if np.any(dist <= 0.0):
        return {
            "bearing_resultant": float("nan"),
            "max_bearing_gap_deg": float("nan"),
            "target_inside_anchor_hull_proxy": False,
        }

    unit = vec / dist[:, None]
    resultant = float(np.linalg.norm(unit.mean(axis=0)))
    angles = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2.0 * np.pi)
    angles.sort()
    wrapped = np.r_[angles, angles[0] + 2.0 * np.pi]
    max_gap = float(np.max(np.diff(wrapped)))
    max_gap_deg = float(np.rad2deg(max_gap))
    return {
        "bearing_resultant": resultant,
        "max_bearing_gap_deg": max_gap_deg,
        "target_inside_anchor_hull_proxy": bool(max_gap <= np.pi + 1e-12),
    }


def _pair_label(base: dict, other: dict) -> str:
    """Classify other-vs-top3 using the same objective tolerance as the main study."""
    d_obj = float(other["winner_objective"]) - float(base["winner_objective"])
    tol = max(float(other["objective_tolerance"]), float(base["objective_tolerance"]))
    if d_obj < -tol:
        return "win"
    if d_obj > tol:
        return "loss"
    return "tie"


def _aggregate_strategy(records: list[dict], strategy: str) -> dict[str, float | int]:
    by_trial: dict[int, dict[str, dict]] = {}
    for row in records:
        by_trial.setdefault(int(row["trial"]), {})[str(row["strategy"])] = row

    wins = ties = losses = 0
    d_obj: list[float] = []
    d_err: list[float] = []
    hit: list[float] = []
    for trial in sorted(by_trial):
        group = by_trial[trial]
        if "top3" not in group or strategy not in group:
            continue
        base, other = group["top3"], group[strategy]
        label = _pair_label(base, other)
        wins += int(label == "win")
        ties += int(label == "tie")
        losses += int(label == "loss")
        d_obj.append(float(other["winner_objective"]) - float(base["winner_objective"]))
        d_err.append(float(other["position_error_m"]) - float(base["position_error_m"]))
        hit.append(float(bool(other["success_best_known"])))

    n = wins + ties + losses
    return {
        "n_pairs": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": wins / n if n else float("nan"),
        "tie_rate": ties / n if n else float("nan"),
        "loss_rate": losses / n if n else float("nan"),
        "non_tie_rate": (wins + losses) / n if n else float("nan"),
        "mean_objective_delta": float(np.mean(d_obj)) if d_obj else float("nan"),
        "median_error_delta_m": float(np.median(d_err)) if d_err else float("nan"),
        "best_known_hit_rate": float(np.mean(hit)) if hit else float("nan"),
    }


def build_geometry_rows(result: dict) -> list[dict]:
    meta = result["meta"]
    measurement = meta["measurement"]
    n_geometries = int(meta["n_geometries"])
    seed = int(meta["seed"])
    n_anchors = int(meta["n_anchors"])
    min_sep = float(meta["anchor_min_separation_m"])

    records_by_geometry: dict[int, list[dict]] = {}
    for record in result["records"]:
        records_by_geometry.setdefault(int(record["geometry"]), []).append(record)

    rows: list[dict] = []
    for g in range(n_geometries):
        anchors = generate_anchors(
            n_anchors,
            DEFAULT_GEO,
            seed=_seed(seed, 10, g),
            min_separation_m=min_sep,
        )
        target = generate_target(DEFAULT_GEO, seed=_seed(seed, 11, g), margin_frac=0.1)

        row: dict[str, float | int | bool | str] = {
            "geometry": g,
            "target_e_m": float(target[0]),
            "target_n_m": float(target[1]),
        }
        row.update(anchor_geometry_summary(anchors, target))
        row.update(_bearing_geometry(anchors, target))

        try:
            crlb = rssi_crlb(
                target,
                anchors,
                sigma_db=float(measurement["sigma_db"]),
                beta=float(measurement["beta"]),
                joint_p0_beta=False,
                d0_m=float(measurement.get("d0_m", 1.0)),
            )
            major, minor, _ = crlb.error_ellipse()
            row.update({
                "rssi_crlb_rmse_m": float(crlb.rmse_bound_m),
                "rssi_fim_condition_number": float(crlb.condition_number),
                "crlb_axis_ratio": float(major / minor) if minor > 0.0 else float("inf"),
            })
        except SingularFIMError:
            row.update({
                "rssi_crlb_rmse_m": float("inf"),
                "rssi_fim_condition_number": float("inf"),
                "crlb_axis_ratio": float("inf"),
            })

        grec = records_by_geometry.get(g, [])
        available = {str(r["strategy"]) for r in grec}
        for strategy in CLUSTER_STRATEGIES:
            actual = strategy
            if strategy == "prescreen_kmeans_mean3" and strategy not in available and LEGACY_MEAN_STRATEGY in available:
                actual = LEGACY_MEAN_STRATEGY
            prefix = "kmeans_member" if strategy == "prescreen_kmeans3" else "kmeans_mean"
            agg = _aggregate_strategy(grec, actual)
            for key, value in agg.items():
                row[f"{prefix}_{key}"] = value
        rows.append(row)
    return rows


def _spearman_rows(geometry_rows: list[dict]) -> list[dict]:
    """Exploratory rank associations; sparse outcomes make p-values descriptive only."""
    out: list[dict] = []
    outcomes = (
        ("kmeans_member_non_tie_rate", "K-means best-member non-tie rate"),
        ("kmeans_member_loss_rate", "K-means best-member loss rate"),
        ("kmeans_mean_non_tie_rate", "K-means arithmetic-mean non-tie rate"),
        ("kmeans_mean_loss_rate", "K-means arithmetic-mean loss rate"),
    )
    for outcome_key, outcome_label in outcomes:
        y = np.asarray([float(r[outcome_key]) for r in geometry_rows], dtype=float)
        for metric in GEOMETRY_METRICS:
            x = np.asarray([float(r[metric]) for r in geometry_rows], dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            if finite.sum() < 3 or np.unique(x[finite]).size < 2 or np.unique(y[finite]).size < 2:
                rho = pvalue = float("nan")
            else:
                stat = spearmanr(x[finite], y[finite])
                rho, pvalue = float(stat.statistic), float(stat.pvalue)
            out.append({
                "outcome": outcome_label,
                "outcome_key": outcome_key,
                "geometry_metric": metric,
                "n_geometries": int(finite.sum()),
                "spearman_rho": rho,
                "p_value_exploratory": pvalue,
                "q_value_bh_all_associations": float("nan"),
            })

    # There are many exploratory correlations (four outcomes x ten metrics).  Add a
    # Benjamini-Hochberg FDR adjustment across all finite tests so a small raw p-value
    # is not accidentally presented as confirmatory evidence after metric shopping.
    finite_idx = [i for i, row in enumerate(out) if np.isfinite(float(row["p_value_exploratory"]))]
    if finite_idx:
        pvals = np.asarray([float(out[i]["p_value_exploratory"]) for i in finite_idx])
        order = np.argsort(pvals)
        ranked = pvals[order] * len(pvals) / np.arange(1, len(pvals) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qvals = np.empty_like(ranked)
        qvals[order] = np.minimum(ranked, 1.0)
        for local_i, row_i in enumerate(finite_idx):
            out[row_i]["q_value_bh_all_associations"] = float(qvals[local_i])
    return out


def _group_contrasts(geometry_rows: list[dict]) -> list[dict]:
    """Compare geometry metrics for all-tie vs any-non-tie geometries descriptively."""
    out: list[dict] = []
    for prefix, label in (
        ("kmeans_member", "K-means best member"),
        ("kmeans_mean", "K-means arithmetic means"),
    ):
        non_tie = [r for r in geometry_rows if float(r[f"{prefix}_non_tie_rate"]) > 0.0]
        all_tie = [r for r in geometry_rows if float(r[f"{prefix}_non_tie_rate"]) == 0.0]
        for metric in GEOMETRY_METRICS:
            a = np.asarray([float(r[metric]) for r in non_tie], dtype=float)
            b = np.asarray([float(r[metric]) for r in all_tie], dtype=float)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            out.append({
                "strategy": label,
                "geometry_metric": metric,
                "n_any_non_tie": int(len(a)),
                "n_all_tie": int(len(b)),
                "mean_any_non_tie": float(np.mean(a)) if len(a) else float("nan"),
                "mean_all_tie": float(np.mean(b)) if len(b) else float("nan"),
                "median_any_non_tie": float(np.median(a)) if len(a) else float("nan"),
                "median_all_tie": float(np.median(b)) if len(b) else float("nan"),
            })
    return out


def _headline(geometry_rows: list[dict], associations: list[dict]) -> dict:
    def rare(prefix: str) -> list[int]:
        return [int(r["geometry"]) for r in geometry_rows if float(r[f"{prefix}_non_tie_rate"]) > 0.0]

    ranked = [
        r for r in associations
        if r["outcome_key"] in {"kmeans_member_non_tie_rate", "kmeans_mean_non_tie_rate"}
        and np.isfinite(float(r["spearman_rho"]))
    ]
    ranked.sort(key=lambda r: abs(float(r["spearman_rho"])), reverse=True)
    return {
        "n_geometries": len(geometry_rows),
        "kmeans_member_any_non_tie_geometries": rare("kmeans_member"),
        "kmeans_mean_any_non_tie_geometries": rare("kmeans_mean"),
        "strongest_exploratory_associations_by_abs_rho": ranked[:8],
        "guardrail": (
            f"Exploratory geometry diagnostic only. This analysis has {len(geometry_rows)} geometries "
            "and sparse non-ties, so these associations do not establish causality or a "
            "validated geometry-aware policy."
        ),
    }


def analyze(result: dict) -> dict:
    geometry_rows = build_geometry_rows(result)
    associations = _spearman_rows(geometry_rows)
    contrasts = _group_contrasts(geometry_rows)
    return {
        "source_meta": result["meta"],
        "headline": _headline(geometry_rows, associations),
        "geometry_rows": geometry_rows,
        "spearman_associations": associations,
        "group_contrasts": contrasts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "start_method_comparison.json",
        help="existing full/quick result JSON; localization is not rerun",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    result = json.loads(args.input.read_text(encoding="utf-8"))
    diagnostic = analyze(result)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "geometry_effects.json").write_text(
        json.dumps(diagnostic, indent=2), encoding="utf-8"
    )
    _write_csv(args.out_dir / "geometry_diagnostics.csv", diagnostic["geometry_rows"])
    _write_csv(args.out_dir / "geometry_associations.csv", diagnostic["spearman_associations"])
    _write_csv(args.out_dir / "geometry_group_contrasts.csv", diagnostic["group_contrasts"])

    print(json.dumps(diagnostic["headline"], indent=2))
    print(f"Wrote geometry diagnostics to {args.out_dir}")


if __name__ == "__main__":
    main()
