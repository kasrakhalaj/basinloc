"""Fresh-geometry follow-up for the clustering question.

This is intentionally narrower than the headline study:

* 20 independently generated anchor/target geometries,
* 100 RSS noise realizations per geometry,
* only three equal-budget multistart policies:
  ``top3``, ``prescreen_kmeans3``, and ``prescreen_kmeans_centroid3``.

The seed is deliberately different from the headline 18-geometry experiment so the
20 geometries are a fresh sample rather than mostly reusing the previous ones.
The primary diagnostic of interest is the association between ``max_dist_m``
(target-to-farthest-anchor distance) and the K-means non-tie rate versus Top-3.
With 20 geometries, the independent geometry sample is still modest; using 100 noise
realizations per geometry gives a much more stable estimate of each geometry's non-tie
rate, but it does not turn those 2,000 datasets into 2,000 independent geometries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.analyze_geometry_effects import analyze
from experiments.start_method_comparison import StudyConfig, _write_csv, run


STRATEGIES = ("top3", "prescreen_kmeans3", "prescreen_kmeans_centroid3")
FRESH_GEOMETRY_SEED = 184_101


def _primary_associations(diagnostic: dict) -> list[dict]:
    wanted = {
        ("kmeans_member_non_tie_rate", "max_dist_m"),
        ("kmeans_centroid_non_tie_rate", "max_dist_m"),
    }
    return [
        row for row in diagnostic["spearman_associations"]
        if (row["outcome_key"], row["geometry_metric"]) in wanted
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "geometry_focus",
    )
    args = ap.parse_args()

    config = StudyConfig(
        n_geometries=20,
        n_trials=100,
        reference_solve_budget=30,
        seed=FRESH_GEOMETRY_SEED,
    )
    result = run(config, strategies=STRATEGIES)
    result["meta"]["study_variant"] = "fresh-geometry focused replication"
    result["meta"]["primary_geometry_hypothesis"] = (
        "max_dist_m is associated with the probability that a K-means start policy "
        "is non-tied with objective-prescreen Top-3"
    )

    diagnostic = analyze(result)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    (out / "geometry_focus_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    _write_csv(out / "geometry_focus_summary.csv", result["summary"])
    _write_csv(out / "geometry_focus_paired.csv", result["paired_vs_top3"])
    _write_csv(out / "geometry_focus_records.csv", result["records"])

    (out / "geometry_effects.json").write_text(
        json.dumps(diagnostic, indent=2), encoding="utf-8"
    )
    _write_csv(out / "geometry_diagnostics.csv", diagnostic["geometry_rows"])
    _write_csv(out / "geometry_associations.csv", diagnostic["spearman_associations"])
    _write_csv(out / "geometry_group_contrasts.csv", diagnostic["group_contrasts"])

    print(json.dumps({
        "design": {
            "n_geometries": config.n_geometries,
            "n_trials": config.n_trials,
            "strategies": list(STRATEGIES),
            "seed": config.seed,
        },
        "summary": result["summary"],
        "paired_vs_top3": result["paired_vs_top3"],
        "primary_max_dist_associations": _primary_associations(diagnostic),
        "geometry_headline": diagnostic["headline"],
    }, indent=2))
    print(f"Wrote focused geometry study to {out}")


if __name__ == "__main__":
    main()
