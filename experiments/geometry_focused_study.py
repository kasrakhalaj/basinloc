"""Fresh-geometry follow-up for the clustering question.

This is intentionally narrower than the headline study:

* 100 independently generated anchor/target geometries,
* 100 stochastic trials per geometry (fresh RSS noise and a fresh LHS candidate cloud),
* only three equal-budget multistart policies:
  ``top3``, ``prescreen_kmeans3``, and ``prescreen_kmeans_centroid3``.

The seed is deliberately different from the headline 18-geometry experiment so the
100 geometries are a fresh sample relative to both the headline study and the earlier
20-geometry pilot, rather than reusing those layouts.  The
primary diagnostic of interest is the association between ``max_dist_m``
(target-to-farthest-anchor distance) and the K-means non-tie rate versus Top-3.
Each trial redraws both RSS noise and the 50-point Latin-hypercube candidate cloud; this
estimates the policy difference probability over the experiment's full stochastic
mechanism, not over measurement noise alone.  The independent sample size for geometry
inference is therefore 100, while the 100 trials per geometry stabilize each geometry's
non-tie-rate estimate.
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
FRESH_GEOMETRY_SEED = 284_101
DEFAULT_N_GEOMETRIES = 100
DEFAULT_N_TRIALS = 100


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
        default=ROOT / "results" / "geometry_focus_100x100",
    )
    ap.add_argument("--n-geometries", type=int, default=DEFAULT_N_GEOMETRIES)
    ap.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS)
    args = ap.parse_args()

    config = StudyConfig(
        n_geometries=args.n_geometries,
        n_trials=args.n_trials,
        reference_solve_budget=30,
        seed=FRESH_GEOMETRY_SEED,
    )
    n_datasets = config.n_geometries * config.n_trials
    local_solves_per_dataset = config.reference_solve_budget + 3 * len(STRATEGIES)
    print(
        f"Focused geometry replication: {config.n_geometries} geometries x "
        f"{config.n_trials} stochastic trials = {n_datasets} datasets; "
        f"about {n_datasets * local_solves_per_dataset:,} IPOPT solves including "
        "the high-budget reference."
    )
    result = run(config, strategies=STRATEGIES)
    result["meta"]["study_variant"] = "100x100 fresh-geometry replication"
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
