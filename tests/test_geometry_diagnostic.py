import numpy as np

from experiments.analyze_geometry_effects import (
    _aggregate_strategy,
    _bearing_geometry,
    _pair_label,
)


def test_bearing_geometry_balanced_square():
    anchors = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    out = _bearing_geometry(anchors, np.zeros(2))
    assert out["bearing_resultant"] < 1e-12
    np.testing.assert_allclose(out["max_bearing_gap_deg"], 90.0, atol=1e-12)
    assert out["target_inside_anchor_hull_proxy"] is True


def test_pair_label_uses_attained_objective_and_tolerance():
    base = {"winner_objective": 10.0, "objective_tolerance": 1e-3}
    assert _pair_label(base, {"winner_objective": 9.0, "objective_tolerance": 1e-3}) == "win"
    assert _pair_label(base, {"winner_objective": 10.0005, "objective_tolerance": 1e-3}) == "tie"
    assert _pair_label(base, {"winner_objective": 11.0, "objective_tolerance": 1e-3}) == "loss"


def test_aggregate_strategy_counts_trials_and_deltas():
    def row(trial, strategy, objective, error, hit=True):
        return {
            "trial": trial,
            "strategy": strategy,
            "winner_objective": objective,
            "objective_tolerance": 1e-6,
            "position_error_m": error,
            "success_best_known": hit,
        }

    records = [
        row(0, "top3", 10.0, 2.0),
        row(0, "prescreen_kmeans3", 9.0, 3.0),
        row(1, "top3", 10.0, 4.0),
        row(1, "prescreen_kmeans3", 10.0, 4.0),
        row(2, "top3", 10.0, 5.0),
        row(2, "prescreen_kmeans3", 11.0, 7.0, hit=False),
    ]
    out = _aggregate_strategy(records, "prescreen_kmeans3")
    assert out["n_pairs"] == 3
    assert out["wins"] == 1
    assert out["ties"] == 1
    assert out["losses"] == 1
    np.testing.assert_allclose(out["non_tie_rate"], 2 / 3)
    np.testing.assert_allclose(out["mean_objective_delta"], 0.0)
    np.testing.assert_allclose(out["median_error_delta_m"], 1.0)
    np.testing.assert_allclose(out["best_known_hit_rate"], 2 / 3)


def test_headline_guardrail_reports_actual_geometry_count():
    from experiments.analyze_geometry_effects import _headline

    rows = [
        {"geometry": i, "kmeans_member_non_tie_rate": 0.0,
         "kmeans_centroid_non_tie_rate": 0.0}
        for i in range(20)
    ]
    out = _headline(rows, [])
    assert out["n_geometries"] == 20
    assert "20 geometries" in out["guardrail"]


def test_geometry_focus_large_replication_defaults():
    from experiments.geometry_focused_study import (
        DEFAULT_N_GEOMETRIES,
        DEFAULT_N_TRIALS,
        STRATEGIES,
    )

    assert DEFAULT_N_GEOMETRIES == 100
    assert DEFAULT_N_TRIALS == 100
    assert STRATEGIES == (
        "top3",
        "prescreen_kmeans3",
        "prescreen_kmeans_centroid3",
    )
