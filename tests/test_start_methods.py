import numpy as np

from src.candidates import generate_candidates, prescreen_rssi
from src.clustering import cluster_candidates, select_best_cluster_members
from src.initializers import hu_transformed_ls_initializer, hu_two_step_estimator
from src.geometry import GeoConfig
from src.propagation import RssiParams, rssi_mean


def _fixture():
    anchors = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.], [5., 15.]])
    target = np.array([4., 6.])
    rssi = RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=2.0, d0_m=1.0)
    d = np.linalg.norm(anchors - target, axis=1)
    clean = rssi_mean(d, rssi.p0_dbm, rssi.beta, rssi.d0_m)
    return anchors, target, rssi, clean


def test_hu_two_step_exact_in_zero_noise():
    anchors, target, rssi, clean = _fixture()
    p1 = hu_transformed_ls_initializer(clean, anchors, rssi.p0_dbm, rssi.beta, 0.0, rssi.d0_m)
    p2 = hu_two_step_estimator(clean, anchors, rssi.p0_dbm, rssi.beta, 0.0, rssi.d0_m)
    np.testing.assert_allclose(p1, target, atol=1e-9)
    np.testing.assert_allclose(p2, target, atol=1e-9)


def test_prescreen_orders_candidates_by_rssi_objective():
    anchors, target, rssi, clean = _fixture()
    geo = GeoConfig(extent_e_m=40.0, extent_n_m=40.0)
    points = np.array([target, [15., 15.], [-15., -15.], [2., 8.]])
    cand = prescreen_rssi(clean, anchors, rssi, n_survivors=3, geo=geo, points=points)
    assert cand.survivor_idx[0] == 0
    assert np.all(np.diff(cand.survivor_costs) >= 0)


def test_kmeans_representative_is_best_cost_member_of_each_cluster():
    points = np.array([[0., 0.], [0.2, 0.1], [10., 0.], [10.2, 0.1], [5., 10.], [5.1, 10.2]])
    costs = np.array([3., 1., 4., 2., 9., 5.])
    clusters = cluster_candidates(points, k=3, seed=7)
    chosen = select_best_cluster_members(points, costs, clusters)
    assert len(chosen) == 3
    for cid, idx in enumerate(chosen):
        members = np.flatnonzero(clusters.labels == cid)
        assert idx in members
        assert costs[idx] == np.min(costs[members])


def test_kmeans_centroids_are_cluster_means_and_inside_candidate_box():
    points = np.array([[0., 0.], [0.2, 0.1], [10., 0.], [10.2, 0.1], [5., 10.], [5.1, 10.2]])
    clusters = cluster_candidates(points, k=3, seed=7)
    for cid in range(clusters.k):
        members = points[clusters.labels == cid]
        np.testing.assert_allclose(clusters.centroids[cid], members.mean(axis=0))
    assert np.all(clusters.centroids >= points.min(axis=0))
    assert np.all(clusters.centroids <= points.max(axis=0))


def test_lhs_is_reproducible_and_inside_box():
    geo = GeoConfig(extent_e_m=200.0, extent_n_m=100.0)
    a = generate_candidates(20, geo, seed=123)
    b = generate_candidates(20, geo, seed=123)
    np.testing.assert_allclose(a, b)
    assert np.all(a >= geo.lower_bounds)
    assert np.all(a <= geo.upper_bounds)


def test_paired_uses_attained_objective_not_clipped_regret():
    from experiments.start_method_comparison import _paired

    # Both methods can have zero regret if they beat an external reference, but they
    # are not tied with each other.  The lower attained objective must win.
    common = {"geometry": 0, "trial": 0, "objective_regret": 0.0,
              "objective_tolerance": 1e-6, "position_error_m": 1.0}
    records = [
        {**common, "strategy": "top3", "winner_objective": 95.0},
        {**common, "strategy": "prescreen_kmeans3", "winner_objective": 90.0},
        {**common, "strategy": "prescreen_kmeans_centroid3", "winner_objective": 92.0},
        {**common, "strategy": "hu_two_step", "winner_objective": 97.0},
    ]
    rows = {row["strategy_vs_top3"]: row for row in _paired(records)}
    assert rows["prescreen_kmeans3"]["objective_win_rate"] == 1.0
    assert rows["prescreen_kmeans3"]["objective_tie_rate"] == 0.0
    assert rows["prescreen_kmeans_centroid3"]["objective_win_rate"] == 1.0
    assert rows["hu_two_step"]["objective_loss_rate"] == 1.0


def test_empirical_best_known_includes_tested_methods():
    from experiments.start_method_comparison import StrategyOutcome, _empirical_best_known_objective
    from src.solver import SolveResult

    reference = SolveResult(
        position=np.zeros(2), objective=100.0, converged=True, status=0,
        status_msg="ok", params={}, mode=1, x0=np.zeros(2)
    )
    outcome = StrategyOutcome(
        position=np.ones(2), objective=90.0, converged=True,
        selection_objective_evals=0, local_solves=0, local_objective_evals=0,
        local_gradient_evals=0, selection_wall_s=0.0, local_wall_s=0.0,
    )
    assert _empirical_best_known_objective(reference, {"candidate": outcome}) == 90.0


def test_generated_latex_uses_single_command_backslashes():
    from experiments.start_method_comparison import STRATEGIES, _latex_report

    summary = []
    for strategy in STRATEGIES:
        summary.append({
            "strategy": strategy,
            "best_known_hit_rate": 1.0,
            "median_error_m": 1.0,
            "rmse_m": 1.1,
            "p90_error_m": 1.2,
            "p90_objective_regret": 0.0,
            "mean_selection_objective_evals": 1.0,
            "mean_local_solves": 1.0,
            "mean_local_objective_evals": 2.0,
            "mean_total_wall_s": 0.01,
        })
    paired = [
        {"strategy_vs_top3": "prescreen_kmeans3", "objective_win_rate": 0.2,
         "objective_tie_rate": 0.7, "objective_loss_rate": 0.1,
         "mean_regret_delta": 0.0, "median_error_delta_m": 0.0},
        {"strategy_vs_top3": "hu_two_step", "objective_win_rate": 0.1,
         "objective_tie_rate": 0.1, "objective_loss_rate": 0.8,
         "mean_regret_delta": 1.0, "median_error_delta_m": 1.0},
    ]
    meta = {"n_geometries": 1, "n_trials": 1, "n_anchors": 10,
            "candidate_count": 50, "survivor_count": 30}
    tex = _latex_report(summary, paired, meta)
    assert tex.startswith(r"\documentclass")
    assert not tex.startswith(r"\\documentclass")
    assert r"\begin{document}" in tex


def test_centroid_strategy_passes_literal_centroids_to_local_solver(monkeypatch):
    import experiments.start_method_comparison as smc
    from src.candidates import CandidateSet
    from src.clustering import ClusterResult
    from src.solver import SolveResult

    points = np.array([[0., 0.], [1., 0.], [10., 0.], [11., 0.], [5., 10.], [5., 11.]])
    cand = CandidateSet(points=points, costs=np.arange(6., dtype=float), survivor_idx=np.arange(6))
    centroids = np.array([[0.5, 0.0], [10.5, 0.0], [5.0, 10.5]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    clusters = ClusterResult(labels=labels, centroids=centroids, k=3, silhouette=0.5)
    captured = {}

    monkeypatch.setattr(smc, "cluster_candidates", lambda *args, **kwargs: clusters)

    def fake_solve_three(starts, z, anchors, cfg, meas):
        captured["starts"] = np.asarray(starts).copy()
        best = SolveResult(
            position=np.array([1.0, 2.0]), objective=3.0, converged=True,
            status=0, status_msg="ok", params={}, mode=1, x0=np.array([0.0, 0.0]),
        )
        return best, [best, best, best], 0.01

    monkeypatch.setattr(smc, "_solve_three", fake_solve_three)
    out = smc._run_kmeans_centroids(cand, 0.001, np.zeros(1), np.zeros((1, 2)), None, None, seed=7)
    np.testing.assert_allclose(captured["starts"], centroids)
    assert out.converged
    assert out.local_solves == 3
    assert out.silhouette == 0.5


def test_paired_can_run_focused_strategy_subset():
    from experiments.start_method_comparison import _paired

    common = {"geometry": 0, "trial": 0, "objective_regret": 0.0,
              "objective_tolerance": 1e-6, "position_error_m": 1.0}
    records = [
        {**common, "strategy": "top3", "winner_objective": 10.0},
        {**common, "strategy": "prescreen_kmeans3", "winner_objective": 9.0},
    ]
    rows = _paired(records, strategies=("top3", "prescreen_kmeans3"))
    assert len(rows) == 1
    assert rows[0]["strategy_vs_top3"] == "prescreen_kmeans3"
    assert rows[0]["objective_win_rate"] == 1.0
