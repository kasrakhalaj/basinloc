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


def test_lhs_is_reproducible_and_inside_box():
    geo = GeoConfig(extent_e_m=200.0, extent_n_m=100.0)
    a = generate_candidates(20, geo, seed=123)
    b = generate_candidates(20, geo, seed=123)
    np.testing.assert_allclose(a, b)
    assert np.all(a >= geo.lower_bounds)
    assert np.all(a <= geo.upper_bounds)
