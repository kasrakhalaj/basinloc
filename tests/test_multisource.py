"""Pure numerical tests for the paper-inspired multi-source Mode 2."""
from __future__ import annotations

import numpy as np

from src.multisource import (
    MultiSourceConfig,
    adaptive_candidate_mask,
    estimate_multisource,
    fenton_wilkinson_objective,
    fenton_wilkinson_terms,
    regular_grid,
    simulate_scene,
    sparse_recovery_fista,
    weighted_cluster_centers,
)


def test_weighted_cluster_centers_matches_paper_weighted_average_rule():
    points = np.array([[0., 0.], [2., 0.], [10., 0.], [14., 0.]])
    weights = np.array([1., 3., 2., 1.])
    labels = np.array([0, 0, 1, 1])
    centers = weighted_cluster_centers(points, weights, labels, 2)
    expected = np.array([
        (1.0 * points[0] + 3.0 * points[1]) / 4.0,
        (2.0 * points[2] + 1.0 * points[3]) / 3.0,
    ])
    np.testing.assert_allclose(centers, expected)


def test_weighted_center_is_not_plain_mean_when_sparse_weights_differ():
    points = np.array([[0., 0.], [10., 0.], [20., 0.], [30., 0.]])
    weights = np.array([9., 1., 1., 9.])
    labels = np.array([0, 0, 1, 1])
    centers = weighted_cluster_centers(points, weights, labels, 2)
    plain = np.array([points[:2].mean(axis=0), points[2:].mean(axis=0)])
    assert not np.allclose(centers, plain)
    np.testing.assert_allclose(centers[:, 0], [1.0, 29.0])


def test_adaptive_threshold_always_keeps_enough_points_for_clustering():
    s = np.zeros(30)
    s[4] = 10.0
    mask = adaptive_candidate_mask(s, n_sources=3)
    assert mask.dtype == bool
    assert mask.sum() >= 4
    assert mask[4]


def test_fista_sparse_recovery_is_nonnegative_and_finite():
    A = np.array([[1., 0., .1], [0., 1., .2], [1., 1., .3]])
    true = np.array([2., 0.5, 0.])
    r = A @ true
    x = sparse_recovery_fista(r, A, lam=1e-5, max_iter=2000, tol=1e-10)
    assert np.all(np.isfinite(x))
    assert np.all(x >= 0.0)
    assert np.linalg.norm(A @ x - r) < 0.1


def test_fenton_wilkinson_terms_reconstruct_positive_moments():
    sensors = np.array([[0., 0.], [100., 0.], [0., 100.]])
    positions = np.array([[20., 30.], [80., 70.]])
    powers = np.array([2500., 3500.])
    mu, var_log = fenton_wilkinson_terms(sensors, positions, powers, 4.0, 2.5)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(var_log))
    assert np.all(var_log > 0.0)
    # A log-normal N(mu,v) has first moment exp(mu+v/2), which must be positive.
    reconstructed_mean = np.exp(mu + 0.5 * var_log)
    assert np.all(reconstructed_mean > 0.0)


def test_fenton_wilkinson_objective_is_finite_at_true_scene_parameters():
    cfg = MultiSourceConfig(n_sensors=24, n_sources=2, grid_points=49, shadow_sigma_db=4.0)
    scene = simulate_scene(cfg, np.random.default_rng(123))
    theta = np.concatenate([scene.sources.ravel(), scene.powers_mw, [cfg.shadow_sigma_db]])
    obj = fenton_wilkinson_objective(theta, scene.observed_rss_linear, scene.sensors, cfg)
    assert np.isfinite(obj)


def test_small_multisource_pipeline_returns_two_finite_sources():
    cfg = MultiSourceConfig(
        n_sensors=30,
        n_sources=2,
        grid_points=49,
        shadow_sigma_db=4.0,
        sdu_iterations=2,
        fista_max_iter=500,
        fista_tol=1e-7,
        ml_max_iter=80,
    )
    scene = simulate_scene(cfg, np.random.default_rng(7))
    est = estimate_multisource(
        scene.observed_rss_linear, scene.sensors, cfg, iterations=2, seed=77, refine=True
    )
    assert est.positions.shape == (2, 2)
    assert est.powers_mw.shape == (2,)
    assert np.all(np.isfinite(est.positions))
    assert np.all(np.isfinite(est.powers_mw))
    assert np.isfinite(est.shadow_sigma_db)
    assert np.isfinite(est.objective)
    assert est.sparse_support_size >= 2


def test_regular_grid_has_requested_size_and_roi_bounds():
    cfg = MultiSourceConfig(grid_points=121)
    grid = regular_grid(cfg)
    assert grid.shape == (121, 2)
    assert np.all(grid[:, 0] >= 0.0) and np.all(grid[:, 0] <= cfg.roi_width_m)
    assert np.all(grid[:, 1] >= 0.0) and np.all(grid[:, 1] <= cfg.roi_height_m)
