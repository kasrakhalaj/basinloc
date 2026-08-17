"""Pure numerical tests for the paper-inspired multi-source Mode 2."""
from __future__ import annotations

import numpy as np
import pytest

from src.multisource import (
    MultiSourceConfig,
    SparseCandidateError,
    _sparse_threshold_diagnostics,
    adaptive_candidate_mask,
    fenton_wilkinson_objective,
    fenton_wilkinson_terms,
    match_centers_to_reference,
    regular_grid,
    sample_scene_latents,
    scene_from_latents,
    simulate_scene,
    spatial_nms_candidate_mask,
    sparse_recovery_bcs_em,
    sparse_recovery_bcs_fast_rvm,
    sparse_recovery_fista,
    weighted_cluster_centers,
)


def test_multisource_config_defaults_to_strict_paper_candidate_selection():
    cfg = MultiSourceConfig()
    assert cfg.candidate_selection == "paper_eq23"
    assert cfg.ml_bounds_mode == "generation_box"


def test_multisource_config_accepts_positive_only_ml_bound_audit():
    cfg = MultiSourceConfig(ml_bounds_mode="positive_only")
    assert cfg.ml_bounds_mode == "positive_only"


def test_multisource_config_rejects_unknown_ml_bound_mode():
    with pytest.raises(ValueError, match="ml_bounds_mode"):
        MultiSourceConfig(ml_bounds_mode="unknown")


def test_fw_objective_penalizes_extreme_sigma_without_overflowing():
    cfg = MultiSourceConfig(n_sensors=4, n_sources=2, grid_points=25)
    sensors = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
    positions = np.array([[25.0, 25.0], [75.0, 75.0]])
    powers = np.array([2500.0, 3000.0])
    observed = np.ones(4)
    theta = np.concatenate([positions.ravel(), powers, [1e6]])
    value = fenton_wilkinson_objective(theta, observed, sensors, cfg)
    assert value == 1e100


def test_spatial_nms_suppresses_adjacent_duplicate_peak_and_keeps_separated_peaks():
    cfg = MultiSourceConfig(n_sensors=10, n_sources=3, grid_points=25)
    grid = regular_grid(cfg)
    s = np.zeros(cfg.grid_points)
    # 6 and 7 are horizontal neighbors.  The weaker duplicate at 7 should be
    # suppressed while the two spatially separate peaks remain eligible.
    s[[6, 7, 18, 20]] = [10.0, 9.0, 8.0, 7.0]
    mask = spatial_nms_candidate_mask(
        s, grid, cfg.n_sources, pool_factor=1, min_separation_cells=1.0
    )
    assert set(np.flatnonzero(mask)) == {6, 18, 20}


def test_spatial_nms_never_fabricates_missing_positive_candidates():
    cfg = MultiSourceConfig(n_sensors=10, n_sources=3, grid_points=25)
    grid = regular_grid(cfg)
    s = np.zeros(cfg.grid_points)
    s[[2, 22]] = [10.0, 8.0]
    mask = spatial_nms_candidate_mask(
        s, grid, cfg.n_sources, pool_factor=2, min_separation_cells=1.0
    )
    assert mask.sum() == 2


def test_spatial_nms_keeps_nominal_cell_radius_after_sdu_grid_replacement():
    cfg = MultiSourceConfig(n_sensors=10, n_sources=3, grid_points=25)
    grid = regular_grid(cfg)
    # Mimic SDU inserting one continuous ML location very close in x to an existing
    # grid coordinate.  The NMS cell size must remain the nominal 500 m, not 0.1 m.
    grid = grid.copy()
    grid[12] = [500.1, 1000.0]
    s = np.zeros(cfg.grid_points)
    s[[6, 7, 18, 20]] = [10.0, 9.0, 8.0, 7.0]
    mask = spatial_nms_candidate_mask(
        s, grid, cfg.n_sources, pool_factor=1, min_separation_cells=1.0
    )
    assert set(np.flatnonzero(mask)) == {6, 18, 20}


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


def test_adaptive_threshold_is_literal_and_may_keep_fewer_than_k():
    s = np.zeros(30)
    s[4] = 10.0
    mask = adaptive_candidate_mask(s, n_sources=3)
    assert mask.dtype == bool
    assert mask.sum() == 1
    assert mask[4]


def test_strict_threshold_raises_structured_failure_instead_of_topk_fallback():
    s = np.zeros(30)
    s[4] = 10.0
    with pytest.raises(SparseCandidateError) as caught:
        _sparse_threshold_diagnostics(s, n_sources=3, solver="test")
    exc = caught.value
    assert exc.candidate_count == 1
    assert exc.n_sources == 3
    assert exc.solver == "test"


def test_eq23_can_keep_only_strongest_even_for_true_three_sparse_unequal_powers():
    # This is a property of the literal threshold, not a solver failure.  With a long
    # sparse vector and unequal powers, std(s) is small relative to max(s).
    s = np.zeros(441)
    s[[10, 100, 300]] = [2200.0, 3000.0, 3800.0]
    mask = adaptive_candidate_mask(s, n_sources=3)
    assert mask.sum() == 1
    assert mask[300]


def test_eq23_uses_matlab_sample_standard_deviation():
    s = np.array([0.0, 0.0, 4.0, 7.0])
    expected_thr = float(np.max(s) - np.std(s, ddof=1))
    historical_thr = float(np.max(s) - np.std(s, ddof=0))
    mask = adaptive_candidate_mask(s, n_sources=2)
    np.testing.assert_array_equal(mask, s >= expected_thr)
    assert not np.array_equal(s >= expected_thr, s >= historical_thr)


def test_bcs_fast_rvm_preserves_signed_reference_weights_without_clipping():
    A = np.eye(5)
    true = np.array([2.0, 0.0, -1.0, 0.0, 0.0])
    result = sparse_recovery_bcs_fast_rvm(
        true,
        A,
        max_iter=500,
        tol=1e-8,
        coefficient_scale=1.0,
        initial_noise_fraction=1e-4,
    )
    assert result.weights[2] < 0.0
    np.testing.assert_allclose(result.weights[[0, 2]], true[[0, 2]], atol=2e-3, rtol=2e-3)
    assert result.active_indices == (0, 2)
    np.testing.assert_allclose(result.signed_weights, result.weights)


def test_bcs_fast_rvm_recovers_simple_sparse_identity_signal():
    A = np.eye(5)
    true = np.array([2.0, 0.0, 1.0, 0.0, 0.0])
    result = sparse_recovery_bcs_fast_rvm(
        true,
        A,
        max_iter=200,
        tol=1e-8,
        coefficient_scale=1.0,
        initial_noise_fraction=1e-4,
    )
    assert result.solver == "bcs_fast_rvm"
    assert result.iterations <= 200
    assert result.active_count >= 2
    np.testing.assert_allclose(result.weights[[0, 2]], true[[0, 2]], atol=2e-2, rtol=2e-2)
    assert np.max(np.abs(result.weights[[1, 3, 4]])) < 2e-2


def test_bcs_fast_rvm_is_invariant_to_dictionary_column_scaling():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(18, 8))
    true = np.zeros(8)
    true[[1, 5]] = [1.8, 0.9]
    y = A @ true
    first = sparse_recovery_bcs_fast_rvm(
        y, A, max_iter=250, tol=1e-8, coefficient_scale=1.0, initial_noise_fraction=1e-5
    )
    scales = np.array([0.5, 2.0, 1.5, 0.8, 3.0, 1.2, 0.7, 2.5])
    second = sparse_recovery_bcs_fast_rvm(
        y, A * scales[None, :], max_iter=250, tol=1e-8, coefficient_scale=1.0, initial_noise_fraction=1e-5
    )
    np.testing.assert_allclose(A @ first.weights, (A * scales[None, :]) @ second.weights, atol=2e-3, rtol=2e-3)


def test_bcs_fast_rvm_recovers_overcomplete_positive_sparse_signal():
    rng = np.random.default_rng(19)
    A = rng.normal(size=(28, 45))
    # Normalize only for constructing a controlled test; the solver also handles scale.
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    true = np.zeros(45)
    support = np.array([4, 17, 31])
    true[support] = [2.0, 1.5, 1.1]
    y = A @ true
    result = sparse_recovery_bcs_fast_rvm(
        y, A, max_iter=350, tol=1e-8, coefficient_scale=1.0, initial_noise_fraction=1e-5
    )
    top = set(np.argsort(result.weights)[-3:])
    assert set(support).issubset(top)
    assert np.linalg.norm(A @ result.weights - y) < 2e-2


def test_bcs_em_recovers_simple_sparse_identity_signal():
    A = np.eye(4)
    true = np.array([2.0, 0.0, 1.0, 0.0])
    result = sparse_recovery_bcs_em(
        true,
        A,
        max_iter=120,
        tol=1e-7,
        coefficient_scale=1.0,
    )
    assert result.solver == "bcs_em"
    assert result.iterations <= 120
    assert result.active_count == 2
    np.testing.assert_allclose(result.weights, true, atol=1e-6, rtol=1e-6)


def test_center_matching_preserves_previous_source_identity():
    previous = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    shuffled = np.array([[20.2, 0.0], [0.1, 0.0], [9.9, 0.0]])
    ordered, perm = match_centers_to_reference(shuffled, previous)
    assert perm == (1, 2, 0)
    np.testing.assert_allclose(ordered, shuffled[[1, 2, 0]])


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


def test_regular_grid_has_requested_size_and_roi_bounds():
    cfg = MultiSourceConfig(grid_points=121)
    grid = regular_grid(cfg)
    assert grid.shape == (121, 2)
    assert np.all(grid[:, 0] >= 0.0) and np.all(grid[:, 0] <= cfg.roi_width_m)
    assert np.all(grid[:, 1] >= 0.0) and np.all(grid[:, 1] <= cfg.roi_height_m)


def test_paired_latents_reuse_geometry_and_standard_shadow_across_sigma():
    latents = sample_scene_latents(40, 4, np.random.default_rng(1234))
    low = MultiSourceConfig(n_sensors=30, n_sources=3, grid_points=49, shadow_sigma_db=2.0)
    high = MultiSourceConfig(n_sensors=30, n_sources=3, grid_points=49, shadow_sigma_db=8.0)
    a = scene_from_latents(low, latents)
    b = scene_from_latents(high, latents)
    np.testing.assert_allclose(a.sensors, b.sensors)
    np.testing.assert_allclose(a.sources, b.sources)
    np.testing.assert_allclose(a.powers_mw, b.powers_mw)
    assert not np.allclose(a.observed_rss_linear, b.observed_rss_linear)


def test_paired_latents_make_sensor_and_source_sweeps_nested():
    latents = sample_scene_latents(50, 5, np.random.default_rng(4321))
    m30 = MultiSourceConfig(n_sensors=30, n_sources=3, grid_points=49, shadow_sigma_db=4.0)
    m40 = MultiSourceConfig(n_sensors=40, n_sources=3, grid_points=49, shadow_sigma_db=4.0)
    k2 = MultiSourceConfig(n_sensors=30, n_sources=2, grid_points=49, shadow_sigma_db=4.0)
    k4 = MultiSourceConfig(n_sensors=30, n_sources=4, grid_points=49, shadow_sigma_db=4.0)

    s30 = scene_from_latents(m30, latents)
    s40 = scene_from_latents(m40, latents)
    np.testing.assert_allclose(s30.sensors, s40.sensors[:30])
    np.testing.assert_allclose(s30.sources, s40.sources)
    np.testing.assert_allclose(s30.powers_mw, s40.powers_mw)

    two = scene_from_latents(k2, latents)
    four = scene_from_latents(k4, latents)
    np.testing.assert_allclose(two.sensors, four.sensors)
    np.testing.assert_allclose(two.sources, four.sources[:2])
    np.testing.assert_allclose(two.powers_mw, four.powers_mw[:2])
