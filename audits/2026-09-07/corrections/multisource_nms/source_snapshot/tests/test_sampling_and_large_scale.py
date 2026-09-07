import numpy as np
import pytest

from src.geometry import GeoConfig, DEFAULT_GEO
from src.propagation import RssiParams, MeasurementConfig, simulate_rssi_measurements
from src.candidates import generate_candidates, prescreen_rssi
from src.crlb import rssi_crlb, rssi_fim_position
from src.solver import SolverConfig, solve_localization, objective, gradient, hessian
from src.clustering import cluster_candidates, select_best_cluster_members
from src.anchors import generate_anchors, generate_target


def test_candidate_sampling_modes():
    geo = GeoConfig(extent_e_m=5000.0, extent_n_m=5000.0)
    
    # LHS mode
    pts_lhs = generate_candidates(50, geo=geo, seed=42, mode="lhs")
    assert pts_lhs.shape == (50, 2)
    assert np.all(geo.contains(pts_lhs))
    
    # Uniform mode
    pts_unif = generate_candidates(50, geo=geo, seed=42, mode="uniform")
    assert pts_unif.shape == (50, 2)
    assert np.all(geo.contains(pts_unif))
    
    # Both should be distinct sequences
    assert not np.allclose(pts_lhs, pts_unif)
    
    # Invalid mode
    with pytest.raises(ValueError, match="mode must be"):
        generate_candidates(50, geo=geo, mode="invalid")


def test_zero_noise_support():
    geo = GeoConfig(extent_e_m=5000.0, extent_n_m=5000.0)
    anchors = generate_anchors(6, geo, seed=123)
    target = generate_target(geo, seed=123)
    
    rssi_params = RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=0.0)
    meas_cfg = MeasurementConfig(rssi=rssi_params)
    solver_cfg = SolverConfig(geo=geo, p0_nominal_dbm=-30.0, beta_nominal=3.0, position_bounded=True)
    
    # Measurement simulation at sigma=0 should be exactly deterministic
    z = simulate_rssi_measurements(target, anchors, rssi_params)
    assert np.all(np.isfinite(z))
    
    # At ground truth, objective should be identically 0.0
    obj_val = objective(target, z, anchors, solver_cfg, sigma=0.0)
    assert np.isclose(obj_val, 0.0, atol=1e-10)
    
    grad_val = gradient(target, z, anchors, solver_cfg, sigma=0.0)
    assert np.allclose(grad_val, 0.0, atol=1e-6)
    
    # CRLB at sigma=0 should be 0.0
    crlb_res = rssi_crlb(target, anchors, sigma_db=0.0, beta=3.0)
    assert crlb_res.rmse_bound_m == 0.0
    assert np.allclose(crlb_res.position_cov, 0.0)
    
    # IPOPT solve at sigma=0
    res = solve_localization(z, anchors, solver_cfg, meas_cfg, x0=target + np.array([10.0, -10.0]))
    assert res.converged
    assert res.error_vs(target) < 1.0  # within 1 metre


def test_prescreen_with_uniform_mode():
    geo = GeoConfig(extent_e_m=5000.0, extent_n_m=5000.0)
    anchors = generate_anchors(6, geo, seed=123)
    target = generate_target(geo, seed=123)
    rssi_params = RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=4.0)
    z = simulate_rssi_measurements(target, anchors, rssi_params, rng=np.random.default_rng(123))
    
    cand_lhs = prescreen_rssi(z, anchors, rssi_params, n_candidates=50, n_survivors=30, geo=geo, seed=123, mode="lhs")
    cand_unif = prescreen_rssi(z, anchors, rssi_params, n_candidates=50, n_survivors=30, geo=geo, seed=123, mode="uniform")
    
    assert len(cand_lhs.survivors) == 30
    assert len(cand_unif.survivors) == 30
    assert not np.allclose(cand_lhs.points, cand_unif.points)


def test_exhaustive_50_post_clustering():
    geo = GeoConfig(extent_e_m=5000.0, extent_n_m=5000.0)
    anchors = generate_anchors(6, geo, seed=123)
    target = generate_target(geo, seed=123)
    rssi_params = RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=4.0)
    meas_cfg = MeasurementConfig(rssi=rssi_params)
    solver_cfg = SolverConfig(geo=geo, p0_nominal_dbm=-30.0, beta_nominal=3.0, position_bounded=True)
    z = simulate_rssi_measurements(target, anchors, rssi_params, rng=np.random.default_rng(123))
    
    pts = generate_candidates(50, geo=geo, seed=123, mode="lhs")
    results = [solve_localization(z, anchors, solver_cfg, meas_cfg, x0=p) for p in pts]
    
    converged_objs = np.array([r.objective for r in results])
    converged_pts = np.array([r.position for r in results])
    
    best_30_idx = np.argsort(converged_objs)[:30]
    survivor_pts = converged_pts[best_30_idx]
    survivor_objs = converged_objs[best_30_idx]
    
    clusters = cluster_candidates(survivor_pts, k=3, seed=123)
    chosen_idx = select_best_cluster_members(survivor_pts, survivor_objs, clusters)
    
    assert len(chosen_idx) == 3
    best_sol_idx = np.argmin(converged_objs)
    assert results[best_sol_idx].error_vs(target) < 1500.0
