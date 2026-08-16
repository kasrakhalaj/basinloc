"""Correctness gates for the active Mode-1 known-channel RSS solver."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cyipopt", reason="real IPOPT binding is required for solver integration tests")

from src.anchors import generate_anchors
from src.geometry import DEFAULT_GEO
from src.propagation import MeasurementConfig, RssiParams, rssi_mean, simulate_rssi_measurements
from src.solver import SolverConfig, default_x0, gradient, hessian, objective, solve_localization

GEO = DEFAULT_GEO
ANCHORS = generate_anchors(10, GEO, seed=123)
P_TRUE = np.array([1200.0, -3400.0])
RSSI_PARAMS = RssiParams(sigma_db=6.0, beta=3.0, p0_dbm=-30.0)
MEAS_CFG = MeasurementConfig(rssi=RSSI_PARAMS)


def _noiseless() -> np.ndarray:
    d = np.linalg.norm(ANCHORS - P_TRUE, axis=1)
    return rssi_mean(d, RSSI_PARAMS.p0_dbm, RSSI_PARAMS.beta, RSSI_PARAMS.d0_m)


def test_zero_noise_exact_recovery():
    res = solve_localization(
        _noiseless(), ANCHORS, SolverConfig(), MEAS_CFG,
        x0=P_TRUE + np.array([400.0, -500.0]),
    )
    assert res.converged, res.status_msg
    assert res.error_vs(P_TRUE) < 1e-3
    assert res.params == {}


def test_multiple_starts_converge_to_same_noiseless_optimum():
    starts = np.array([[0.0, 0.0], [4000.0, 4000.0], [-4000.0, 4000.0], [-4000.0, -4000.0]])
    results = [solve_localization(_noiseless(), ANCHORS, SolverConfig(), MEAS_CFG, x0=s) for s in starts]
    assert all(r.converged for r in results), [r.status_msg for r in results]
    positions = np.array([r.position for r in results])
    assert np.max(np.linalg.norm(positions - P_TRUE, axis=1)) < 1e-2


def test_converged_objective_matches_public_objective():
    cfg = SolverConfig()
    res = solve_localization(_noiseless(), ANCHORS, cfg, MEAS_CFG, x0=P_TRUE)
    assert res.converged
    expected = objective(res.position, _noiseless(), ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
    assert res.objective == pytest.approx(expected, rel=1e-7, abs=1e-12)


def test_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(17)
    z = simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng)
    cfg = SolverConfig()
    theta = P_TRUE + np.array([250.0, -180.0])
    analytic = gradient(theta, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
    numeric = np.empty(2)
    for i in range(2):
        h = 1e-6 * max(1.0, abs(theta[i]))
        up, dn = theta.copy(), theta.copy()
        up[i] += h; dn[i] -= h
        numeric[i] = (
            objective(up, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
            - objective(dn, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
        ) / (2.0 * h)
    assert analytic == pytest.approx(numeric, rel=1e-5, abs=1e-8)


def test_exact_hessian_matches_gradient_finite_differences():
    rng = np.random.default_rng(29)
    z = simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng)
    cfg = SolverConfig()
    theta = P_TRUE + np.array([310.0, -220.0])
    analytic = hessian(theta, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
    numeric = np.empty((2, 2))
    for j in range(2):
        step = 1e-4 * max(1.0, abs(theta[j]))
        up, dn = theta.copy(), theta.copy()
        up[j] += step; dn[j] -= step
        numeric[:, j] = (
            gradient(up, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
            - gradient(dn, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db, RSSI_PARAMS.d0_m)
        ) / (2.0 * step)
    assert analytic == pytest.approx(numeric, rel=2e-5, abs=1e-7)
    assert analytic == pytest.approx(analytic.T, abs=1e-12)


def test_huber_derivatives_match_finite_differences_away_from_kink():
    rng = np.random.default_rng(31)
    z = simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng)
    z[0] += 30.0
    cfg = SolverConfig(loss="huber", huber_delta_sigma=1.5)
    theta = P_TRUE + np.array([220.0, 190.0])
    g = gradient(theta, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db)
    H = hessian(theta, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db)
    gn = np.empty(2); Hn = np.empty((2, 2))
    for j in range(2):
        step = 1e-4 * max(1.0, abs(theta[j]))
        up, dn = theta.copy(), theta.copy(); up[j] += step; dn[j] -= step
        gn[j] = (objective(up, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db) - objective(dn, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db)) / (2*step)
        Hn[:, j] = (gradient(up, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db) - gradient(dn, z, ANCHORS, cfg, RSSI_PARAMS.sigma_db)) / (2*step)
    assert g == pytest.approx(gn, rel=2e-5, abs=1e-7)
    assert H == pytest.approx(Hn, rel=5e-4, abs=1e-6)


def test_position_bounds_are_optional_and_two_dimensional():
    unbounded = SolverConfig()
    bounded = SolverConfig(position_bounded=True)
    lo_u, hi_u = unbounded.bounds(); lo_b, hi_b = bounded.bounds()
    assert np.all(np.isneginf(lo_u)) and np.all(np.isposinf(hi_u))
    assert lo_b == pytest.approx(GEO.lower_bounds)
    assert hi_b == pytest.approx(GEO.upper_bounds)
    assert bounded.n_vars == 2 and bounded.var_names == ("x", "y")


def test_default_x0_is_anchor_centroid():
    assert default_x0(SolverConfig(), ANCHORS) == pytest.approx(np.mean(ANCHORS, axis=0))


def test_removed_historical_modes_are_rejected():
    for old_mode in (2, 3, 4):
        with pytest.raises(ValueError, match="only Mode 1"):
            SolverConfig(mode=old_mode)


def test_solver_rejects_model_mismatch():
    mismatched = SolverConfig(beta_nominal=2.9)
    with pytest.raises(ValueError, match="beta_nominal"):
        solve_localization(_noiseless(), ANCHORS, mismatched, MEAS_CFG, x0=P_TRUE)


def test_invalid_shapes_rejected():
    with pytest.raises(ValueError, match="measurement count"):
        solve_localization(np.ones(4), ANCHORS, SolverConfig(), MEAS_CFG)
    with pytest.raises(ValueError, match="size 2"):
        solve_localization(_noiseless(), ANCHORS, SolverConfig(), MEAS_CFG, x0=np.zeros(3))
