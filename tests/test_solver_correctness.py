"""Solver correctness tests.

The gate the professor asked for: with *noiseless* measurements of a known target,
IPOPT must recover the exact true position from a reasonable starting point, in all
four modes, to a tight tolerance. If this suite does not pass cleanly, nothing
downstream (pipeline, CRLB Monte Carlo, app) is trustworthy.

Additional checks:

- mode 2 must recover the true ``(P0, beta)`` that generated the data, and mode 4
  the true NLOS bias ``b``;
- on the noiseless sanity case, scattered starting points should converge to the same
  exact solution; this checks solver consistency on an intentionally easy instance,
  not the usefulness of multistart on noisy multimodal instances;
- the converged objective must equal the noise-weighted sum of squared residuals
  evaluated by hand, and the analytic gradient must match finite differences;
- mean position error must grow with noise, and the constrained modes must respect
  their bounds;
- inputs that must fail are rejected with clear errors.

Anchor layouts are randomized (seeded) across the default 20 km box, so these
exercise realistic geometry rather than one hand-picked configuration.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.anchors import generate_anchors
from src.geometry import DEFAULT_GEO
from src.propagation import (
    MeasurementConfig,
    RangeParams,
    RssiParams,
    rssi_mean,
    simulate_range_measurements,
    simulate_range_measurements_link_biases,
    simulate_rssi_measurements,
)
from src.solver import (
    MODE_LABELS,
    SolverConfig,
    default_x0,
    gradient,
    hessian,
    objective,
    solve_localization,
)

# -- Fixtures ------------------------------------------------------------------

GEO = DEFAULT_GEO
ANCHORS = generate_anchors(10, GEO, seed=123)
P_TRUE = np.array([1200.0, -3400.0])  # comfortably inside the 20 km box

RSSI_PARAMS = RssiParams(sigma_db=6.0, beta=3.0, p0_dbm=-30.0)
RANGE_PARAMS = RangeParams(sigma_d_m=30.0, b_true_m=40.0)

#: One config carrying both models, so any mode can be solved from it.
MEAS_CFG = MeasurementConfig(rssi=RSSI_PARAMS, range_=RANGE_PARAMS)

RSSI_MODE_IDS = {m: MODE_LABELS[m] for m in (1, 2, 3, 4)}


def _noiseless(mode: int) -> np.ndarray:
    """Exact (noise-free) measurements of ``P_TRUE`` for the given mode's data type."""
    d = np.linalg.norm(ANCHORS - P_TRUE, axis=1)
    if mode in (1, 2):
        return rssi_mean(d, RSSI_PARAMS.p0_dbm, RSSI_PARAMS.beta, RSSI_PARAMS.d0_m)
    return d + RANGE_PARAMS.b_true_m


def _simulate(mode: int, rng: np.random.Generator, sigma_override: float | None = None):
    """Noisy measurements for the given mode, optionally overriding the noise scale."""
    if mode in (1, 2):
        params = RSSI_PARAMS if sigma_override is None else RssiParams(
            p0_dbm=RSSI_PARAMS.p0_dbm, beta=RSSI_PARAMS.beta, sigma_db=sigma_override
        )
        return simulate_rssi_measurements(P_TRUE, ANCHORS, params, rng)
    params = RANGE_PARAMS if sigma_override is None else RangeParams(
        sigma_d_m=sigma_override, b_true_m=RANGE_PARAMS.b_true_m
    )
    return simulate_range_measurements(P_TRUE, ANCHORS, params, rng)


# -- Zero-noise exact recovery: the professor's gate ----------------------------

@pytest.mark.parametrize("mode", [1, 2, 3, 4], ids=RSSI_MODE_IDS.get)
def test_zero_noise_exact_recovery(mode):
    """Noiseless data -> exact recovery of the true position, all 4 modes.

    Note mode 3 is included with ``b_true = 40 m`` baked into the data: it fixes
    ``b = 0``, so its model is *wrong* here and it cannot recover the true position.
    That case is asserted separately in :func:`test_mode3_biased_under_nlos`; here
    mode 3 is fed unbiased data so the recovery contract is well-posed.
    """
    z = _noiseless(mode)
    if mode == 3:  # remove the NLOS bias so mode 3's model is correctly specified
        z = z - RANGE_PARAMS.b_true_m

    cfg = SolverConfig(mode=mode)
    x0 = P_TRUE + np.array([400.0, -500.0])
    res = solve_localization(z, ANCHORS, cfg, MEAS_CFG, x0=x0)

    assert res.converged, f"mode {mode} failed to converge: {res.status_msg}"
    err = float(np.linalg.norm(res.position - P_TRUE))
    assert err < 1e-3, f"mode {mode}: recovered {res.position}, true {P_TRUE}, err {err:.2e} m"


def test_zero_noise_recovers_rssi_nuisance():
    """Mode 2 must recover the exact (P0, beta) that generated the data."""
    res = solve_localization(_noiseless(2), ANCHORS, SolverConfig(mode=2), MEAS_CFG, x0=P_TRUE)

    assert res.converged
    assert res.params["p0"] == pytest.approx(RSSI_PARAMS.p0_dbm, abs=1e-3)
    assert res.params["beta"] == pytest.approx(RSSI_PARAMS.beta, abs=1e-4)


def test_zero_noise_recovers_range_bias():
    """Mode 4 must recover the exact true NLOS bias b."""
    res = solve_localization(_noiseless(4), ANCHORS, SolverConfig(mode=4), MEAS_CFG, x0=P_TRUE)

    assert res.converged
    assert res.params["b"] == pytest.approx(RANGE_PARAMS.b_true_m, abs=1e-3)


def test_mode3_biased_under_nlos_while_mode4_corrects():
    """The headline mode 3 vs mode 4 contrast, on noiseless NLOS-biased data.

    Mode 3 fixes ``b = 0`` while the data carries a 40 m common excess delay, so its
    model is misspecified and it must show a systematic position error. Mode 4
    estimates ``b`` and recovers the truth exactly. This is the comparison the
    project exists to report.
    """
    z = _noiseless(3)  # includes b_true = 40 m

    res3 = solve_localization(z, ANCHORS, SolverConfig(mode=3), MEAS_CFG, x0=P_TRUE)
    res4 = solve_localization(z, ANCHORS, SolverConfig(mode=4), MEAS_CFG, x0=P_TRUE)

    assert res3.converged and res4.converged
    assert res3.error_vs(P_TRUE) > 1.0, "mode 3 should be visibly biased under NLOS"
    assert res4.error_vs(P_TRUE) < 1e-3, "mode 4 should absorb the bias exactly"
    assert res4.params["b"] == pytest.approx(RANGE_PARAMS.b_true_m, abs=1e-3)


# -- Convergence from multiple starting points ----------------------------------

@pytest.mark.parametrize("mode", [1, 2, 3, 4], ids=RSSI_MODE_IDS.get)
def test_multiple_starts_converge_to_same_optimum(mode):
    """Noiseless sanity case: scattered starts should recover one exact solution."""
    z = _noiseless(mode)
    cfg = SolverConfig(mode=mode)
    starts = np.array(
        [[0.0, 0.0], [4000.0, 4000.0], [-4000.0, 4000.0], [-4000.0, -4000.0]]
    )

    results = [solve_localization(z, ANCHORS, cfg, MEAS_CFG, x0=s) for s in starts]
    assert all(r.converged for r in results), [r.status_msg for r in results]

    positions = np.array([r.position for r in results])
    spread = float(np.max(np.linalg.norm(positions - positions[0], axis=1)))
    assert spread < 1e-2, f"mode {mode} reached different optima (spread {spread:.3e} m):\n{positions}"


# -- Objective and gradient sanity -----------------------------------------------

@pytest.mark.parametrize("mode", [1, 2, 3, 4], ids=RSSI_MODE_IDS.get)
def test_converged_objective_matches_hand_computed_residuals(mode):
    """Reported objective must equal the weighted SSE recomputed at the solution."""
    z = _noiseless(mode)
    cfg = SolverConfig(mode=mode)
    res = solve_localization(z, ANCHORS, cfg, MEAS_CFG, x0=P_TRUE)
    assert res.converged

    theta = np.concatenate([res.position, [res.params[n] for n in cfg.var_names[2:]]])
    sigma = MEAS_CFG.rssi.sigma_db if cfg.uses_rssi else MEAS_CFG.range_.sigma_d_m
    assert res.objective == pytest.approx(objective(theta, z, ANCHORS, cfg, sigma), rel=1e-6)


@pytest.mark.parametrize("mode", [1, 2, 3, 4], ids=RSSI_MODE_IDS.get)
def test_analytic_gradient_matches_finite_differences(mode):
    """Central differences vs the analytic gradient handed to IPOPT.

    A sign or factor error here is the single most likely way for the solver to
    converge confidently to the wrong point, so it is checked directly rather than
    inferred from convergence behaviour.
    """
    rng = np.random.default_rng(17)
    z = _simulate(mode, rng)
    cfg = SolverConfig(mode=mode)
    sigma = MEAS_CFG.rssi.sigma_db if cfg.uses_rssi else MEAS_CFG.range_.sigma_d_m

    # Evaluate away from the optimum, where the gradient is comfortably nonzero.
    theta = default_x0(cfg, ANCHORS)
    theta[0:2] = P_TRUE + np.array([250.0, -180.0])

    analytic = gradient(theta, z, ANCHORS, cfg, sigma)
    numeric = np.empty_like(analytic)
    for i in range(len(theta)):
        h = 1e-6 * max(1.0, abs(theta[i]))
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        numeric[i] = (
            objective(up, z, ANCHORS, cfg, sigma) - objective(dn, z, ANCHORS, cfg, sigma)
        ) / (2.0 * h)

    assert analytic == pytest.approx(numeric, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("mode", [1, 2, 3, 4], ids=RSSI_MODE_IDS.get)
def test_exact_hessian_matches_gradient_finite_differences(mode):
    """The curvature handed to IPOPT must differentiate the tested gradient."""
    rng = np.random.default_rng(29)
    z = _simulate(mode, rng)
    cfg = SolverConfig(mode=mode)
    sigma = MEAS_CFG.rssi.sigma_db if cfg.uses_rssi else MEAS_CFG.range_.sigma_d_m
    theta = default_x0(cfg, ANCHORS)
    theta[0:2] = P_TRUE + np.array([310.0, -220.0])

    analytic = hessian(theta, z, ANCHORS, cfg, sigma)
    numeric = np.empty_like(analytic)
    for j in range(len(theta)):
        step = 1e-4 * max(1.0, abs(theta[j]))
        up, dn = theta.copy(), theta.copy()
        up[j] += step
        dn[j] -= step
        numeric[:, j] = (
            gradient(up, z, ANCHORS, cfg, sigma)
            - gradient(dn, z, ANCHORS, cfg, sigma)
        ) / (2.0 * step)

    assert analytic == pytest.approx(numeric, rel=2e-5, abs=1e-7)
    assert analytic == pytest.approx(analytic.T, abs=1e-12)


def test_huber_gradient_and_hessian_match_finite_differences_away_from_kink():
    """Robust curvature must remain consistent when one link is a clear outlier."""
    cfg = SolverConfig(mode=3, loss="huber", huber_delta_sigma=1.5)
    z = simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS, np.random.default_rng(44))
    z[0] += 300.0
    theta = P_TRUE + np.array([120.0, -80.0])
    sigma = MEAS_CFG.range_.sigma_d_m
    analytic_grad = gradient(theta, z, ANCHORS, cfg, sigma)
    numeric_grad = np.empty(2)
    numeric_hess = np.empty((2, 2))
    step = 1e-3
    for j in range(2):
        e = np.eye(2)[j] * step
        numeric_grad[j] = (
            objective(theta + e, z, ANCHORS, cfg, sigma)
            - objective(theta - e, z, ANCHORS, cfg, sigma)
        ) / (2 * step)
        numeric_hess[:, j] = (
            gradient(theta + e, z, ANCHORS, cfg, sigma)
            - gradient(theta - e, z, ANCHORS, cfg, sigma)
        ) / (2 * step)
    assert analytic_grad == pytest.approx(numeric_grad, rel=1e-5, abs=1e-7)
    assert hessian(theta, z, ANCHORS, cfg, sigma) == pytest.approx(
        numeric_hess, rel=1e-5, abs=1e-7
    )


def test_link_specific_nlos_simulator_adds_each_bias_without_noise():
    biases = np.arange(len(ANCHORS), dtype=float) * 10.0
    # Reproduce and subtract the known RNG noise to isolate the deterministic mean.
    seed = 501
    z = simulate_range_measurements_link_biases(
        P_TRUE, ANCHORS, 30.0, biases, np.random.default_rng(seed)
    )
    noise = np.random.default_rng(seed).normal(0.0, 30.0, len(ANCHORS))
    expected = np.linalg.norm(ANCHORS - P_TRUE, axis=1) + biases + noise
    assert z == pytest.approx(expected)


# -- Noise behaviour --------------------------------------------------------------

@pytest.mark.parametrize("mode", [1, 3], ids=RSSI_MODE_IDS.get)
def test_mean_error_grows_with_noise(mode):
    """Averaged over trials, a 10x noisier channel must localize visibly worse."""
    means = []
    for sigma in (1.0, 10.0):
        errs = []
        for trial in range(10):
            rng = np.random.default_rng(int(sigma) * 100 + trial)
            z = _simulate(mode, rng, sigma_override=sigma)
            if mode == 3:
                z = z - RANGE_PARAMS.b_true_m  # keep mode 3 correctly specified
            res = solve_localization(z, ANCHORS, SolverConfig(mode=mode), MEAS_CFG, x0=P_TRUE)
            assert res.converged
            errs.append(res.error_vs(P_TRUE))
        means.append(float(np.mean(errs)))

    assert means[1] > means[0], f"expected error to grow with sigma, got {means}"


@pytest.mark.parametrize("mode", [2, 4], ids=RSSI_MODE_IDS.get)
def test_constrained_solution_respects_bounds(mode):
    """Constrained modes must keep position in the box and the nuisance in range."""
    cfg = SolverConfig(mode=mode)
    lo, hi = cfg.bounds()

    for trial in range(5):
        rng = np.random.default_rng(2000 + trial)
        z = _simulate(mode, rng)
        res = solve_localization(z, ANCHORS, cfg, MEAS_CFG, x0=P_TRUE)
        assert res.converged

        theta = np.concatenate([res.position, [res.params[n] for n in cfg.var_names[2:]]])
        assert np.all(theta >= lo - 1e-6), f"below lower bound: {theta} vs {lo}"
        assert np.all(theta <= hi + 1e-6), f"above upper bound: {theta} vs {hi}"


def test_unconstrained_modes_have_infinite_bounds():
    """Modes 1 and 3 are genuinely unconstrained - the solver may leave the map."""
    for mode in (1, 3):
        lo, hi = SolverConfig(mode=mode).bounds()
        assert np.all(np.isneginf(lo)) and np.all(np.isposinf(hi))


def test_position_bounds_are_independent_of_nuisance_estimation():
    """Factorial experiments can isolate map bounds from nuisance estimation."""
    fixed_bounded = SolverConfig(mode=1, position_bounded=True)
    joint_unbounded_position = SolverConfig(mode=2, position_bounded=False)
    lo_fixed, hi_fixed = fixed_bounded.bounds()
    lo_joint, hi_joint = joint_unbounded_position.bounds()
    assert np.all(np.isfinite(lo_fixed[:2])) and np.all(np.isfinite(hi_fixed[:2]))
    assert np.all(np.isinf(lo_joint[:2])) and np.all(np.isinf(hi_joint[:2]))
    assert np.all(np.isfinite(lo_joint[2:])) and np.all(np.isfinite(hi_joint[2:]))


def test_nuisance_bounds_can_be_ablated_independently():
    cfg = SolverConfig(mode=4, position_bounded=True, nuisance_bounded=False)
    lo, hi = cfg.bounds()
    assert np.all(np.isfinite(lo[:2])) and np.all(np.isfinite(hi[:2]))
    assert np.isneginf(lo[2]) and np.isposinf(hi[2])


def test_bias_lower_bound_is_zero_by_physics():
    """NLOS excess path length is never negative, so mode 4's b is bounded below by 0."""
    lo, hi = SolverConfig(mode=4).bounds()
    assert lo[2] == 0.0
    assert hi[2] == SolverConfig(mode=4).b_max_m


# -- Input validation ------------------------------------------------------------

def test_invalid_mode_rejected():
    with pytest.raises(ValueError, match="mode must be one of"):
        SolverConfig(mode=99)


def test_invalid_beta_bounds_rejected():
    with pytest.raises(ValueError, match="beta_bounds"):
        SolverConfig(mode=2, beta_bounds=(4.5, 2.5))


def test_bad_measurement_count_rejected():
    with pytest.raises(ValueError, match="measurement count"):
        solve_localization(np.ones(4), ANCHORS, SolverConfig(mode=3), MEAS_CFG)


def test_bad_x0_shape_rejected():
    with pytest.raises(ValueError, match="x0 must have size"):
        solve_localization(
            np.ones(len(ANCHORS)), ANCHORS, SolverConfig(mode=1), MEAS_CFG, x0=np.zeros(3)
        )


def test_bare_2d_x0_accepted_for_constrained_modes():
    """The pipeline hands in bare (x, y) candidates; nuisance entries get nominals."""
    res = solve_localization(
        _noiseless(2), ANCHORS, SolverConfig(mode=2), MEAS_CFG, x0=np.array([100.0, 200.0])
    )
    assert res.converged
    assert set(res.params) == {"p0", "beta"}


def test_default_x0_is_anchor_centroid():
    x0 = default_x0(SolverConfig(mode=3), ANCHORS)
    assert x0 == pytest.approx(np.mean(ANCHORS, axis=0))
