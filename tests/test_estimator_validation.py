"""Independent validation of the estimator and its bound.

The existing suites check *internal* consistency: the analytic gradient against finite
differences of the same objective, the augmented CRLB against the position-only CRLB
built by the same code. Those catch typos. They cannot catch a **shared assumption** -
if ``crlb.py`` and ``solver.py`` agree on a wrong model, every internal check passes.

Everything here validates against something the implementation does not know about:

1. **The FIM against the simulator.** At the true parameter the score
   ``s = grad_theta log L`` has covariance exactly ``F``. Drawing noise from
   :mod:`src.propagation` and measuring ``Cov(s)`` therefore tests whether the bound
   describes *the data this project actually generates*. A wrong sigma, a missing
   factor, or a model/simulator mismatch fails here and nowhere else.

2. **The FIM against the likelihood.** ``F = E[-Hessian(log L)]``, computed by
   numerically differentiating the log-likelihood twice. This never touches the
   hand-derived gradient formulas, so an error in the derivation cannot hide.

3. **Symmetry.** Localization is equivariant under rigid motions: rotate the whole
   scene and the estimate must rotate with it, the covariance as ``R C R^T``. Sign
   errors, transposed indices and swapped axes break equivariance while leaving
   magnitudes plausible - the failure mode least likely to be noticed by eye.

4. **Optimality, not just termination.** ``converged=True`` means IPOPT stopped, not
   that it stopped anywhere useful. These check first-order optimality directly, and
   cross-check the optimum against a derivative-free algorithm (SciPy Nelder-Mead).

5. **Calibration.** A bound that is numerically right is still useless if the reported
   ellipse does not cover the truth at its nominal rate. That is the property a reader
   actually relies on, and it is tested nowhere else.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from src.anchors import generate_anchors
from src.crlb import (
    constrained_crlb,
    mixture_bound,
    range_fim_augmented,
    range_fim_position,
    rssi_fim_augmented,
    rssi_fim_position,
    range_crlb,
    rssi_crlb,
)
from src.geometry import DEFAULT_GEO
from src.propagation import (
    MeasurementConfig,
    RangeParams,
    RssiParams,
    rssi_mean,
    simulate_range_measurements,
    simulate_rssi_measurements,
)
from src.solver import SolverConfig, gradient, objective, solve_localization

# -- Shared scenario -------------------------------------------------------------

GEO = DEFAULT_GEO
ANCHORS = generate_anchors(10, GEO, seed=123)
P_TRUE = np.array([1200.0, -3400.0])

SIGMA_DB, BETA, P0_DBM = 6.0, 3.0, -30.0
SIGMA_D = 30.0

RSSI_PARAMS = RssiParams(p0_dbm=P0_DBM, beta=BETA, sigma_db=SIGMA_DB)
RANGE_PARAMS_CLEAN = RangeParams(sigma_d_m=SIGMA_D, b_true_m=0.0)
MEAS_CLEAN = MeasurementConfig(rssi=RSSI_PARAMS, range_=RANGE_PARAMS_CLEAN)

#: Trials for the score-covariance estimate. A sample covariance converges as
#: 1/sqrt(n), so 4000 draws give roughly 1.5 % standard error per entry - tight
#: enough to expose a systematic factor while staying a few seconds of runtime.
SCORE_TRIALS = 4000
SCORE_RTOL = 0.12


# -- 1. The FIM against the simulator --------------------------------------------

def _assert_fim_close(empirical: np.ndarray, analytic: np.ndarray, tol: float) -> None:
    """Compare two FIMs by relative Frobenius norm.

    Elementwise relative tolerance is the wrong instrument here: these geometries are
    nearly isotropic (condition number ~1.5), so the off-diagonal entries are small
    compared with the diagonal and a percentage of *them* is within Monte-Carlo noise
    even when the matrices agree perfectly. The normalised norm asks the question that
    actually matters - is the whole matrix right, to this fraction of its own size.
    """
    rel = np.linalg.norm(empirical - analytic) / np.linalg.norm(analytic)
    assert rel < tol, (
        f"relative Frobenius error {rel:.4f} exceeds {tol}\n"
        f"empirical:\n{empirical}\nanalytic:\n{analytic}"
    )


def _rssi_score(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Score of the RSSI log-likelihood wrt ``(x, y)`` at ``p``.

    ``log L = -sum_i (z_i - h_i)^2 / (2 sigma^2) + const``, so
    ``d log L / d theta = sum_i (z_i - h_i) / sigma^2 * dh_i/dtheta``. Written out
    here rather than reused from :mod:`src.solver` so this test is an *independent*
    statement of the model, not a restatement of the code under test.
    """
    deltas = p[None, :] - ANCHORS
    d = np.linalg.norm(deltas, axis=1)
    resid = z - rssi_mean(d, P0_DBM, BETA)
    dh = (-10.0 * BETA / np.log(10.0)) * deltas / (d**2)[:, None]
    return (resid[:, None] * dh).sum(axis=0) / SIGMA_DB**2


def _range_score(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Score of the range log-likelihood wrt ``(x, y)`` at ``p`` (bias fixed at 0)."""
    deltas = p[None, :] - ANCHORS
    d = np.linalg.norm(deltas, axis=1)
    resid = z - d
    dh = deltas / d[:, None]
    return (resid[:, None] * dh).sum(axis=0) / SIGMA_D**2


def test_rssi_fim_equals_score_covariance():
    """``Cov(score) == FIM`` at the truth, measured against the real simulator.

    This is the sharpest available check that the bound describes the data: it fails
    if the FIM assumes a different sigma, a different path-loss law, or a different
    noise model than :mod:`src.propagation` actually draws from.
    """
    rng = np.random.default_rng(20260101)
    scores = np.array([
        _rssi_score(simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng), P_TRUE)
        for _ in range(SCORE_TRIALS)
    ])

    # The score has zero mean at the true parameter, so the raw second moment is the
    # covariance; using it avoids subtracting an estimated mean and losing a dof.
    empirical = scores.T @ scores / len(scores)
    analytic = rssi_fim_position(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    _assert_fim_close(empirical, analytic, SCORE_RTOL)


def test_range_fim_equals_score_covariance():
    """Same simulator-level validation for the range model."""
    rng = np.random.default_rng(20260102)
    scores = np.array([
        _range_score(
            simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS_CLEAN, rng), P_TRUE
        )
        for _ in range(SCORE_TRIALS)
    ])

    empirical = scores.T @ scores / len(scores)
    analytic = range_fim_position(P_TRUE, ANCHORS, SIGMA_D)
    _assert_fim_close(empirical, analytic, SCORE_RTOL)


def test_score_has_zero_mean_at_the_truth():
    """``E[score] = 0`` at the true parameter - the regularity condition the CRLB needs.

    A non-zero mean score would mean the model is misspecified relative to the
    simulator, in which case the bound does not apply at all and every efficiency
    number in the project would be measuring the wrong thing.
    """
    rng = np.random.default_rng(20260103)
    scores = np.array([
        _range_score(
            simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS_CLEAN, rng), P_TRUE
        )
        for _ in range(SCORE_TRIALS)
    ])

    mean = scores.mean(axis=0)
    stderr = scores.std(axis=0, ddof=1) / np.sqrt(len(scores))
    # Each component must be within ~4 standard errors of zero.
    assert np.all(np.abs(mean) < 4.0 * stderr), (
        f"mean score {mean} is not consistent with zero (stderr {stderr})"
    )


# -- 2. The FIM against the likelihood (numerical Hessian) -----------------------

def _neg_log_lik(theta: np.ndarray, z: np.ndarray, uses_rssi: bool) -> float:
    """``-log L`` up to an additive constant, over ``(x, y)`` only."""
    deltas = theta[None, :] - ANCHORS
    d = np.linalg.norm(deltas, axis=1)
    if uses_rssi:
        resid = z - rssi_mean(d, P0_DBM, BETA)
        return float(np.sum(resid**2) / (2.0 * SIGMA_DB**2))
    return float(np.sum((z - d) ** 2) / (2.0 * SIGMA_D**2))


def _numeric_hessian(f, theta: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Central-difference Hessian of a scalar function at ``theta``.

    The step is in metres and deliberately not tiny. A second difference divides by
    ``h^2``, so shrinking ``h`` amplifies floating-point cancellation quadratically;
    at this problem's ~10^4 m scale a 1 m step keeps the truncation error (O(h^2) for
    a smooth function) and the round-off error both far below the tolerance used here.
    """
    n = len(theta)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            tpp, tpm, tmp, tmm = (theta.copy() for _ in range(4))
            tpp[i] += h; tpp[j] += h
            tpm[i] += h; tpm[j] -= h
            tmp[i] -= h; tmp[j] += h
            tmm[i] -= h; tmm[j] -= h
            H[i, j] = (f(tpp) - f(tpm) - f(tmp) + f(tmm)) / (4.0 * h * h)
    return H


@pytest.mark.parametrize("uses_rssi", [True, False], ids=["rssi", "range"])
def test_fim_equals_expected_negative_log_likelihood_hessian(uses_rssi):
    """``F = E[-Hessian(log L)]``, verified by numerical second differences.

    Independent of the hand-derived gradient expressions: this differentiates the
    likelihood itself. For these models the *expected* Hessian equals the Hessian
    evaluated at noise-free data, so one exact-data evaluation suffices.
    """
    d = np.linalg.norm(ANCHORS - P_TRUE, axis=1)
    z_exact = rssi_mean(d, P0_DBM, BETA) if uses_rssi else d

    H = _numeric_hessian(lambda t: _neg_log_lik(t, z_exact, uses_rssi), P_TRUE.copy())
    analytic = (
        rssi_fim_position(P_TRUE, ANCHORS, SIGMA_DB, BETA) if uses_rssi
        else range_fim_position(P_TRUE, ANCHORS, SIGMA_D)
    )

    _assert_fim_close(H, analytic, 1e-4)


# -- 3. Rigid-motion equivariance ------------------------------------------------

def _rot(deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


@pytest.mark.parametrize("joint", [False, True], ids=["position-only", "augmented"])
def test_range_crlb_is_rotation_equivariant(joint):
    """Rotating the scene must rotate the covariance as ``R C R^T``.

    Distances are rotation-invariant, so the *information content* cannot change - only
    its orientation. A transposed index or a swapped axis leaves the bound's magnitude
    plausible while breaking this identity, which is why it is checked explicitly.
    """
    R = _rot(37.0)
    base = range_crlb(P_TRUE, ANCHORS, SIGMA_D, joint_bias=joint)
    rotated = range_crlb(P_TRUE @ R.T, ANCHORS @ R.T, SIGMA_D, joint_bias=joint)

    assert rotated.position_cov == pytest.approx(R @ base.position_cov @ R.T, rel=1e-9)
    assert rotated.rmse_bound_m == pytest.approx(base.rmse_bound_m, rel=1e-12)


def test_rssi_crlb_is_translation_invariant():
    """Translating anchors and target together cannot change the bound at all."""
    shift = np.array([2500.0, -1750.0])
    base = rssi_crlb(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    moved = rssi_crlb(P_TRUE + shift, ANCHORS + shift, SIGMA_DB, BETA)

    assert moved.position_cov == pytest.approx(base.position_cov, rel=1e-9)


@pytest.mark.parametrize("mode", [1, 3], ids=["rssi", "range"])
def test_solver_is_rotation_equivariant(mode):
    """The estimate must rotate with the scene, not merely stay the same distance away.

    Uses noiseless data so the comparison is exact: any deviation is a coordinate bug,
    not sampling.
    """
    R = _rot(29.0)
    d = np.linalg.norm(ANCHORS - P_TRUE, axis=1)
    z = rssi_mean(d, P0_DBM, BETA) if mode == 1 else d

    cfg = SolverConfig(mode=mode, geo=GEO)
    base = solve_localization(z, ANCHORS, cfg, MEAS_CLEAN, x0=P_TRUE + [300.0, -200.0])
    rot = solve_localization(
        z, ANCHORS @ R.T, cfg, MEAS_CLEAN, x0=(P_TRUE + [300.0, -200.0]) @ R.T
    )

    assert base.converged and rot.converged
    assert rot.position == pytest.approx(base.position @ R.T, abs=1e-3)


# -- 4. Optimality, not just termination -----------------------------------------

@pytest.mark.parametrize("mode", [1, 3], ids=["rssi", "range"])
def test_unconstrained_solution_is_first_order_stationary(mode):
    """At an interior optimum the gradient must vanish - ``converged`` is not enough.

    Scaled by the objective and the problem's length scale, so the threshold means
    "stationary relative to the curvature here" rather than an arbitrary absolute.
    """
    rng = np.random.default_rng(7)
    z = (
        simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng) if mode == 1
        else simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS_CLEAN, rng)
    )
    cfg = SolverConfig(mode=mode, geo=GEO)
    sigma = SIGMA_DB if mode == 1 else SIGMA_D

    res = solve_localization(z, ANCHORS, cfg, MEAS_CLEAN, x0=P_TRUE + [400.0, -350.0])
    assert res.converged, res.status_msg

    g_opt = np.linalg.norm(gradient(res.position, z, ANCHORS, cfg, sigma))

    # An absolute gradient tolerance is meaningless without a scale - the objective is
    # in dB^2 or m^2 depending on the mode, and the gradient inherits those units. So
    # calibrate against the gradient 50 m away, which is a *non*-optimal point by any
    # standard for this problem. A genuine optimum must be orders of magnitude flatter
    # than its own neighbourhood; this ratio is dimensionless and mode-independent.
    g_near = min(
        np.linalg.norm(gradient(res.position + step, z, ANCHORS, cfg, sigma))
        for step in ([50.0, 0.0], [-50.0, 0.0], [0.0, 50.0], [0.0, -50.0])
    )

    assert g_opt < 1e-3 * g_near, (
        f"mode {mode}: |grad| = {g_opt:.3e} at the reported optimum, but only "
        f"{g_near:.3e} at a point 50 m away - ratio {g_opt / g_near:.2e}. IPOPT "
        "reported convergence at a point that is not first-order stationary."
    )


@pytest.mark.parametrize("mode", [1, 3], ids=["rssi", "range"])
def test_ipopt_agrees_with_an_independent_optimizer(mode):
    """IPOPT's optimum must match SciPy's on the same objective.

    Two different algorithms landing on the same point is strong evidence the point is
    the optimum of the *stated* objective rather than an artifact of one solver's
    configuration, scaling or stopping rule.
    """
    rng = np.random.default_rng(11)
    z = (
        simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng) if mode == 1
        else simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS_CLEAN, rng)
    )
    cfg = SolverConfig(mode=mode, geo=GEO)
    sigma = SIGMA_DB if mode == 1 else SIGMA_D
    x0 = P_TRUE + np.array([500.0, -600.0])

    ipopt = solve_localization(z, ANCHORS, cfg, MEAS_CLEAN, x0=x0)
    scipy_res = minimize(
        lambda t: objective(t, z, ANCHORS, cfg, sigma),
        x0,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000},
    )

    assert ipopt.converged and scipy_res.success
    assert ipopt.position == pytest.approx(scipy_res.x, abs=0.5), (
        f"mode {mode}: IPOPT {ipopt.position} vs SciPy {scipy_res.x}"
    )


def test_mode4_recovers_the_bias_when_it_is_interior():
    """Mode 4 must recover ``b`` exactly on noiseless data, away from its bounds.

    ``b_true = 25`` sits mid-interval in ``[0, 50]``, so the solution is interior and
    the ordinary stationarity argument applies - unlike ``b_true = 0``, where the
    optimum lies *on* the constraint and neither the KKT interior condition nor the
    classical CRLB is the right tool.
    """
    b_true = 25.0
    z = np.linalg.norm(ANCHORS - P_TRUE, axis=1) + b_true
    meas = MeasurementConfig(
        rssi=RSSI_PARAMS, range_=RangeParams(sigma_d_m=SIGMA_D, b_true_m=b_true)
    )

    res = solve_localization(z, ANCHORS, SolverConfig(mode=4, geo=GEO), meas, x0=P_TRUE)
    assert res.converged
    assert res.params["b"] == pytest.approx(b_true, abs=1e-3)
    assert res.error_vs(P_TRUE) < 1e-3


# -- 5. Calibration: does the ellipse cover the truth? ---------------------------

def test_crlb_ellipse_covers_the_truth_at_its_nominal_rate():
    """The 1-sigma ellipse must contain the truth about 39.3 % of the time.

    For a 2-D Gaussian error with covariance ``C``, the squared Mahalanobis distance
    is chi-squared with 2 dof, so ``P(inside 1-sigma) = 1 - exp(-1/2) = 0.3935``. An
    efficient estimator attains ``C = CRLB``, making this a *calibration* test rather
    than another efficiency test: it asks whether the uncertainty this project reports
    to a reader is honest, which no other test here covers.

    Uses mode 3 with zero bias - the one configuration that is correctly specified,
    interior, and efficient, so a failure indicts the covariance rather than the model.
    """
    n_trials = 600
    crlb = range_crlb(P_TRUE, ANCHORS, SIGMA_D)
    cov_inv = np.linalg.inv(crlb.position_cov)
    cfg = SolverConfig(mode=3, geo=GEO)

    rng = np.random.default_rng(20260201)
    inside = 0
    n_ok = 0
    for _ in range(n_trials):
        z = simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS_CLEAN, rng)
        res = solve_localization(
            z, ANCHORS, cfg, MEAS_CLEAN, x0=P_TRUE + rng.normal(0.0, 300.0, 2)
        )
        if not res.converged:
            continue
        n_ok += 1
        e = res.position - P_TRUE
        if float(e @ cov_inv @ e) <= 1.0:
            inside += 1

    rate = inside / n_ok
    nominal = 1.0 - np.exp(-0.5)
    # Binomial standard error at n_ok trials; allow 4 sigma.
    se = np.sqrt(nominal * (1.0 - nominal) / n_ok)
    assert abs(rate - nominal) < 4.0 * se, (
        f"1-sigma ellipse covered the truth {rate:.1%} of {n_ok} trials, "
        f"nominal {nominal:.1%} (+/- {4 * se:.1%}); the reported uncertainty is "
        "miscalibrated even if the RMSE looks right"
    )


def test_augmented_fim_position_block_is_untouched():
    """Augmentation adds rows and columns; it must not alter the position block.

    If it did, the position-only and augmented bounds would not be comparable and the
    entire "information price" analysis would be measuring two different quantities.
    """
    f_pos = range_fim_position(P_TRUE, ANCHORS, SIGMA_D)
    f_aug = range_fim_augmented(P_TRUE, ANCHORS, SIGMA_D)
    assert f_aug[:2, :2] == pytest.approx(f_pos, rel=1e-12)

    r_pos = rssi_fim_position(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    r_aug = rssi_fim_augmented(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    assert r_aug[:2, :2] == pytest.approx(r_pos, rel=1e-12)


# -- 6. The constrained bound at an active box constraint ------------------------

def test_pinning_a_nuisance_recovers_the_known_parameter_bound():
    """A parameter pinned at its bound is informationally identical to a known one.

    This is the identity that resolves the sweep's apparent paradox: mode 4's measured
    RMSE lands *below* its augmented bound whenever ``b`` pins at 0. Nothing is
    violated - the augmented bound was the wrong reference for those trials, and the
    right one is the position-only bound this test pins down exactly.
    """
    f_aug = range_fim_augmented(P_TRUE, ANCHORS, SIGMA_D)
    ccrb = constrained_crlb(f_aug, ("x", "y", "b"), active=("b",))
    known = range_crlb(P_TRUE, ANCHORS, SIGMA_D, joint_bias=False)

    assert ccrb.position_cov == pytest.approx(known.position_cov, rel=1e-10)
    assert ccrb.rmse_bound_m == pytest.approx(known.rmse_bound_m, rel=1e-10)


def test_constrained_bound_is_no_looser_than_the_augmented_one():
    """An active constraint can only add information, never remove it."""
    f_aug = range_fim_augmented(P_TRUE, ANCHORS, SIGMA_D)
    free = constrained_crlb(f_aug, ("x", "y", "b"))
    pinned = constrained_crlb(f_aug, ("x", "y", "b"), active=("b",))

    assert pinned.rmse_bound_m <= free.rmse_bound_m + 1e-12
    # And it must be *strictly* tighter unless b is information-orthogonal to position.
    assert pinned.rmse_bound_m < free.rmse_bound_m


def test_no_active_constraints_reproduces_the_ordinary_bound():
    """The empty active set must be an exact no-op, or the two are not comparable."""
    f_aug = rssi_fim_augmented(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    names = ("x", "y", "p0", "beta")
    assert constrained_crlb(f_aug, names).rmse_bound_m == pytest.approx(
        rssi_crlb(P_TRUE, ANCHORS, SIGMA_DB, BETA, joint_p0_beta=True).rmse_bound_m,
        rel=1e-12)


def test_pinned_coordinates_carry_zero_variance():
    """A held-fixed parameter has no uncertainty, so its covariance entries vanish."""
    f_aug = rssi_fim_augmented(P_TRUE, ANCHORS, SIGMA_DB, BETA)
    c = constrained_crlb(f_aug, ("x", "y", "p0", "beta"), active=("p0",))
    assert c.full_cov[2, :] == pytest.approx(np.zeros(4), abs=1e-15)
    assert c.full_cov[:, 2] == pytest.approx(np.zeros(4), abs=1e-15)


def test_constrained_crlb_rejects_bad_active_sets():
    f_aug = range_fim_augmented(P_TRUE, ANCHORS, SIGMA_D)
    with pytest.raises(ValueError, match="not in"):
        constrained_crlb(f_aug, ("x", "y", "b"), active=("beta",))
    # Position is what the bound reports on; pinning it is a category error.
    with pytest.raises(ValueError, match="position coordinates"):
        constrained_crlb(f_aug, ("x", "y", "b"), active=("x",))


def test_mixture_bound_interpolates_between_the_two_regimes():
    """The ensemble reference must reduce to each bound at the extremes."""
    free, pinned = 20.0, 15.0
    assert mixture_bound(free, pinned, 0.0) == pytest.approx(free)
    assert mixture_bound(free, pinned, 1.0) == pytest.approx(pinned)
    mid = mixture_bound(free, pinned, 0.5)
    assert pinned < mid < free
    # RMS combination, not arithmetic: the mean of squares, then the root.
    assert mid == pytest.approx(np.sqrt(0.5 * 15.0**2 + 0.5 * 20.0**2))

    with pytest.raises(ValueError, match="pinned_frac"):
        mixture_bound(free, pinned, 1.5)
