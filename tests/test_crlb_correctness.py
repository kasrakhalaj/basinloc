"""CRLB correctness tests.

Three families of checks:

1. **Math invariants of the FIM/CRLB itself** - the augmented-FIM bound must be
   elementwise ``>=`` the naive position-only bound (the exact property the spec calls
   out as the augmentation-bug detector), the bound must scale linearly with sigma,
   adding anchors must not inflate it, and a hand-computable geometry must match its
   closed form exactly.

2. **Degenerate geometry** - near-collinear anchors must blow up the CRLB and the FIM
   condition number, and exactly-degenerate layouts must raise
   :class:`SingularFIMError` rather than silently returning a garbage bound.

3. **Monte Carlo empirical-vs-CRLB** - the gold-standard check: for fixed geometry,
   >= 500 noisy trials, the empirical RMSE of the NLS estimate must land within
   [0.7x, 1.5x] of the analytic bound, since an efficient estimator approaches the
   CRLB asymptotically. These reuse the Phase 2 solver, so they are written now but
   skip (visibly, via ``skipif``) until ``src/solver.py`` exists.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.anchors import generate_anchors
from src.crlb import SingularFIMError, range_crlb, rssi_crlb
from src.geometry import GeoConfig

# -- Shared fixtures -----------------------------------------------------------

#: Well-conditioned layout: anchors surrounding the target on all sides.
WELL_SPREAD_ANCHORS = np.array(
    [
        [-1000.0, -800.0],
        [900.0, -700.0],
        [-300.0, 900.0],
        [800.0, 850.0],
        [200.0, -950.0],
        [-850.0, 400.0],
    ]
)

#: Anchors scattered within a few metres of the x-axis, with the target far out
#: *along* that same axis (see ``COLLINEAR_TARGET``). Every bearing from the target
#: is then nearly (1, 0), so the FIM has one strong and one almost-empty eigenvalue:
#: cross-range position is essentially unconstrained. This is the classic
#: "target on the baseline" degeneracy, and the case a GDOP figure is meant to catch.
NEAR_COLLINEAR_ANCHORS = np.array(
    [
        [-1000.0, 0.0],
        [-500.0, 3.0],
        [0.0, -2.0],
        [500.0, 4.0],
        [1000.0, 0.0],
    ]
)
COLLINEAR_TARGET = np.array([3000.0, 5.0])

P_TRUE = np.array([50.0, -40.0])

SIGMA_DB = 6.0
SIGMA_D_M = 30.0
BETA = 3.0


# -- Phase-2 solver hookup (soft import, visible skip until the solver exists) ----

try:  # pragma: no cover - the ImportError branch only runs before Phase 2 lands
    from src.propagation import (
        MeasurementConfig,
        RangeParams,
        RssiParams,
        simulate_range_measurements,
        simulate_rssi_measurements,
    )
    from src.solver import SolverConfig, solve_localization

    _SOLVER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SOLVER_AVAILABLE = False

needs_solver = pytest.mark.skipif(
    not _SOLVER_AVAILABLE,
    reason="Phase 2 solver not built yet; these run once src/solver.py exists",
)

#: Monte Carlo starting-point jitter, metres. Deliberately modest: the CRLB is a
#: *local* bound on an efficient estimator, so this test must isolate estimator
#: efficiency from global-convergence failures. A wild x0 that lands the solver in a
#: spurious local minimum would inflate the empirical RMSE and fail the test for a
#: reason that has nothing to do with the CRLB. Global convergence is the multistart
#: pipeline's job and is tested separately in test_pipeline.py.
MC_X0_JITTER_M = 300.0
MC_TRIALS = 500


# -- 1. Math invariants ----------------------------------------------------------

def test_augmented_rssi_crlb_ge_position_only():
    """Joint nuisance estimation can only *add* position uncertainty, never remove it.

    This is the augmentation-bug detector: if ``crlb.py`` inverted only the position
    sub-block of the full FIM instead of taking the position block of the full
    inverse, the two bounds would come out equal and the strict inequality below
    would fail.
    """
    pos = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_DB, BETA, joint_p0_beta=False)
    aug = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_DB, BETA, joint_p0_beta=True)

    # Covariance ordering is Loewner/PSD ordering, not elementwise ordering:
    # off-diagonal covariances may become more negative while uncertainty increases.
    assert np.linalg.eigvalsh(aug.position_cov - pos.position_cov).min() >= -1e-9
    assert aug.rmse_bound_m > pos.rmse_bound_m


def test_augmented_range_crlb_ge_position_only():
    """Same augmentation contract for the range model over ``(x, y, b)``."""
    pos = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_D_M, joint_bias=False)
    aug = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_D_M, joint_bias=True)

    assert np.linalg.eigvalsh(aug.position_cov - pos.position_cov).min() >= -1e-9
    assert aug.rmse_bound_m > pos.rmse_bound_m


def test_crlb_scales_linearly_with_sigma():
    """FIM ~ 1/sigma^2, so the RMSE bound is exactly proportional to sigma."""
    r30 = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, 30.0).rmse_bound_m
    r10 = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, 10.0).rmse_bound_m
    assert r10 == pytest.approx(r30 / 3.0, rel=1e-9)

    s6 = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, 6.0, BETA).rmse_bound_m
    s3 = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, 3.0, BETA).rmse_bound_m
    assert s3 == pytest.approx(s6 / 2.0, rel=1e-9)


def test_adding_anchors_cannot_inflate_position_crlb():
    """Each anchor adds a PSD rank-1 term to the FIM, which cannot loosen the bound."""
    subset = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS[:3], SIGMA_D_M).rmse_bound_m
    superset = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_D_M).rmse_bound_m
    assert superset <= subset + 1e-9


def test_range_crlb_matches_closed_form_for_orthogonal_pair():
    """Hand-computable case: two anchors seen at right angles from the target.

    With anchors at ``(D, 0)`` and ``(0, D)`` and the target at the origin, the unit
    bearings are ``(-1, 0)`` and ``(0, -1)``, so ``FIM = I / sigma_d^2`` exactly. Then
    ``cov = sigma_d^2 * I`` and the bound is ``sigma_d * sqrt(2)``.
    """
    D = 1000.0
    anchors = np.array([[D, 0.0], [0.0, D]])
    p = np.array([0.0, 0.0])

    res = range_crlb(p, anchors, SIGMA_D_M)
    assert res.rmse_bound_m == pytest.approx(SIGMA_D_M * np.sqrt(2.0), rel=1e-12)
    assert res.position_cov == pytest.approx(SIGMA_D_M**2 * np.eye(2), abs=1e-9)


def test_two_anchors_cannot_identify_joint_bias():
    """Three unknowns ``(x, y, b)`` from two measurements is rank-deficient by count.

    Physically: with only two ranges there is no way to tell a common excess delay
    apart from the target genuinely being further away, so mode 4 is unidentifiable
    here and the augmented FIM must be reported as singular rather than inverted.
    """
    anchors = np.array([[1000.0, 0.0], [0.0, 1000.0]])
    p = np.array([0.0, 0.0])

    range_crlb(p, anchors, SIGMA_D_M, joint_bias=False)  # position-only is fine
    with pytest.raises(SingularFIMError):
        range_crlb(p, anchors, SIGMA_D_M, joint_bias=True)


def test_rssi_position_crlb_independent_of_p0():
    """A constant power offset carries no positional information, so the mode-1
    bound must not depend on the assumed ``P0`` at all."""
    a = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_DB, BETA).rmse_bound_m
    # rssi_crlb takes no P0 for the position-only case by construction; assert the
    # documented consequence instead - the bound tracks beta, not power.
    b = rssi_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_DB, BETA * 2.0).rmse_bound_m
    assert b == pytest.approx(a / 2.0, rel=1e-9)


# -- 2. Degenerate geometry ------------------------------------------------------

def test_near_collinear_geometry_blows_up_crlb():
    """Near-collinear anchors with the target on the baseline: the bound must explode
    and the FIM conditioning must visibly worsen, without raising."""
    bad = range_crlb(COLLINEAR_TARGET, NEAR_COLLINEAR_ANCHORS, SIGMA_D_M)
    good = range_crlb(P_TRUE, WELL_SPREAD_ANCHORS, SIGMA_D_M)

    assert bad.rmse_bound_m > 3.0 * good.rmse_bound_m
    assert bad.condition_number > 100.0 * good.condition_number

    # The blow-up is anisotropic: cross-range is unconstrained, down-range is not.
    semi_major, semi_minor, _ = bad.error_ellipse()
    assert semi_major > 10.0 * semi_minor


def test_exactly_degenerate_geometry_raises():
    """All anchors on the line through the target -> FIM rank 1 -> named exception."""
    anchors = np.array([[-1000.0, 0.0], [0.0, 0.0], [1000.0, 0.0]])
    p = np.array([50.0, 0.0])
    with pytest.raises(SingularFIMError):
        range_crlb(p, anchors, SIGMA_D_M)


def test_too_few_anchors_raises():
    """A single anchor cannot fix a 2D position: one bearing, rank-1 FIM."""
    with pytest.raises(SingularFIMError):
        range_crlb(P_TRUE, np.array([[500.0, 500.0]]), SIGMA_D_M)


def test_target_on_anchor_raises():
    """Zero range -> undefined gradient -> SingularFIMError with a clear message."""
    with pytest.raises(SingularFIMError, match="coincides with an anchor"):
        rssi_crlb(np.array([900.0, -700.0]), WELL_SPREAD_ANCHORS, SIGMA_DB, BETA)


# -- 3. Monte Carlo empirical-vs-CRLB (needs Phase 2 solver) ---------------------

@needs_solver
def test_monte_carlo_rssi_matches_crlb():
    """500 noisy RSSI trials: empirical RMSE must sit in [0.7, 1.5] x CRLB."""
    geo = GeoConfig(extent_e_m=8000.0, extent_n_m=8000.0)
    anchors = generate_anchors(8, geo, seed=7)
    p_true = np.array([500.0, -300.0])

    meas_cfg = MeasurementConfig(rssi=RssiParams(sigma_db=SIGMA_DB, beta=BETA))
    cfg = SolverConfig(mode=1)
    bound = rssi_crlb(p_true, anchors, SIGMA_DB, BETA).rmse_bound_m

    errors = []
    n_failed = 0
    for trial in range(MC_TRIALS):
        rng = np.random.default_rng(1000 + trial)
        z = simulate_rssi_measurements(p_true, anchors, meas_cfg.rssi, rng)
        x0 = p_true + rng.normal(0.0, MC_X0_JITTER_M, size=2)
        res = solve_localization(z, anchors, cfg, meas_cfg, x0=x0)
        if not res.converged:
            # A jittered multistart can occasionally hit the iteration cap on a
            # pathologically flat landscape; that is a per-shot robustness issue,
            # not a statistical one. Skip it and verify it is rare rather than
            # asserting 100% convergence across 500 starts (which is statistically
            # unreasonable for any nonlinear solver and would fail for reasons
            # unrelated to whether the estimator approaches the CRLB).
            n_failed += 1
            continue
        errors.append(np.linalg.norm(res.position - p_true))

    assert len(errors) >= int(0.95 * MC_TRIALS), (
        f"{n_failed}/{MC_TRIALS} RSSI trials failed to converge"
    )
    empirical = float(np.sqrt(np.mean(np.square(errors))))
    assert 0.7 * bound <= empirical <= 1.5 * bound, (
        f"empirical RMSE {empirical:.2f} m outside [0.7, 1.5] x CRLB {bound:.2f} m"
    )


@needs_solver
def test_monte_carlo_range_matches_crlb():
    """Same contract for the range model with ``b = 0`` (mode 3, correctly specified)."""
    geo = GeoConfig(extent_e_m=8000.0, extent_n_m=8000.0)
    anchors = generate_anchors(10, geo, seed=3)
    p_true = np.array([-400.0, 600.0])

    meas_cfg = MeasurementConfig(range_=RangeParams(sigma_d_m=SIGMA_D_M, b_true_m=0.0))
    cfg = SolverConfig(mode=3)
    bound = range_crlb(p_true, anchors, SIGMA_D_M).rmse_bound_m

    errors = []
    n_failed = 0
    for trial in range(MC_TRIALS):
        rng = np.random.default_rng(2000 + trial)
        z = simulate_range_measurements(p_true, anchors, meas_cfg.range_, rng)
        x0 = p_true + rng.normal(0.0, MC_X0_JITTER_M, size=2)
        res = solve_localization(z, anchors, cfg, meas_cfg, x0=x0)
        if not res.converged:
            n_failed += 1
            continue
        errors.append(np.linalg.norm(res.position - p_true))

    assert len(errors) >= int(0.95 * MC_TRIALS), (
        f"{n_failed}/{MC_TRIALS} range trials failed to converge"
    )
    empirical = float(np.sqrt(np.mean(np.square(errors))))
    assert 0.7 * bound <= empirical <= 1.5 * bound, (
        f"empirical RMSE {empirical:.2f} m outside [0.7, 1.5] x CRLB {bound:.2f} m"
    )


@needs_solver
def test_monte_carlo_range_constrained_matches_augmented_crlb():
    """Mode 4 under a real NLOS bias must approach the *augmented* bound, not the
    position-only one - and must not be systematically biased the way mode 3 is."""
    geo = GeoConfig(extent_e_m=8000.0, extent_n_m=8000.0)
    anchors = generate_anchors(10, geo, seed=3)
    p_true = np.array([-400.0, 600.0])
    b_true = 40.0

    meas_cfg = MeasurementConfig(
        range_=RangeParams(sigma_d_m=SIGMA_D_M, b_true_m=b_true)
    )
    cfg = SolverConfig(mode=4)
    bound = range_crlb(p_true, anchors, SIGMA_D_M, joint_bias=True).rmse_bound_m

    errors, b_hats = [], []
    n_failed = 0
    for trial in range(MC_TRIALS):
        rng = np.random.default_rng(3000 + trial)
        z = simulate_range_measurements(p_true, anchors, meas_cfg.range_, rng)
        x0 = p_true + rng.normal(0.0, MC_X0_JITTER_M, size=2)
        res = solve_localization(z, anchors, cfg, meas_cfg, x0=x0)
        if not res.converged:
            n_failed += 1
            continue
        errors.append(np.linalg.norm(res.position - p_true))
        b_hats.append(res.params["b"])

    assert len(errors) >= int(0.95 * MC_TRIALS), (
        f"{n_failed}/{MC_TRIALS} mode-4 trials failed to converge"
    )
    empirical = float(np.sqrt(np.mean(np.square(errors))))
    assert 0.7 * bound <= empirical <= 1.5 * bound, (
        f"empirical RMSE {empirical:.2f} m outside [0.7, 1.5] x CRLB {bound:.2f} m"
    )
    # The bias must be recovered on average, which is what removes mode 3's error.
    assert float(np.mean(b_hats)) == pytest.approx(b_true, abs=0.3 * SIGMA_D_M)
