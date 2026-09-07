"""Fisher Information Matrix and Cramer-Rao Lower Bound for both measurement types.

The CRLB is the benchmark this project validates the IPOPT solver against: for an
unbiased estimator, ``cov(p_hat) >= inv(FIM)``, so ``sqrt(trace(inv(FIM)))`` is a
floor on achievable position RMSE. An efficient estimator approaches it
asymptotically; a solver landing far *above* it is leaving information on the table,
and a biased or boundary-constrained estimator may fall below it without a bug.
RMSE divided by this benchmark is not, by itself, statistical efficiency.

Two families of bound are implemented, and the distinction matters:

**Position-only FIM** (known nuisance parameters). The nuisance parameters
(``P0``/``beta``, or ``b``) are treated as *known*, so all Fisher information goes
into resolving position::

    FIM(p) = sum_i (1/sigma^2) * grad_p(h_i) @ grad_p(h_i).T          # 2x2

**Augmented FIM** (jointly estimated nuisance parameters). Once the nuisance parameters are
*jointly estimated*, some information is spent resolving them, so the correct
position covariance bound cannot decrease in positive-semidefinite order. Build the FIM over the full parameter vector,
invert the **full** matrix, then read off the position sub-block::

    FIM_full(theta) = sum_i (1/sigma^2) * grad_theta(h_i) @ grad_theta(h_i).T
    CRLB_position_cov = inv(FIM_full)[0:2, 0:2]

Inverting only the position sub-block of the full FIM is a *different and wrong*
quantity - it would reproduce the position-only bound and silently understate the
uncertainty. The Schur complement makes the relationship explicit: the position block
of the full inverse is ``inv(F_pp - F_pn @ inv(F_nn) @ F_np)``, and the subtracted
term is the information lost to the nuisance parameters. ``tests/`` asserts the
resulting covariance difference is positive semidefinite, not elementwise positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .propagation import D0_M, MIN_DIST_M, RssiParams

#: Conservative numerical reliability cutoff, not a proof of non-identifiability.
DEFAULT_COND_LIMIT = 1e12


class SingularFIMError(RuntimeError):
    """Raised when the Fisher Information Matrix is (near-)singular.

    This is a *geometry* diagnostic, not a numerical nuisance. It fires when the
    Jacobian lacks local rank or the information is numerically ill-conditioned, or
    a nuisance parameter whose effect on the measurements is indistinguishable from a
    shift in position. Raising loudly beats letting ``inv()`` return garbage or NaN
    that then propagates into a meaningless "bound".
    """

    def __init__(self, message: str, condition_number: float | None = None) -> None:
        super().__init__(message)
        self.condition_number = condition_number


@dataclass(frozen=True)
class CrlbResult:
    """CRLB output bundle.

    Attributes
    ----------
    position_cov:
        2x2 position covariance lower bound, m^2. For augmented nuisance models this is the
        position sub-block of the *full* inverse.
    rmse_bound_m:
        ``sqrt(trace(position_cov))`` - the position RMSE floor in metres.
    fim:
        The Fisher Information Matrix actually built (2x2, 3x3 or 4x4).
    param_names:
        Names of the parameters in ``fim``'s ordering, position first.
    condition_number:
        Condition number of a dimensionless, mixed-unit-normalized ``fim``; East and
        North retain a shared scale so large values still flag geometric anisotropy.
    full_cov:
        Full inverse of ``fim``, so nuisance-parameter bounds are available too.
    """

    position_cov: np.ndarray
    rmse_bound_m: float
    fim: np.ndarray
    param_names: tuple[str, ...]
    condition_number: float
    full_cov: np.ndarray
    benchmark_kind: str = "classical_unbiased_covariance"
    fim_reference_sigma_db: float | None = None

    @property
    def std_bounds_m(self) -> np.ndarray:
        """Per-axis standard-deviation bounds ``(sigma_E, sigma_N)`` in metres."""
        return np.sqrt(np.diag(self.position_cov))

    def nuisance_std(self, name: str) -> float:
        """Standard-deviation bound for a named nuisance parameter."""
        if name not in self.param_names:
            raise KeyError(f"{name!r} not in {self.param_names}")
        idx = self.param_names.index(name)
        return float(np.sqrt(self.full_cov[idx, idx]))

    def error_ellipse(self, n_std: float = 1.0) -> tuple[float, float, float]:
        """CRLB uncertainty ellipse as ``(semi_major_m, semi_minor_m, angle_deg)``.

        The ellipse axes are the eigenvectors of ``position_cov``, with semi-axis
        lengths ``n_std * sqrt(eigenvalue)``. ``angle_deg`` is the semi-major axis
        orientation measured counter-clockwise from East, which is what the map layer
        needs to draw it.
        """
        eigvals, eigvecs = np.linalg.eigh(self.position_cov)
        order = np.argsort(eigvals)[::-1]  # major axis first
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        eigvals = np.maximum(eigvals, 0.0)  # clamp tiny negatives from round-off

        semi_major = float(n_std * np.sqrt(eigvals[0]))
        semi_minor = float(n_std * np.sqrt(eigvals[1]))
        angle_deg = float(np.rad2deg(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
        return semi_major, semi_minor, angle_deg


# -- Internal helpers ----------------------------------------------------------

def _invert_fim(
    fim: np.ndarray,
    param_names: tuple[str, ...],
    cond_limit: float,
) -> tuple[np.ndarray, float]:
    """Invert a FIM, raising :class:`SingularFIMError` when it is not trustworthy."""
    if not np.all(np.isfinite(fim)):
        raise SingularFIMError(
            f"FIM over {param_names} contains non-finite entries; check for a target "
            "coincident with an anchor or non-finite inputs"
        )

    if not np.isfinite(cond_limit) or cond_limit <= 1:
        raise ValueError("cond_limit must be finite and greater than one")
    if fim.shape != (len(param_names), len(param_names)) or not np.allclose(fim, fim.T):
        raise ValueError("FIM must be symmetric and match param_names")
    if np.min(np.linalg.eigvalsh(fim)) <= 0:
        raise SingularFIMError("FIM must be positive definite")
    # A raw augmented-FIM condition number is meaningless when coordinates use
    # different units (metres, dBm and a dimensionless beta). East and North,
    # however, share one physical unit, and their relative information is precisely
    # the geometry anisotropy we must retain. Use one common position scale and an
    # individual scale for each heterogeneous nuisance coordinate. This is invariant
    # to metres-vs-kilometres and nuisance unit changes without normalizing away GDOP.
    diag = np.diag(fim)
    if np.any(diag <= 0.0):
        raise SingularFIMError(
            f"FIM over {param_names} has a non-positive information diagonal; "
            "at least one parameter is not locally identifiable"
        )
    scale = np.sqrt(diag)
    scale[0:2] = np.sqrt(np.mean(diag[0:2]))
    fim_normalized = fim / np.outer(scale, scale)
    cond = float(np.linalg.cond(fim_normalized))
    if not np.isfinite(cond) or cond > cond_limit:
        raise SingularFIMError(
            f"FIM over {param_names} is near-singular (condition number "
            f"{cond:.3e} > limit {cond_limit:.1e}); the anchor geometry cannot "
            "identify these parameters - check for too few anchors, near-collinear "
            "anchors, or a nuisance parameter that mimics a position shift",
            condition_number=cond,
        )

    # Invert the normalized system and transform back. This is also substantially
    # more stable than directly inverting a mixed-unit augmented RSSI FIM.
    inv_scale = 1.0 / scale
    cov = inv_scale[:, None] * np.linalg.inv(fim_normalized) * inv_scale[None, :]

    # A valid covariance has a non-negative diagonal. Failing here means the inverse
    # is dominated by round-off even though the condition number looked acceptable.
    if np.any(np.diag(cov) < 0.0):
        raise SingularFIMError(
            f"inverse FIM over {param_names} has negative variance on its diagonal; "
            f"the bound is numerically unreliable (condition number {cond:.3e})",
            condition_number=cond,
        )
    return cov, cond


def _finalize(
    fim: np.ndarray,
    param_names: tuple[str, ...],
    cond_limit: float,
) -> CrlbResult:
    """Invert a FIM and package the position sub-block into a :class:`CrlbResult`.

    Taking ``[0:2, 0:2]`` of the *full* inverse is what makes the augmented case
    correct; see the module docstring.
    """
    full_cov, cond = _invert_fim(fim, param_names, cond_limit)
    position_cov = full_cov[0:2, 0:2]
    rmse_bound = float(np.sqrt(np.trace(position_cov)))
    return CrlbResult(
        position_cov=position_cov,
        rmse_bound_m=rmse_bound,
        fim=fim,
        param_names=param_names,
        condition_number=cond,
        full_cov=full_cov,
    )


def constrained_crlb(
    fim: np.ndarray,
    param_names: tuple[str, ...],
    active: tuple[str, ...] = (),
    cond_limit: float = DEFAULT_COND_LIMIT,
) -> CrlbResult:
    """Active-set local equality-constrained benchmark for pinned box coordinates.

    This is not presented as the formal CRLB of the original inequality-constrained
    estimator, whose boundary distribution is nonregular. It is the local benchmark
    obtained after treating the observed active set as equality constraints.

    When a nuisance parameter is estimated at a *bound* rather than in the interior,
    the ordinary CRLB is the wrong reference. Gorman & Hero (1990) show the constrained
    bound coincides with the unconstrained one only at **regular** points, meaning
    points where no constraint is active. Stoica & Ng (1998) give the form implemented
    here::

        CCRB = U (U^T F U)^-1 U^T,     U spanning null(dg/dtheta), U^T U = I

    For a box constraint the active constraint is simply ``theta_j = c``, whose gradient
    is the unit vector ``e_j``. Its null space is every coordinate *except* ``j``, so
    ``U`` is the identity with column ``j`` deleted and the whole expression collapses
    to something with a clean reading:

        **delete the pinned rows and columns from the FIM, invert what remains, and
        embed the result back with zeros in the pinned positions.**

    The interpretation matters more than the algebra. Pinning a parameter at a bound is
    informationally identical to *knowing* it. So for a joint-bias model with ``b`` active at 0 this
    returns exactly the position-only bound, not the augmented one - the constraint has
    handed back precisely the information that augmentation spent.

    That resolves the corresponding boundary-effect paradox in a joint-bias sweep: the
    measured RMSE sits *below* its augmented bound whenever ``b`` pins, which looks like
    a violated bound and is not one. The augmented bound was simply the wrong reference
    for those trials.

    Two cautions, both real:

    - The estimator is biased at an active bound (the constraint truncates it on one
      side), and this bound - like the ordinary CRLB - is a statement about unbiased
      estimators. Somekh-Baruch et al. (2018) go further: over a compact constrained set
      *no* unbiased estimator exists at all. Treat the result as a **local benchmark,
      not a guaranteed floor**, and see docs/LITERATURE.md for the Lehmann-unbiased
      alternative.
    - Real runs mix pinned and interior trials, so neither this benchmark nor the augmented
      one describes the ensemble on its own; the honest reference is a mixture weighted
      by the pinning rate (see :func:`mixture_bound`).

    Parameters
    ----------
    fim:
        The full FIM over ``param_names``, position first.
    active:
        Names of parameters pinned at a bound. Empty reproduces the ordinary bound
        exactly, which :func:`tests` assert.
    """
    fim = np.atleast_2d(np.asarray(fim, dtype=float))
    unknown = [a for a in active if a not in param_names]
    if unknown:
        raise ValueError(f"active names {unknown} are not in {param_names}")
    if any(a in ("x", "y") for a in active):
        raise ValueError(
            "position coordinates cannot be treated as active box constraints here; "
            "the position sub-block is what the bound reports on"
        )

    if not active:
        return _finalize(fim, param_names, cond_limit)

    keep = [i for i, n in enumerate(param_names) if n not in active]
    kept_names = tuple(param_names[i] for i in keep)
    idx = np.ix_(keep, keep)

    # U^T F U is exactly the FIM restricted to the free coordinates.
    reduced_cov, cond = _invert_fim(fim[idx], kept_names, cond_limit)

    # Embed back: pinned coordinates carry zero variance, since they are held fixed.
    full_cov = np.zeros_like(fim)
    full_cov[idx] = reduced_cov

    position_cov = full_cov[0:2, 0:2]
    return CrlbResult(
        position_cov=position_cov,
        rmse_bound_m=float(np.sqrt(np.trace(position_cov))),
        fim=fim,
        param_names=param_names,
        condition_number=cond,
        full_cov=full_cov,
    )


def mixture_bound(bound_free_m: float, bound_pinned_m: float, pinned_frac: float) -> float:
    """RMS-combine the interior and active-constraint bounds by pinning rate.

    Self & Liang (1987) show that when the true parameter lies on a boundary the MLE's
    limiting law is the projection of a Gaussian onto the feasible set: an atom of
    probability mass *at* the boundary plus a truncated continuous part. An ensemble of
    trials therefore samples two different regimes, and neither single bound describes
    it. Combining them in mean-square, weighted by the observed pinning fraction, is the
    matching reference::

        bound_mix^2 = f * bound_pinned^2 + (1 - f) * bound_free^2

    This is an approximation, not a theorem: it assumes the two regimes are separable
    and each attains its own bound. It is stated here so the sweep has a falsifiable
    prediction to test rather than an unexplained residual, and it should be reported
    as such.
    """
    if not np.all(np.isfinite([bound_free_m, bound_pinned_m])) or min(bound_free_m, bound_pinned_m) < 0:
        raise ValueError("benchmark magnitudes must be finite and non-negative")
    if not 0.0 <= pinned_frac <= 1.0:
        raise ValueError(f"pinned_frac must lie in [0, 1], got {pinned_frac}")
    return float(np.sqrt(
        pinned_frac * bound_pinned_m**2 + (1.0 - pinned_frac) * bound_free_m**2
    ))


def _distances(p: np.ndarray, anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(deltas, distances)`` from anchors to ``p``, validating the inputs."""
    p = np.asarray(p, dtype=float).reshape(-1)
    if p.size != 2:
        raise ValueError(f"p must be a 2D position, got shape {p.shape}")
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if anchors.ndim != 2 or anchors.shape[1] != 2:
        raise ValueError(f"anchors must have shape (N, 2), got {anchors.shape}")
    if not len(anchors) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(anchors)):
        raise ValueError("position and non-empty anchors must be finite")

    deltas = p[None, :] - anchors  # (x - x_i, y - y_i)
    dists = np.linalg.norm(deltas, axis=1)

    if np.any(dists <= MIN_DIST_M):
        raise SingularFIMError(
            "target position coincides with an anchor; the measurement gradient is "
            "undefined there (zero range) so the FIM cannot be formed"
        )
    return deltas, dists


# -- RSSI -----------------------------------------------------------------------

def rssi_fim_position(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_db: float,
    beta: float,
) -> np.ndarray:
    """Position-only 2x2 FIM for the RSSI model (``P0``, ``beta`` known).

    With ``h_i(p) = P0 - 10*beta*log10(d_i(p)/d0)``::

        dh_i/dx = -(10*beta / ln(10)) * (x - x_i) / d_i^2
        dh_i/dy = -(10*beta / ln(10)) * (y - y_i) / d_i^2
        FIM     = sum_i (1/sigma^2) * grad(h_i) @ grad(h_i).T

    Note the bound is independent of ``P0``: a constant offset shifts every
    measurement equally and carries no positional information.
    """
    RssiParams(beta=beta, sigma_db=sigma_db)
    if sigma_db == 0.0:
        raise ValueError("FIM is undefined at zero noise; use sigma_db=1 for geometry information")

    deltas, dists = _distances(p, anchors)
    c = -10.0 * beta / np.log(10.0)
    grads = c * deltas / (dists**2)[:, None]          # (N, 2)
    return (grads.T @ grads) / sigma_db**2


def rssi_fim_augmented(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_db: float,
    beta: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    """Augmented 4x4 FIM for the RSSI model over ``theta = (x, y, P0, beta)``.

    Adds the nuisance columns to the position gradient::

        dh_i/dP0   = 1
        dh_i/dbeta = -10 * log10(d_i / d0)

    Parameter order is ``(x, y, P0, beta)``, position first, so the position
    sub-block of the inverse is the top-left 2x2.
    """
    RssiParams(beta=beta, sigma_db=sigma_db, d0_m=d0_m)
    if sigma_db == 0.0:
        raise ValueError("FIM is undefined at zero noise; use sigma_db=1 for geometry information")

    deltas, dists = _distances(p, anchors)
    c = -10.0 * beta / np.log(10.0)
    dh_dpos = c * deltas / (dists**2)[:, None]        # (N, 2)
    dh_dp0 = np.ones((len(dists), 1))                 # (N, 1)
    dh_dbeta = (-10.0 * np.log10(dists / d0_m))[:, None]

    grads = np.hstack([dh_dpos, dh_dp0, dh_dbeta])    # (N, 4)
    return (grads.T @ grads) / sigma_db**2


def rssi_crlb(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_db: float,
    beta: float,
    joint_p0_beta: bool = False,
    d0_m: float = D0_M,
    cond_limit: float = DEFAULT_COND_LIMIT,
) -> CrlbResult:
    """CRLB for RSSI-based localization.

    Parameters
    ----------
    joint_p0_beta:
        ``False`` (mode 1) treats ``P0``/``beta`` as known and uses the position-only
        FIM. ``True`` builds the augmented 4x4 FIM and returns the position
        sub-block of its full inverse - a *larger* bound, since information is spent
        estimating the nuisance parameters.
    """
    RssiParams(beta=beta, sigma_db=sigma_db, d0_m=d0_m)
    if sigma_db == 0.0:
        reference = rssi_crlb(p, anchors, 1.0, beta, joint_p0_beta, d0_m, cond_limit)
        dim = 4 if joint_p0_beta else 2
        names = ("x", "y", "p0", "beta") if joint_p0_beta else ("x", "y")
        return CrlbResult(
            position_cov=np.zeros((2, 2)),
            rmse_bound_m=0.0,
            fim=reference.fim,
            param_names=names,
            condition_number=reference.condition_number,
            full_cov=np.zeros((dim, dim)),
            benchmark_kind="zero_noise_limit",
            fim_reference_sigma_db=1.0,
        )

    if joint_p0_beta:
        fim = rssi_fim_augmented(p, anchors, sigma_db, beta, d0_m)
        names = ("x", "y", "p0", "beta")
    else:
        fim = rssi_fim_position(p, anchors, sigma_db, beta)
        names = ("x", "y")
    return _finalize(fim, names, cond_limit)


# -- Range ----------------------------------------------------------------------

def range_fim_position(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_d_m: float,
) -> np.ndarray:
    """Position-only 2x2 FIM for the range model (bias ``b`` known/zero).

    With ``h_i(p) = d_i(p)``::

        dh_i/dx = (x - x_i) / d_i
        dh_i/dy = (y - y_i) / d_i
        FIM     = sum_i (1/sigma_d^2) * grad(h_i) @ grad(h_i).T

    The gradient rows are unit bearing vectors, so this FIM is a pure geometry
    quantity: it depends on the *directions* to the anchors, not the distances.
    """
    if sigma_d_m <= 0.0 or not np.isfinite(sigma_d_m):
        raise ValueError(f"sigma_d_m must be positive, got {sigma_d_m}")

    deltas, dists = _distances(p, anchors)
    grads = deltas / dists[:, None]                   # (N, 2) unit bearings
    return (grads.T @ grads) / sigma_d_m**2


def range_fim_augmented(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_d_m: float,
) -> np.ndarray:
    """Augmented 3x3 FIM for the range model over ``theta = (x, y, b)``.

    Adds the bias column ``dh_i/db = 1`` (constant, since ``h_i = d_i(p) + b``).
    Parameter order is ``(x, y, b)``, position first.
    """
    if sigma_d_m <= 0.0 or not np.isfinite(sigma_d_m):
        raise ValueError(f"sigma_d_m must be positive, got {sigma_d_m}")

    deltas, dists = _distances(p, anchors)
    dh_dpos = deltas / dists[:, None]                 # (N, 2)
    dh_db = np.ones((len(dists), 1))                  # (N, 1)

    grads = np.hstack([dh_dpos, dh_db])               # (N, 3)
    return (grads.T @ grads) / sigma_d_m**2


def range_crlb(
    p: np.ndarray,
    anchors: np.ndarray,
    sigma_d_m: float,
    joint_bias: bool = False,
    cond_limit: float = DEFAULT_COND_LIMIT,
) -> CrlbResult:
    """CRLB for range-based localization.

    Parameters
    ----------
    joint_bias:
        ``False`` fixes ``b = 0`` and uses the position-only FIM. ``True``
        builds the augmented 3x3 FIM and returns the position sub-block of
        its full inverse.

    Notes
    -----
    Neither bound depends on the *value* of ``b``: the bias enters the measurement
    mean additively, so its gradient is the constant 1 regardless of magnitude. A
    larger ``b_true`` therefore does not loosen the mode-4 bound - it only makes
    a fixed-zero-bias model, whose model is then wrong, biased and no longer subject to the
    unbiased-estimator CRLB at all.
    """
    if joint_bias:
        fim = range_fim_augmented(p, anchors, sigma_d_m)
        names = ("x", "y", "b")
    else:
        fim = range_fim_position(p, anchors, sigma_d_m)
        names = ("x", "y")
    return _finalize(fim, names, cond_limit)
