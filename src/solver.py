"""Scaled IPOPT estimators for RSSI and range localization.

Modes 1/3 estimate position with fixed nuisance parameters; modes 2/4 also estimate
``(P0, beta)`` or common range bias ``b``. Exact derivatives are the default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal

import numpy as np

import cyipopt

from .geometry import DEFAULT_GEO, GeoConfig
from .propagation import (
    D0_M,
    DEFAULT_BETA,
    DEFAULT_P0_DBM,
    MeasurementConfig,
)

# -- Mode constants -------------------------------------------------------------

MODE_RSSI_UNCONSTRAINED = 1
MODE_RSSI_CONSTRAINED = 2
MODE_RANGE_UNCONSTRAINED = 3
MODE_RANGE_CONSTRAINED = 4

ALL_MODES = (
    MODE_RSSI_UNCONSTRAINED,
    MODE_RSSI_CONSTRAINED,
    MODE_RANGE_UNCONSTRAINED,
    MODE_RANGE_CONSTRAINED,
)

MODE_LABELS = {
    MODE_RSSI_UNCONSTRAINED: "RSSI / unconstrained",
    MODE_RSSI_CONSTRAINED: "RSSI / constrained",
    MODE_RANGE_UNCONSTRAINED: "Distance / unconstrained",
    MODE_RANGE_CONSTRAINED: "Distance / constrained",
}

#: Modes driven by RSSI data (as opposed to range data).
RSSI_MODES = (MODE_RSSI_UNCONSTRAINED, MODE_RSSI_CONSTRAINED)
#: Modes that jointly estimate a nuisance parameter and apply bounds.
CONSTRAINED_MODES = (MODE_RSSI_CONSTRAINED, MODE_RANGE_CONSTRAINED)

# -- Bound defaults -------------------------------------------------------------

#: Half-width of the P0 search interval, dB. The nominal macro-cell reference power
#: is ~-30 dBm at 1 m; +/-15 dB brackets the realistic spread of transmit powers and
#: antenna gains across sites without letting P0 wander so far that it trades off
#: freely against beta (the two are strongly correlated - see the augmented CRLB).
DEFAULT_P0_HALF_WIDTH_DB = 15.0

#: Path-loss exponent bounds. 2.5 is near free-space-plus-a-bit; 4.5 covers
#: dense-urban/NLOS propagation. Standard urban macro-cell range.
DEFAULT_BETA_BOUNDS = (2.5, 4.5)

#: Upper bound on the NLOS range bias, metres. At a 20 km map scale with ~30 m
#: ranging noise, 50 m of excess path length is a realistic worst-case NLOS delay.
#: The lower bound is 0 by physics: NLOS always *adds* path length.
DEFAULT_B_MAX_M = 50.0

#: Numerical floor on distance, metres. Keeps log10(d) and 1/d finite if the solver
#: steps onto an anchor; well below any physically meaningful position error.
MIN_DIST_M = 1e-6

#: IPOPT statuses meaning "converged". 0 = optimal, 1 = solved to acceptable level.
_CONVERGED_STATUSES = frozenset({0, 1})


@dataclass(frozen=True)
class SolverConfig:
    """Statistical design, bounds, loss, and IPOPT options."""

    mode: int = MODE_RSSI_UNCONSTRAINED
    geo: GeoConfig = field(default_factory=lambda: DEFAULT_GEO)

    p0_nominal_dbm: float = DEFAULT_P0_DBM
    beta_nominal: float = DEFAULT_BETA
    b_fixed_m: float = 0.0

    p0_half_width_db: float = DEFAULT_P0_HALF_WIDTH_DB
    beta_bounds: tuple[float, float] = DEFAULT_BETA_BOUNDS
    b_max_m: float = DEFAULT_B_MAX_M

    # Orthogonal design controls. ``None`` preserves the historical mode mapping:
    # modes 1/3 have unbounded position, modes 2/4 use the city box.  Keeping this
    # independent from nuisance estimation makes factorial experiments possible
    # without inventing another collection of opaque mode numbers.
    position_bounded: bool | None = None
    nuisance_bounded: bool = True

    # Constrained modes can be screened either with nuisance variables held at their
    # initial nominal values (the historical behaviour) or analytically profiled out.
    # Profiling scores a position by the best objective it can actually attain and
    # prevents a wrong nominal nuisance value from distorting the survivor ranking.
    screening_nuisance: Literal["profiled", "nominal"] = "profiled"

    # These NLPs have only 2--4 variables, so the exact analytic Hessian is cheap.
    loss: Literal["squared", "huber"] = "squared"
    huber_delta_sigma: float = 1.5

    # KKT tolerance on the affinely scaled problem. It is far tighter than the
    # statistical error scale and passes the zero-noise recovery gate.
    tol: float = 1e-6
    max_iter: int = 500
    print_level: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ALL_MODES:
            raise ValueError(f"mode must be one of {ALL_MODES}, got {self.mode}")
        lo, hi = self.beta_bounds
        if not 0.0 < lo < hi:
            raise ValueError(f"beta_bounds must satisfy 0 < lo < hi, got {self.beta_bounds}")
        if self.b_max_m < 0.0:
            raise ValueError(f"b_max_m must be non-negative, got {self.b_max_m}")
        if self.p0_half_width_db < 0.0:
            raise ValueError("p0_half_width_db must be non-negative")
        if not np.isfinite(self.b_fixed_m):
            raise ValueError(f"b_fixed_m must be finite, got {self.b_fixed_m}")
        if self.screening_nuisance not in ("profiled", "nominal"):
            raise ValueError(
                "screening_nuisance must be 'profiled' or 'nominal', got "
                f"{self.screening_nuisance!r}"
            )
        if self.loss not in ("squared", "huber"):
            raise ValueError(f"loss must be 'squared' or 'huber', got {self.loss!r}")
        if self.huber_delta_sigma <= 0.0 or not np.isfinite(self.huber_delta_sigma):
            raise ValueError(
                "huber_delta_sigma must be positive and finite, got "
                f"{self.huber_delta_sigma}"
            )

    # -- Derived descriptors ----------------------------------------------------

    @property
    def uses_rssi(self) -> bool:
        """True when this mode consumes RSSI data (modes 1-2)."""
        return self.mode in RSSI_MODES

    @property
    def is_constrained(self) -> bool:
        """Backward-compatible alias for :attr:`estimates_nuisance`.

        Historically this property conflated nuisance estimation with the presence
        of bounds. New code should use :attr:`estimates_nuisance`,
        :attr:`uses_position_bounds`, or :attr:`uses_nuisance_bounds` explicitly.
        """
        return self.mode in CONSTRAINED_MODES

    @property
    def estimates_nuisance(self) -> bool:
        """Whether the decision vector includes propagation/range nuisance terms."""
        return self.mode in CONSTRAINED_MODES

    @property
    def uses_position_bounds(self) -> bool:
        """Whether ``(x, y)`` is restricted to the configured geographic box."""
        if self.position_bounded is not None:
            return self.position_bounded
        return self.mode in CONSTRAINED_MODES

    @property
    def uses_nuisance_bounds(self) -> bool:
        """Whether jointly estimated nuisance variables use their physical boxes."""
        return self.estimates_nuisance and self.nuisance_bounded

    @property
    def label(self) -> str:
        """Human-readable mode name."""
        return MODE_LABELS[self.mode]

    @property
    def n_vars(self) -> int:
        """Dimension of the decision vector: 2, 4 (mode 2) or 3 (mode 4)."""
        if self.mode == MODE_RSSI_CONSTRAINED:
            return 4
        if self.mode == MODE_RANGE_CONSTRAINED:
            return 3
        return 2

    @property
    def var_names(self) -> tuple[str, ...]:
        """Decision-variable names, position first (matches the CRLB ordering)."""
        if self.mode == MODE_RSSI_CONSTRAINED:
            return ("x", "y", "p0", "beta")
        if self.mode == MODE_RANGE_CONSTRAINED:
            return ("x", "y", "b")
        return ("x", "y")

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Decision-variable bounds as ``(lower, upper)`` arrays.

        Unconstrained modes get infinite position bounds - genuinely unconstrained,
        as specified, so the solver may leave the map. Constrained modes get the
        configured box plus the nuisance bounds.
        """
        if self.uses_position_bounds:
            lo = list(self.geo.lower_bounds)
            hi = list(self.geo.upper_bounds)
        else:
            lo = [-np.inf, -np.inf]
            hi = [np.inf, np.inf]

        if self.mode == MODE_RSSI_CONSTRAINED:
            if self.uses_nuisance_bounds:
                lo += [self.p0_nominal_dbm - self.p0_half_width_db, self.beta_bounds[0]]
                hi += [self.p0_nominal_dbm + self.p0_half_width_db, self.beta_bounds[1]]
            else:
                lo += [-np.inf, -np.inf]
                hi += [np.inf, np.inf]
        elif self.mode == MODE_RANGE_CONSTRAINED:
            if self.uses_nuisance_bounds:
                lo += [0.0]
                hi += [self.b_max_m]
            else:
                lo += [-np.inf]
                hi += [np.inf]
        return np.array(lo, dtype=float), np.array(hi, dtype=float)


@dataclass(frozen=True)
class SolveResult:
    """Position, nuisance estimates, objective, and IPOPT termination metadata."""

    position: np.ndarray
    objective: float
    converged: bool
    status: int
    status_msg: str
    params: dict[str, float]
    mode: int
    x0: np.ndarray
    n_iter: int = -1
    n_objective_evals: int = -1
    n_gradient_evals: int = -1
    runtime_s: float = float("nan")

    @property
    def label(self) -> str:
        """Human-readable mode name."""
        return MODE_LABELS[self.mode]

    def error_vs(self, p_true: np.ndarray) -> float:
        """Euclidean position error against a known ground truth, in metres."""
        return float(np.linalg.norm(self.position - np.asarray(p_true, dtype=float)))


# -- Objective and derivatives --------------------------------------------------


def _loss_terms(
    resid: np.ndarray,
    sigma: float,
    cfg: SolverConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-observation ``(rho, psi, psi_prime)`` in standardized units.

    ``psi = d rho(u)/du`` and ``psi_prime = d psi/du`` for ``u=resid/sigma``.
    The Huber convention matches squared loss inside the threshold:
    ``rho=u^2`` and ``psi=2u``. At the measure-zero kink, zero curvature is the
    conservative generalized-Hessian choice used by IPOPT.
    """
    u = np.asarray(resid, dtype=float) / sigma
    if cfg.loss == "squared":
        return u**2, 2.0 * u, np.full_like(u, 2.0)
    delta = cfg.huber_delta_sigma
    abs_u = np.abs(u)
    inside = abs_u <= delta
    rho = np.where(inside, u**2, 2.0 * delta * abs_u - delta**2)
    psi = 2.0 * np.clip(u, -delta, delta)
    psi_prime = np.where(abs_u < delta, 2.0, 0.0)
    return rho, psi, psi_prime

def _unpack(theta: np.ndarray, cfg: SolverConfig) -> tuple[np.ndarray, float, float, float]:
    """Split a decision vector into ``(position, p0, beta, b)``.

    Parameters not free in the active mode are filled from the configured nominals
    (``p0``/``beta``) or from zero (``b``), so the objective code below is mode-agnostic.
    """
    p = theta[0:2]
    p0, beta, b = cfg.p0_nominal_dbm, cfg.beta_nominal, cfg.b_fixed_m
    if cfg.mode == MODE_RSSI_CONSTRAINED:
        p0, beta = float(theta[2]), float(theta[3])
    elif cfg.mode == MODE_RANGE_CONSTRAINED:
        b = float(theta[2])
    return p, p0, beta, b


def _validate_scales(sigma: float, d0_m: float) -> None:
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be positive and finite, got {sigma}")
    if d0_m <= 0.0 or not np.isfinite(d0_m):
        raise ValueError(f"d0_m must be positive and finite, got {d0_m}")


def _model_terms(
    theta: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    d0_m: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return measurement mean, Jacobian, and optionally per-link Hessians."""
    p, p0, beta, b = _unpack(np.asarray(theta, dtype=float), cfg)
    q = p[None, :] - np.asarray(anchors, dtype=float)
    raw_d = np.linalg.norm(q, axis=1)
    active = raw_d > MIN_DIST_M
    d = np.maximum(raw_d, MIN_DIST_M)
    n_obs, n_vars = len(d), cfg.n_vars

    if cfg.uses_rssi:
        k = 10.0 / np.log(10.0)
        log_d = np.log(d / d0_m)
        pred = p0 - k * beta * log_d
    else:
        pred = d + b
    if order == 0:
        return pred, None, None

    jac = np.zeros((n_obs, n_vars), dtype=float)
    if cfg.uses_rssi:
        jac[:, :2] = -k * beta * q / d[:, None] ** 2
        if cfg.mode == MODE_RSSI_CONSTRAINED:
            jac[:, 2] = 1.0
            jac[:, 3] = -k * log_d
    else:
        jac[:, :2] = q / d[:, None]
        if cfg.mode == MODE_RANGE_CONSTRAINED:
            jac[:, 2] = 1.0
    jac[~active, :2] = 0.0
    if order == 1:
        return pred, jac, None

    mean_hess = np.zeros((n_obs, n_vars, n_vars), dtype=float)
    qq = q[:, :, None] * q[:, None, :]
    if cfg.uses_rssi:
        d2 = d**2
        mean_hess[:, :2, :2] = -k * beta * (
            np.eye(2)[None, :, :] / d2[:, None, None]
            - 2.0 * qq / d2[:, None, None] ** 2
        )
        if cfg.mode == MODE_RSSI_CONSTRAINED:
            cross = -k * q / d2[:, None]
            mean_hess[:, :2, 3] = cross
            mean_hess[:, 3, :2] = cross
    else:
        mean_hess[:, :2, :2] = (
            np.eye(2)[None, :, :] / d[:, None, None]
            - qq / d[:, None, None] ** 3
        )
    mean_hess[~active, :2, :] = 0.0
    mean_hess[~active, :, :2] = 0.0
    return pred, jac, mean_hess


def objective(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> float:
    """Noise-standardized residual objective for the active mode.

    ``sigma`` is ``sigma_db`` for the RSSI modes and ``sigma_d_m`` for the range
    modes. ``cfg.loss='squared'`` gives weighted SSE; ``'huber'`` gives its robust
    piecewise-quadratic alternative. Exposed publicly so screening and IPOPT always
    evaluate the same statistical criterion.
    """
    _validate_scales(sigma, d0_m)
    pred, _, _ = _model_terms(theta, anchors, cfg, d0_m, order=0)
    resid = z - pred
    rho, _, _ = _loss_terms(resid, sigma, cfg)
    return float(np.sum(rho))


def gradient(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    """Analytic gradient of :func:`objective`."""
    _validate_scales(sigma, d0_m)
    pred, jac, _ = _model_terms(theta, anchors, cfg, d0_m, order=1)
    resid = z - pred
    _, psi, _ = _loss_terms(resid, sigma, cfg)
    return -(psi @ jac) / sigma


def hessian(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    """Exact objective Hessian in physical parameter units."""
    _validate_scales(sigma, d0_m)
    pred, jac, mean_hess = _model_terms(theta, anchors, cfg, d0_m, order=2)
    _, psi, psi_prime = _loss_terms(np.asarray(z) - pred, sigma, cfg)
    gauss_newton = np.einsum("i,ij,ik->jk", psi_prime / sigma**2, jac, jac)
    residual_curvature = np.einsum("i,ijk->jk", psi / sigma, mean_hess)
    return gauss_newton - residual_curvature


#: Floor on any scaling divisor, so a degenerate bound interval (e.g. ``b_max = 0``)
#: cannot produce a divide-by-zero in the affine scaling map.
_MIN_SCALE = 1e-9


def _problem_scale_center(cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return ``scale, center`` for ``theta_real = center + scale*theta_scaled``."""
    geo = cfg.geo
    scale = [geo.extent_e_m / 2.0, geo.extent_n_m / 2.0]
    center = [0.0, 0.0]  # the ENU box is centred on the origin by construction

    if cfg.mode == MODE_RSSI_CONSTRAINED:
        beta_lo, beta_hi = cfg.beta_bounds
        scale += [cfg.p0_half_width_db, (beta_hi - beta_lo) / 2.0]
        center += [cfg.p0_nominal_dbm, (beta_lo + beta_hi) / 2.0]
    elif cfg.mode == MODE_RANGE_CONSTRAINED:
        scale += [cfg.b_max_m / 2.0]
        center += [cfg.b_max_m / 2.0]

    scale_arr = np.maximum(np.array(scale, dtype=float), _MIN_SCALE)
    return scale_arr, np.array(center, dtype=float)


class _LocalizationProblem:
    """Expose the scaled, bounds-only NLP to cyipopt."""

    def __init__(
        self,
        z: np.ndarray,
        anchors: np.ndarray,
        cfg: SolverConfig,
        sigma: float,
        d0_m: float,
        scale: np.ndarray,
        center: np.ndarray,
    ) -> None:
        self._z = z
        self._anchors = anchors
        self._cfg = cfg
        self._sigma = sigma
        self._d0 = d0_m
        self._scale = scale
        self._center = center
        self.n_iter = 0
        self.n_objective_evals = 0
        self.n_gradient_evals = 0

    def to_real(self, theta_scaled: np.ndarray) -> np.ndarray:
        """Map a scaled decision vector back to real units."""
        return self._center + self._scale * np.asarray(theta_scaled, dtype=float)

    def objective(self, theta_scaled: np.ndarray) -> float:
        self.n_objective_evals += 1
        return objective(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )

    def gradient(self, theta_scaled: np.ndarray) -> np.ndarray:
        self.n_gradient_evals += 1
        # Chain rule through the affine map: d/d(scaled) = d/d(real) * scale.
        grad_real = gradient(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )
        return grad_real * self._scale

    def hessianstructure(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower-triangular sparsity requested by cyipopt."""
        return np.tril_indices(self._cfg.n_vars)

    def hessian(
        self,
        theta_scaled: np.ndarray,
        lagrange: np.ndarray,
        obj_factor: float,
    ) -> np.ndarray:
        """Exact scaled Hessian of the Lagrangian in IPOPT's packed ordering."""
        del lagrange  # m=0: there are no general constraint Hessians.
        hess_real = hessian(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )
        hess_scaled = self._scale[:, None] * hess_real * self._scale[None, :]
        return float(obj_factor) * hess_scaled[np.tril_indices(self._cfg.n_vars)]

    def intermediate(self, *args: Any) -> bool:
        """Capture IPOPT's iteration count while allowing optimization to continue."""
        if len(args) > 1:
            self.n_iter = int(args[1])
        return True


# -- Public entry point ----------------------------------------------------------

def default_x0(cfg: SolverConfig, anchors: np.ndarray) -> np.ndarray:
    """Anchor centroid plus nominal nuisance values."""
    centroid = np.mean(np.atleast_2d(anchors), axis=0)
    if cfg.mode == MODE_RSSI_CONSTRAINED:
        return np.array([centroid[0], centroid[1], cfg.p0_nominal_dbm, cfg.beta_nominal])
    if cfg.mode == MODE_RANGE_CONSTRAINED:
        return np.array([centroid[0], centroid[1], 0.0])
    return centroid.astype(float)


def solve_localization(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    x0: np.ndarray | None = None,
) -> SolveResult:
    """Solve one localization problem; a 2D ``x0`` gets nominal nuisance values."""
    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if anchors.shape[1] != 2:
        raise ValueError(f"anchors must have shape (N, 2), got {anchors.shape}")
    if z.shape[0] != anchors.shape[0]:
        raise ValueError(
            f"measurement count {z.shape[0]} does not match anchor count {anchors.shape[0]}"
        )
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(anchors)):
        raise ValueError("measurements and anchors must contain only finite values")
    min_required = max(3, cfg.n_vars)
    if len(anchors) < min_required:
        raise ValueError(
            f"mode {cfg.mode} needs at least {min_required} measurements for its "
            f"{cfg.n_vars} decision variables, got {len(anchors)}"
        )

    sigma = meas_cfg.rssi.sigma_db if cfg.uses_rssi else meas_cfg.range_.sigma_d_m
    d0_m = meas_cfg.rssi.d0_m
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError(f"measurement sigma must be positive and finite, got {sigma}")
    if d0_m <= 0.0 or not np.isfinite(d0_m):
        raise ValueError(f"RSSI reference distance must be positive and finite, got {d0_m}")

    # Accept a bare 2D position and pad it out to the full decision vector.
    if x0 is None:
        theta0 = default_x0(cfg, anchors)
    else:
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        if x0.size == 2 and cfg.n_vars > 2:
            theta0 = default_x0(cfg, anchors)
            theta0[0:2] = x0
        elif x0.size == cfg.n_vars:
            theta0 = x0.copy()
        else:
            raise ValueError(
                f"x0 must have size 2 or {cfg.n_vars} for mode {cfg.mode}, got {x0.size}"
            )

    lb, ub = cfg.bounds()
    # IPOPT requires a feasible starting point; a candidate on the box edge (or a
    # nominal outside the nuisance bounds) would otherwise be rejected outright.
    theta0 = np.clip(theta0, lb, ub)

    # Solve the affinely-scaled problem (see _problem_scale_center for why).
    scale, center = _problem_scale_center(cfg)
    problem_obj = _LocalizationProblem(z, anchors, cfg, sigma, d0_m, scale, center)

    theta0_scaled = (theta0 - center) / scale
    lb_scaled = np.where(np.isfinite(lb), (lb - center) / scale, -np.inf)
    ub_scaled = np.where(np.isfinite(ub), (ub - center) / scale, np.inf)

    problem = cyipopt.Problem(
        n=cfg.n_vars,
        m=0,
        problem_obj=problem_obj,
        lb=lb_scaled,
        ub=ub_scaled,
    )
    problem.add_option("print_level", int(cfg.print_level))
    problem.add_option("sb", "yes")                              # suppress banner
    problem.add_option("tol", float(cfg.tol))
    problem.add_option("max_iter", int(cfg.max_iter))
    # IPOPT's default gradient-based NLP scaling is deliberately left ON. The two
    # scalings do different jobs and compose: the manual affine map above fixes the
    # *conditioning* (curvature O(1) instead of ~1e-7), while IPOPT's scaling sets
    # the reference for the convergence test, making `tol` effectively relative to
    # the gradient at x0. Disabling it turns `tol` into an absolute test on a
    # gradient whose float64 round-off floor sits near 1e-10, so IPOPT grinds to
    # max_iter at points that are already optimal to within microns.

    started = perf_counter()
    theta_scaled, info = problem.solve(theta0_scaled)
    runtime_s = perf_counter() - started
    theta_opt = problem_obj.to_real(theta_scaled)

    status = int(info["status"])
    msg = info["status_msg"]
    if isinstance(msg, bytes):
        msg = msg.decode("utf-8", errors="replace")

    params: dict[str, float] = {}
    if cfg.mode == MODE_RSSI_CONSTRAINED:
        params = {"p0": float(theta_opt[2]), "beta": float(theta_opt[3])}
    elif cfg.mode == MODE_RANGE_CONSTRAINED:
        params = {"b": float(theta_opt[2])}

    return SolveResult(
        position=theta_opt[0:2].copy(),
        objective=float(info["obj_val"]),
        converged=status in _CONVERGED_STATUSES,
        status=status,
        status_msg=msg.strip(),
        params=params,
        mode=cfg.mode,
        x0=theta0.copy(),
        n_iter=problem_obj.n_iter,
        n_objective_evals=problem_obj.n_objective_evals,
        n_gradient_evals=problem_obj.n_gradient_evals,
        runtime_s=runtime_s,
    )
