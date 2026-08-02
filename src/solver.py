"""IPOPT solver: four localization modes over the two measurement models.

The four modes are the cross product of {RSSI, range} x {unconstrained, constrained}:

===== ========= ============================== ==================================
Mode  Data      Free variables                  Bounds
===== ========= ============================== ==================================
1     RSSI      ``(x, y)``                      none
2     RSSI      ``(x, y, P0, beta)``            box + P0 range + beta in [2.5, 4.5]
3     range     ``(x, y)``                      none (bias fixed at 0)
4     range     ``(x, y, b)``                   box + ``b`` in [0, b_max]
===== ========= ============================== ==================================

Both constrained modes jointly estimate a *bounded nuisance parameter* alongside
position - they are not merely the unconstrained objective with a box bolted on.
That structural parallel is the point: mode 2 recovers unknown propagation
parameters, mode 4 recovers an unknown NLOS range bias, and in both cases the price
is a looser CRLB (see :mod:`src.crlb`).

Objectives are the noise-weighted sums of squared residuals from the module
docstring of :mod:`src.propagation`::

    modes 1/2:  sum_i [RSSI_i - (P0 - 10*beta*log10(d_i/d0))]^2 / sigma^2
    modes 3/4:  sum_i [z_i - (d_i + b)]^2 / sigma_d^2

Analytic gradients are supplied to IPOPT; the Hessian is left to L-BFGS
(``hessian_approximation='limited-memory'``). For a 2-4 variable least-squares
problem the quasi-Newton Hessian converges in a handful of iterations, and it keeps
the code honest - a hand-written Hessian is a large surface for exactly the kind of
silent sign error that this project's zero-noise tests exist to catch.

**Problem scaling.** The raw problem is badly scaled: positions live at ~10^4 m
while the weighted residuals are O(1), so the objective curvature with respect to a
position coordinate is ~1e-7. L-BFGS initialised with the identity then takes steps
the size of the gradient (a few cm) and crawls across an effectively flat landscape -
exactly the "maximum iterations exceeded" failure the Monte Carlo CRLB test caught.
Every decision variable is therefore mapped to roughly [-1, 1] before being handed
to IPOPT (see :func:`_problem_scale_center`), which makes the curvature O(1) and
convergence robust. The public :func:`objective`/:func:`gradient` stay in real
units; the scaling is an internal affine map ``theta_real = center + scale * theta_scaled``.

Solver backend: **cyipopt** (verified working in this environment). No pyomo
fallback path is active; if cyipopt were unavailable the import below fails loudly
rather than silently degrading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
_MIN_DIST_M = 1e-6

#: IPOPT statuses meaning "converged". 0 = optimal, 1 = solved to acceptable level.
_CONVERGED_STATUSES = frozenset({0, 1})


@dataclass(frozen=True)
class SolverConfig:
    """Solver mode, bounds and IPOPT tuning knobs.

    Attributes
    ----------
    mode:
        One of :data:`ALL_MODES`.
    geo:
        Supplies the position box used by the constrained modes.
    p0_nominal_dbm, beta_nominal:
        Values held *fixed* in mode 1, and used as the initial guess in mode 2.
    p0_half_width_db, beta_bounds, b_max_m:
        Bounds for the jointly-estimated nuisance parameters.
    tol, max_iter, print_level:
        Passed through to IPOPT. ``print_level=0`` keeps the solver quiet, which
        matters when the pipeline runs dozens of solves.
    """

    mode: int = MODE_RSSI_UNCONSTRAINED
    geo: GeoConfig = field(default_factory=lambda: DEFAULT_GEO)

    p0_nominal_dbm: float = DEFAULT_P0_DBM
    beta_nominal: float = DEFAULT_BETA

    p0_half_width_db: float = DEFAULT_P0_HALF_WIDTH_DB
    beta_bounds: tuple[float, float] = DEFAULT_BETA_BOUNDS
    b_max_m: float = DEFAULT_B_MAX_M

    # The KKT-error tolerance handed to IPOPT on the *scaled* problem. Loosened
    # from 1e-8 after the Monte Carlo suite showed that the L-BFGS Hessian
    # approximation (limited-memory, deliberately used per the spec) cannot drive
    # the scaled KKT error to 1e-8 in the flat valleys of this least-squares
    # objective: it stagnates at the same objective value without formally
    # converging, despite the solution being statistically indistinguishable from
    # the optimum (a single mode-4 trial at tol=1e-8 exhibited this on a 300 m-
    # jittered start). 1e-6 is still ~10^3 tighter than the ~20 m (range) and ~1 km
    # (RSSI) CRLB bounds this solver is judged against, and well inside the 1e-3 m
    # zero-noise recovery gate — it costs nothing measurable while making the
    # convergence flag reliable across the full jittered-start Monte Carlo.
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

    # -- Derived descriptors ----------------------------------------------------

    @property
    def uses_rssi(self) -> bool:
        """True when this mode consumes RSSI data (modes 1-2)."""
        return self.mode in RSSI_MODES

    @property
    def is_constrained(self) -> bool:
        """True when this mode jointly estimates a bounded nuisance (modes 2, 4)."""
        return self.mode in CONSTRAINED_MODES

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
        if not self.is_constrained:
            return (
                np.full(self.n_vars, -np.inf),
                np.full(self.n_vars, np.inf),
            )

        lo = list(self.geo.lower_bounds)
        hi = list(self.geo.upper_bounds)
        if self.mode == MODE_RSSI_CONSTRAINED:
            lo += [self.p0_nominal_dbm - self.p0_half_width_db, self.beta_bounds[0]]
            hi += [self.p0_nominal_dbm + self.p0_half_width_db, self.beta_bounds[1]]
        else:  # MODE_RANGE_CONSTRAINED
            lo += [0.0]
            hi += [self.b_max_m]
        return np.array(lo, dtype=float), np.array(hi, dtype=float)


@dataclass(frozen=True)
class SolveResult:
    """Outcome of one IPOPT solve.

    Attributes
    ----------
    position:
        Estimated ``(x, y)`` in ENU metres.
    objective:
        Final weighted sum-of-squares objective value.
    converged:
        True when IPOPT reported optimal or acceptable termination.
    status, status_msg:
        Raw IPOPT status code and message.
    params:
        Estimated nuisance parameters, by name. ``{"p0", "beta"}`` for mode 2,
        ``{"b"}`` for mode 4, empty for the unconstrained modes.
    mode, x0, n_iter:
        Provenance: which mode ran, from which starting point.
    """

    position: np.ndarray
    objective: float
    converged: bool
    status: int
    status_msg: str
    params: dict[str, float]
    mode: int
    x0: np.ndarray
    n_iter: int = -1

    @property
    def label(self) -> str:
        """Human-readable mode name."""
        return MODE_LABELS[self.mode]

    def error_vs(self, p_true: np.ndarray) -> float:
        """Euclidean position error against a known ground truth, in metres."""
        return float(np.linalg.norm(self.position - np.asarray(p_true, dtype=float)))


# -- Objective and gradient ------------------------------------------------------

def _unpack(theta: np.ndarray, cfg: SolverConfig) -> tuple[np.ndarray, float, float, float]:
    """Split a decision vector into ``(position, p0, beta, b)``.

    Parameters not free in the active mode are filled from the configured nominals
    (``p0``/``beta``) or from zero (``b``), so the objective code below is mode-agnostic.
    """
    p = theta[0:2]
    p0, beta, b = cfg.p0_nominal_dbm, cfg.beta_nominal, 0.0
    if cfg.mode == MODE_RSSI_CONSTRAINED:
        p0, beta = float(theta[2]), float(theta[3])
    elif cfg.mode == MODE_RANGE_CONSTRAINED:
        b = float(theta[2])
    return p, p0, beta, b


def objective(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> float:
    """Weighted sum of squared residuals for the active mode.

    ``sigma`` is ``sigma_db`` for the RSSI modes and ``sigma_d_m`` for the range
    modes. Exposed publicly because :mod:`src.candidates` evaluates exactly this
    function during the prescreen - the screening cost and the solver objective must
    be the same quantity for the top-30 filter to mean anything.
    """
    theta = np.asarray(theta, dtype=float)
    p, p0, beta, b = _unpack(theta, cfg)

    d = np.linalg.norm(anchors - p, axis=1)
    d = np.maximum(d, _MIN_DIST_M)

    if cfg.uses_rssi:
        pred = p0 - 10.0 * beta * np.log10(d / d0_m)
    else:
        pred = d + b

    resid = z - pred
    return float(np.sum(resid**2) / sigma**2)


def gradient(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    """Analytic gradient of :func:`objective` wrt the active decision vector.

    For ``f = sum_i r_i^2 / sigma^2`` with ``r_i = z_i - h_i(theta)``::

        df/dtheta = -2/sigma^2 * sum_i r_i * dh_i/dtheta

    The ``dh_i/dtheta`` terms are exactly the ones the CRLB uses (:mod:`src.crlb`),
    which is a useful cross-check: a sign error here would show up as the zero-noise
    recovery test failing while the CRLB test still passes.
    """
    theta = np.asarray(theta, dtype=float)
    p, p0, beta, b = _unpack(theta, cfg)

    deltas = p[None, :] - anchors                      # (x - x_i, y - y_i)
    d = np.linalg.norm(deltas, axis=1)
    d = np.maximum(d, _MIN_DIST_M)

    if cfg.uses_rssi:
        pred = p0 - 10.0 * beta * np.log10(d / d0_m)
        c = -10.0 * beta / np.log(10.0)
        dh_dpos = c * deltas / (d**2)[:, None]         # (N, 2)
    else:
        pred = d + b
        dh_dpos = deltas / d[:, None]                  # (N, 2) unit bearings

    resid = z - pred
    w = -2.0 / sigma**2

    grad = np.empty(cfg.n_vars, dtype=float)
    grad[0:2] = w * (resid @ dh_dpos)

    if cfg.mode == MODE_RSSI_CONSTRAINED:
        grad[2] = w * np.sum(resid * 1.0)                          # dh/dP0 = 1
        grad[3] = w * np.sum(resid * (-10.0 * np.log10(d / d0_m)))  # dh/dbeta
    elif cfg.mode == MODE_RANGE_CONSTRAINED:
        grad[2] = w * np.sum(resid * 1.0)                          # dh/db = 1
    return grad


#: Floor on any scaling divisor, so a degenerate bound interval (e.g. ``b_max = 0``)
#: cannot produce a divide-by-zero in the affine scaling map.
_MIN_SCALE = 1e-9


def _problem_scale_center(cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-variable ``(scale, center)`` mapping real units to a well-scaled problem.

    Each decision variable is centred on its bound interval and divided by that
    interval's half-width, so the scaled variable lives in roughly ``[-1, 1]``::

        theta_real = center + scale * theta_scaled

    Position uses the bounding-box half-extent as its scale even in the
    unconstrained modes: those have no bounds, but the box is still the natural
    length scale of the problem, and scaling is about conditioning rather than
    feasibility. See the module docstring for why this matters.
    """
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
    """cyipopt problem adapter. Unconstrained NLP: bounds only, no constraint rows.

    Presents the *scaled* problem to IPOPT while evaluating the objective and
    gradient in real units, so the maths stays readable and testable.
    """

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

    def to_real(self, theta_scaled: np.ndarray) -> np.ndarray:
        """Map a scaled decision vector back to real units."""
        return self._center + self._scale * np.asarray(theta_scaled, dtype=float)

    def objective(self, theta_scaled: np.ndarray) -> float:
        return objective(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )

    def gradient(self, theta_scaled: np.ndarray) -> np.ndarray:
        # Chain rule through the affine map: d/d(scaled) = d/d(real) * scale.
        grad_real = gradient(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )
        return grad_real * self._scale


# -- Public entry point ----------------------------------------------------------

def default_x0(cfg: SolverConfig, anchors: np.ndarray) -> np.ndarray:
    """Default starting point: the anchor centroid, plus nominal nuisance values.

    The centroid is a neutral, data-independent guess that is guaranteed to sit
    inside the convex hull of the anchors, hence inside the box for the constrained
    modes.
    """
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
    """Run one IPOPT solve for the configured mode.

    Parameters
    ----------
    z:
        Measurement vector of shape ``(N,)`` - RSSI in dBm for modes 1-2, range in
        metres for modes 3-4.
    anchors:
        Anchor positions, shape ``(N, 2)``, ENU metres.
    cfg:
        Mode, bounds and IPOPT settings.
    meas_cfg:
        Supplies the noise scale (``sigma_db`` or ``sigma_d_m``) used to weight the
        objective, and ``d0``.
    x0:
        Starting point. Accepts either a full decision vector or just a 2D position
        (nuisance entries are then filled with their nominals), which is what lets
        the multistart pipeline hand in bare candidate positions. Defaults to
        :func:`default_x0`.

    Returns
    -------
    :class:`SolveResult` with the estimated position, objective, convergence flag and
    any estimated nuisance parameters.
    """
    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if anchors.shape[1] != 2:
        raise ValueError(f"anchors must have shape (N, 2), got {anchors.shape}")
    if z.shape[0] != anchors.shape[0]:
        raise ValueError(
            f"measurement count {z.shape[0]} does not match anchor count {anchors.shape[0]}"
        )

    sigma = meas_cfg.rssi.sigma_db if cfg.uses_rssi else meas_cfg.range_.sigma_d_m
    d0_m = meas_cfg.rssi.d0_m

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
    problem.add_option("hessian_approximation", "limited-memory")
    problem.add_option("tol", float(cfg.tol))
    problem.add_option("max_iter", int(cfg.max_iter))
    # IPOPT's default gradient-based NLP scaling is deliberately left ON. The two
    # scalings do different jobs and compose: the manual affine map above fixes the
    # *conditioning* (curvature O(1) instead of ~1e-7), while IPOPT's scaling sets
    # the reference for the convergence test, making `tol` effectively relative to
    # the gradient at x0. Disabling it turns `tol` into an absolute test on a
    # gradient whose float64 round-off floor sits near 1e-10, so IPOPT grinds to
    # max_iter at points that are already optimal to within microns.

    theta_scaled, info = problem.solve(theta0_scaled)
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
    )
