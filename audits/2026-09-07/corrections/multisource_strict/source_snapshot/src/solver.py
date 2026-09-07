"""Scaled IPOPT solver for the active single-source RSS localization mode.

The clean research branch intentionally keeps only the original known-channel RSS
problem as *Mode 1*: estimate the 2-D source position while ``P0`` and the path-loss
exponent ``beta`` are known.  The historical nuisance/range modes were removed from
this branch; they remain recoverable from Git history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal

import numpy as np

try:  # keep pure objective/diagnostic code importable without a local IPOPT install
    import cyipopt
except ModuleNotFoundError:  # pragma: no cover - exercised only in lean environments
    cyipopt = None

from .geometry import DEFAULT_GEO, GeoConfig
from .propagation import D0_M, DEFAULT_BETA, DEFAULT_P0_DBM, MIN_DIST_M, MeasurementConfig

MODE_SINGLE_SOURCE_RSSI = 1
# Compatibility name used by older scripts/results; there is only one solver mode now.
MODE_RSSI_UNCONSTRAINED = MODE_SINGLE_SOURCE_RSSI
ALL_MODES = (MODE_SINGLE_SOURCE_RSSI,)
MODE_LABELS = {MODE_SINGLE_SOURCE_RSSI: "Mode 1: single-source RSS / known P0,beta"}

_MIN_SCALE = 1e-9
# IPOPT enforces variable bounds internally, but a returned floating-point point can
# differ from the exact bound by a few ulps.  Treat only tiny violations as numerical
# tolerance; anything larger is surfaced as a failed bounded solve.
_BOUND_ABS_TOL_M = 1e-5
_BOUNDARY_HIT_TOL_FRAC = 1e-6
_CONVERGED_STATUSES = frozenset({0, 1})


@dataclass(frozen=True)
class SolverConfig:
    """Known-channel RSS statistical model and IPOPT options."""

    mode: int = MODE_SINGLE_SOURCE_RSSI
    geo: GeoConfig = field(default_factory=lambda: DEFAULT_GEO)
    p0_nominal_dbm: float = DEFAULT_P0_DBM
    beta_nominal: float = DEFAULT_BETA
    position_bounded: bool = False
    loss: Literal["squared", "huber"] = "squared"
    huber_delta_sigma: float = 1.5
    tol: float = 1e-6
    max_iter: int = 500
    print_level: int = 0

    def __post_init__(self) -> None:
        if self.mode != MODE_SINGLE_SOURCE_RSSI:
            raise ValueError(
                "this branch keeps only Mode 1 (single-source RSS with known P0,beta); "
                f"got mode={self.mode}"
            )
        if not np.isfinite(self.p0_nominal_dbm):
            raise ValueError("p0_nominal_dbm must be finite")
        if self.beta_nominal <= 0.0 or not np.isfinite(self.beta_nominal):
            raise ValueError("beta_nominal must be positive and finite")
        if self.loss not in ("squared", "huber"):
            raise ValueError(f"loss must be 'squared' or 'huber', got {self.loss!r}")
        if self.huber_delta_sigma <= 0.0 or not np.isfinite(self.huber_delta_sigma):
            raise ValueError("huber_delta_sigma must be positive and finite")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive and finite")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")

    @property
    def uses_rssi(self) -> bool:
        return True

    @property
    def estimates_nuisance(self) -> bool:
        return False

    @property
    def uses_position_bounds(self) -> bool:
        return bool(self.position_bounded)

    @property
    def label(self) -> str:
        return MODE_LABELS[self.mode]

    @property
    def n_vars(self) -> int:
        return 2

    @property
    def var_names(self) -> tuple[str, str]:
        return ("x", "y")

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.position_bounded:
            return (
                np.asarray(self.geo.lower_bounds, dtype=float),
                np.asarray(self.geo.upper_bounds, dtype=float),
            )
        return np.full(2, -np.inf), np.full(2, np.inf)


@dataclass(frozen=True)
class SolveResult:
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
    bound_violation_m: float = 0.0
    boundary_hit: bool = False

    @property
    def label(self) -> str:
        return MODE_LABELS[self.mode]

    def error_vs(self, p_true: np.ndarray) -> float:
        return float(np.linalg.norm(self.position - np.asarray(p_true, dtype=float)))


def _validate_scales(sigma: float, d0_m: float) -> None:
    if sigma < 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be non-negative and finite, got {sigma}")
    if d0_m <= 0.0 or not np.isfinite(d0_m):
        raise ValueError(f"d0_m must be positive and finite, got {d0_m}")


def _loss_terms(
    resid: np.ndarray, sigma: float, cfg: SolverConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-observation ``rho, psi, psi'`` for standardized residuals."""
    sigma_eff = sigma if sigma > 0.0 else 1.0
    u = np.asarray(resid, dtype=float) / sigma_eff
    if cfg.loss == "squared":
        return u**2, 2.0 * u, np.full_like(u, 2.0)
    delta = cfg.huber_delta_sigma
    abs_u = np.abs(u)
    inside = abs_u <= delta
    rho = np.where(inside, u**2, 2.0 * delta * abs_u - delta**2)
    psi = 2.0 * np.clip(u, -delta, delta)
    psi_prime = np.where(abs_u < delta, 2.0, 0.0)
    return rho, psi, psi_prime


def _model_terms(
    theta: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    d0_m: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """RSS mean plus first/second derivatives with respect to ``(x,y)``."""
    p = np.asarray(theta, dtype=float).reshape(2)
    a = np.atleast_2d(np.asarray(anchors, dtype=float))
    q = p[None, :] - a
    raw_d = np.linalg.norm(q, axis=1)
    active = raw_d > MIN_DIST_M
    d = np.maximum(raw_d, MIN_DIST_M)
    k = 10.0 / np.log(10.0)
    pred = cfg.p0_nominal_dbm - k * cfg.beta_nominal * np.log(d / d0_m)
    if order == 0:
        return pred, None, None

    jac = -k * cfg.beta_nominal * q / d[:, None] ** 2
    jac[~active] = 0.0
    if order == 1:
        return pred, jac, None

    qq = q[:, :, None] * q[:, None, :]
    d2 = d**2
    mean_hess = -k * cfg.beta_nominal * (
        np.eye(2)[None, :, :] / d2[:, None, None]
        - 2.0 * qq / d2[:, None, None] ** 2
    )
    mean_hess[~active] = 0.0
    return pred, jac, mean_hess


def objective(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> float:
    """Gaussian RSS weighted SSE (or optional Huber analogue)."""
    _validate_scales(sigma, d0_m)
    pred, _, _ = _model_terms(theta, anchors, cfg, d0_m, order=0)
    rho, _, _ = _loss_terms(np.asarray(z, dtype=float) - pred, sigma, cfg)
    return float(np.sum(rho))


def gradient(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    _validate_scales(sigma, d0_m)
    pred, jac, _ = _model_terms(theta, anchors, cfg, d0_m, order=1)
    _, psi, _ = _loss_terms(np.asarray(z, dtype=float) - pred, sigma, cfg)
    assert jac is not None
    sigma_eff = sigma if sigma > 0.0 else 1.0
    return -(psi @ jac) / sigma_eff


def hessian(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    sigma: float,
    d0_m: float = D0_M,
) -> np.ndarray:
    _validate_scales(sigma, d0_m)
    pred, jac, mean_hess = _model_terms(theta, anchors, cfg, d0_m, order=2)
    assert jac is not None and mean_hess is not None
    _, psi, psi_prime = _loss_terms(np.asarray(z, dtype=float) - pred, sigma, cfg)
    sigma_eff = sigma if sigma > 0.0 else 1.0
    gauss_newton = np.einsum("i,ij,ik->jk", psi_prime / sigma_eff**2, jac, jac)
    residual_curvature = np.einsum("i,ijk->jk", psi / sigma_eff, mean_hess)
    return gauss_newton - residual_curvature


def _problem_scale_center(cfg: SolverConfig) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(
        np.array([cfg.geo.extent_e_m / 2.0, cfg.geo.extent_n_m / 2.0], dtype=float),
        _MIN_SCALE,
    )
    return scale, np.zeros(2, dtype=float)


class _LocalizationProblem:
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
        return self._center + self._scale * np.asarray(theta_scaled, dtype=float)

    def objective(self, theta_scaled: np.ndarray) -> float:
        self.n_objective_evals += 1
        return objective(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )

    def gradient(self, theta_scaled: np.ndarray) -> np.ndarray:
        self.n_gradient_evals += 1
        grad_real = gradient(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )
        return grad_real * self._scale

    def hessianstructure(self) -> tuple[np.ndarray, np.ndarray]:
        return np.tril_indices(2)

    def hessian(
        self,
        theta_scaled: np.ndarray,
        lagrange: np.ndarray,
        obj_factor: float,
    ) -> np.ndarray:
        del lagrange
        hess_real = hessian(
            self.to_real(theta_scaled), self._z, self._anchors, self._cfg,
            self._sigma, self._d0,
        )
        hess_scaled = self._scale[:, None] * hess_real * self._scale[None, :]
        return float(obj_factor) * hess_scaled[np.tril_indices(2)]

    def intermediate(self, *args: Any) -> bool:
        if len(args) > 1:
            self.n_iter = int(args[1])
        return True


def default_x0(cfg: SolverConfig, anchors: np.ndarray) -> np.ndarray:
    del cfg
    return np.mean(np.atleast_2d(np.asarray(anchors, dtype=float)), axis=0).astype(float)


def solve_localization(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    x0: np.ndarray | None = None,
) -> SolveResult:
    """Solve one Mode-1 known-channel RSS localization problem."""
    if cyipopt is None:
        raise RuntimeError("cyipopt is required to run the Mode-1 IPOPT solver")

    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if anchors.ndim != 2 or anchors.shape[1] != 2:
        raise ValueError(f"anchors must have shape (N, 2), got {anchors.shape}")
    if len(z) != len(anchors):
        raise ValueError(
            f"measurement count {len(z)} does not match anchor count {len(anchors)}"
        )
    if len(anchors) < 3:
        raise ValueError("Mode 1 needs at least three RSS measurements")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(anchors)):
        raise ValueError("measurements and anchors must contain only finite values")

    sigma = float(meas_cfg.rssi.sigma_db)
    d0_m = float(meas_cfg.rssi.d0_m)
    _validate_scales(sigma, d0_m)

    # Keep the solver statistical model synchronized with the measurement config.
    # This catches a subtle class of experiments where screening and IPOPT would
    # otherwise optimize different known-channel objectives.
    if not np.isclose(cfg.p0_nominal_dbm, meas_cfg.rssi.p0_dbm, rtol=0.0, atol=1e-12):
        raise ValueError("SolverConfig p0_nominal_dbm must match meas_cfg.rssi.p0_dbm")
    if not np.isclose(cfg.beta_nominal, meas_cfg.rssi.beta, rtol=0.0, atol=1e-12):
        raise ValueError("SolverConfig beta_nominal must match meas_cfg.rssi.beta")

    if x0 is None:
        theta0 = default_x0(cfg, anchors)
    else:
        theta0 = np.asarray(x0, dtype=float).reshape(-1)
        if theta0.size != 2:
            raise ValueError(f"x0 must have size 2 for Mode 1, got {theta0.size}")
        theta0 = theta0.copy()
    if not np.all(np.isfinite(theta0)):
        raise ValueError("x0 must contain only finite values")

    lb, ub = cfg.bounds()
    theta0 = np.clip(theta0, lb, ub)
    scale, center = _problem_scale_center(cfg)
    problem_obj = _LocalizationProblem(z, anchors, cfg, sigma, d0_m, scale, center)
    theta0_scaled = (theta0 - center) / scale
    lb_scaled = np.where(np.isfinite(lb), (lb - center) / scale, -np.inf)
    ub_scaled = np.where(np.isfinite(ub), (ub - center) / scale, np.inf)

    problem = cyipopt.Problem(n=2, m=0, problem_obj=problem_obj, lb=lb_scaled, ub=ub_scaled)
    problem.add_option("print_level", int(cfg.print_level))
    problem.add_option("sb", "yes")
    problem.add_option("tol", float(cfg.tol))
    problem.add_option("max_iter", int(cfg.max_iter))
    # Bounds are expressed in scaled coordinates. Default relaxation can exceed
    # our physical feasibility tolerance after conversion back to metres.
    problem.add_option("bound_relax_factor", 0.0)

    started = perf_counter()
    theta_scaled, info = problem.solve(theta0_scaled)
    runtime_s = perf_counter() - started
    theta_raw = problem_obj.to_real(theta_scaled)
    status = int(info["status"])
    msg = info["status_msg"]
    if isinstance(msg, bytes):
        msg = msg.decode("utf-8", errors="replace")
    msg = str(msg).strip()

    bound_violation_m = 0.0
    boundary_hit = False
    theta_opt = theta_raw.copy()
    if cfg.position_bounded:
        lower_violation = np.maximum(lb - theta_raw, 0.0)
        upper_violation = np.maximum(theta_raw - ub, 0.0)
        bound_violation_m = float(np.max(np.maximum(lower_violation, upper_violation)))
        # Always return a physically valid in-ROI point.  Tiny excursions are normal
        # numerical tolerance; a larger excursion invalidates convergence rather than
        # being silently accepted.
        theta_opt = np.clip(theta_raw, lb, ub)
        boundary_tol_m = max(1e-6, _BOUNDARY_HIT_TOL_FRAC * min(cfg.geo.extent_e_m, cfg.geo.extent_n_m))
        boundary_hit = bool(np.any(np.minimum(theta_opt - lb, ub - theta_opt) <= boundary_tol_m))

    converged = status in _CONVERGED_STATUSES
    if cfg.position_bounded and bound_violation_m > _BOUND_ABS_TOL_M:
        converged = False
        msg = (msg + f"; rejected: bound violation {bound_violation_m:.6g} m").strip("; ")

    # Re-evaluate at the returned (possibly tolerance-clipped) point so the reported
    # objective and position always describe the same feasible solution.
    obj_val = problem_obj.objective((theta_opt - center) / scale)
    if not np.all(np.isfinite(theta_opt)) or not np.isfinite(obj_val):
        converged = False
        msg += "; rejected: non-finite final position or objective"

    return SolveResult(
        position=theta_opt.copy(),
        objective=float(obj_val),
        converged=converged,
        status=status,
        status_msg=msg,
        params={},
        mode=MODE_SINGLE_SOURCE_RSSI,
        x0=theta0.copy(),
        n_iter=problem_obj.n_iter,
        n_objective_evals=problem_obj.n_objective_evals,
        n_gradient_evals=problem_obj.n_gradient_evals,
        runtime_s=runtime_s,
        bound_violation_m=bound_violation_m,
        boundary_hit=boundary_hit,
    )
