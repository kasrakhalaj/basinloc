"""Research RSS likelihoods beyond iid least squares.

This module keeps non-Gaussian observation assumptions separate from the compact
core IPOPT solver.  It supplies analytic first derivatives; IPOPT receives a
central-difference Hessian for these non-quadratic likelihoods.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import log_ndtr, logsumexp
import cyipopt


@dataclass(frozen=True)
class GaussianPrior:
    mean: float
    std: float

    def __post_init__(self) -> None:
        if self.std <= 0 or not np.isfinite((self.mean, self.std)).all():
            raise ValueError("prior mean/std must be finite and std positive")


@dataclass(frozen=True)
class RssiLikelihoodConfig:
    sigma_db: float | np.ndarray = 6.0
    anchor_offsets_db: np.ndarray | None = None
    covariance_db2: np.ndarray | None = None
    mixture_weight: float = 0.0
    nlos_bias_db: float = -12.0
    nlos_sigma_db: float = 10.0
    detection_threshold_dbm: float | np.ndarray | None = None
    p0_prior: GaussianPrior | None = None
    beta_prior: GaussianPrior | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.mixture_weight < 1:
            raise ValueError("mixture_weight must be in [0, 1)")
        if self.nlos_sigma_db <= 0:
            raise ValueError("nlos_sigma_db must be positive")
        if self.covariance_db2 is not None and (
            self.mixture_weight > 0 or self.detection_threshold_dbm is not None
        ):
            raise ValueError("dense correlation cannot be combined with mixture/censoring")


@dataclass(frozen=True)
class AdvancedRssiResult:
    position: np.ndarray
    p0_dbm: float
    beta: float
    objective: float
    converged: bool
    message: str
    n_objective_evals: int
    n_gradient_evals: int
    runtime_s: float


def _vectors(cfg: RssiLikelihoodConfig, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    sigma = np.broadcast_to(np.asarray(cfg.sigma_db, float), (n,)).copy()
    offsets = np.zeros(n) if cfg.anchor_offsets_db is None else np.asarray(cfg.anchor_offsets_db, float)
    threshold = None if cfg.detection_threshold_dbm is None else np.broadcast_to(
        np.asarray(cfg.detection_threshold_dbm, float), (n,)
    ).copy()
    if sigma.shape != (n,) or offsets.shape != (n,) or np.any(sigma <= 0):
        raise ValueError("sigma/anchor offsets must match the anchor count; sigma must be positive")
    return sigma, offsets, threshold


def rssi_nll_and_gradient(
    theta: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: RssiLikelihoodConfig,
    p0_fixed: float | None = None,
    beta_fixed: float | None = None,
    d0_m: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Negative log likelihood and analytic gradient for advanced RSS effects."""
    theta = np.asarray(theta, float)
    z = np.asarray(z, float)
    anchors = np.asarray(anchors, float)
    estimates_nuisance = p0_fixed is None or beta_fixed is None
    if estimates_nuisance != (p0_fixed is None and beta_fixed is None):
        raise ValueError("P0 and beta must be either both fixed or both estimated")
    expected = 4 if estimates_nuisance else 2
    if theta.shape != (expected,) or z.shape != (len(anchors),):
        raise ValueError("incompatible theta, measurement, or anchor shape")
    p0, beta = (theta[2], theta[3]) if estimates_nuisance else (float(p0_fixed), float(beta_fixed))
    delta = theta[:2] - anchors
    d2 = np.maximum(np.sum(delta * delta, axis=1), 1e-12)
    logd = np.log(np.sqrt(d2) / d0_m)
    scale = 10.0 / np.log(10.0)
    sigma, offsets, threshold = _vectors(cfg, len(z))
    mu = p0 - scale * beta * logd + offsets
    jac = np.zeros((len(z), expected))
    jac[:, :2] = -scale * beta * delta / d2[:, None]
    if estimates_nuisance:
        jac[:, 2] = 1.0
        jac[:, 3] = -scale * logd

    observed = np.isfinite(z)
    if np.any(~observed) and threshold is None:
        raise ValueError("NaN RSS values require a detection threshold (left censoring)")
    value = 0.0
    grad = np.zeros(expected)
    weights = np.array([1.0 - cfg.mixture_weight, cfg.mixture_weight])
    biases = np.array([0.0, cfg.nlos_bias_db])

    for i in range(len(z)):
        active = weights > 0
        comp_sigma = np.array([sigma[i], cfg.nlos_sigma_db])[active]
        comp_bias = biases[active]
        logw = np.log(weights[active])
        if observed[i]:
            residual = z[i] - mu[i] - comp_bias
            logs = logw - np.log(comp_sigma) - 0.5 * (residual / comp_sigma) ** 2
            resp = np.exp(logs - logsumexp(logs))
            value -= float(logsumexp(logs))
            grad -= np.sum(resp * residual / comp_sigma**2) * jac[i]
        else:
            t = (threshold[i] - mu[i] - comp_bias) / comp_sigma
            logs = logw + log_ndtr(t)
            resp = np.exp(logs - logsumexp(logs))
            mills = np.exp(-0.5 * t**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(t))
            value -= float(logsumexp(logs))
            grad += np.sum(resp * mills / comp_sigma) * jac[i]

    if cfg.covariance_db2 is not None:
        if not np.all(observed):
            raise ValueError("dense covariance requires all links observed")
        cov = np.asarray(cfg.covariance_db2, float)
        if cov.shape != (len(z), len(z)):
            raise ValueError("covariance shape must be (n_anchors, n_anchors)")
        residual = z - mu
        solved = np.linalg.solve(cov, residual)
        value = 0.5 * float(residual @ solved)
        grad = -(jac.T @ solved)

    if estimates_nuisance:
        for index, prior in ((2, cfg.p0_prior), (3, cfg.beta_prior)):
            if prior is not None:
                standardized = (theta[index] - prior.mean) / prior.std
                value += 0.5 * standardized**2
                grad[index] += standardized / prior.std
    return value, grad


def solve_advanced_rssi(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: RssiLikelihoodConfig,
    x0: np.ndarray,
    p0_fixed: float | None = None,
    beta_fixed: float | None = None,
    position_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    p0_bounds: tuple[float, float] = (-120.0, 20.0),
    beta_bounds: tuple[float, float] = (0.5, 8.0),
    maxiter: int = 500,
) -> AdvancedRssiResult:
    """Fit a fixed-parameter ML or joint MAP RSS model."""
    x0 = np.asarray(x0, float)
    estimate = p0_fixed is None and beta_fixed is None
    if estimate and x0.size == 2:
        x0 = np.r_[x0, cfg.p0_prior.mean if cfg.p0_prior else -50.0,
                   cfg.beta_prior.mean if cfg.beta_prior else 2.5]
    bounds = [(None, None), (None, None)]
    if position_bounds is not None:
        lo, hi = map(np.asarray, position_bounds)
        bounds = [(float(lo[i]), float(hi[i])) for i in range(2)]
    if estimate:
        bounds += [p0_bounds, beta_bounds]
    anchor_scale = max(float(np.ptp(np.asarray(anchors), axis=0).max()), 1.0)
    center = np.r_[np.mean(anchors, axis=0), [-50.0, 2.5] if estimate else []]
    scale = np.r_[[anchor_scale, anchor_scale], [10.0, 1.0] if estimate else []]
    lb = np.asarray([(-np.inf if lo is None else lo) for lo, _ in bounds])
    ub = np.asarray([(np.inf if hi is None else hi) for _, hi in bounds])

    class Problem:
        n_objective = 0
        n_gradient = 0

        @staticmethod
        def real(x):
            return center + scale * np.asarray(x)

        def objective(self, x):
            self.n_objective += 1
            return rssi_nll_and_gradient(self.real(x), z, anchors, cfg,
                                         p0_fixed, beta_fixed)[0]

        def gradient(self, x):
            self.n_gradient += 1
            return rssi_nll_and_gradient(self.real(x), z, anchors, cfg,
                                         p0_fixed, beta_fixed)[1] * scale

        def hessianstructure(self):
            return np.tril_indices(len(x0))

        def hessian(self, x, lagrange, obj_factor):
            del lagrange
            step = 2e-5
            matrix = np.empty((len(x0), len(x0)))
            for j in range(len(x0)):
                direction = np.zeros(len(x0)); direction[j] = step
                gp = rssi_nll_and_gradient(self.real(x+direction), z, anchors, cfg,
                                           p0_fixed, beta_fixed)[1] * scale
                gm = rssi_nll_and_gradient(self.real(x-direction), z, anchors, cfg,
                                           p0_fixed, beta_fixed)[1] * scale
                matrix[:, j] = (gp-gm)/(2*step)
            matrix = 0.5*(matrix+matrix.T)
            return obj_factor * matrix[np.tril_indices(len(x0))]

    problem_obj = Problem()
    problem = cyipopt.Problem(n=len(x0), m=0, problem_obj=problem_obj,
                              lb=np.where(np.isfinite(lb), (lb-center)/scale, -np.inf),
                              ub=np.where(np.isfinite(ub), (ub-center)/scale, np.inf))
    problem.add_option("print_level", 0)
    problem.add_option("sb", "yes")
    problem.add_option("tol", 1e-7)
    problem.add_option("max_iter", int(maxiter))
    start = perf_counter()
    solution, info = problem.solve((np.clip(x0, lb, ub)-center)/scale)
    runtime = perf_counter() - start
    theta = problem_obj.real(solution)
    p0, beta = (theta[2], theta[3]) if estimate else (p0_fixed, beta_fixed)
    message = info["status_msg"]
    if isinstance(message, bytes):
        message = message.decode(errors="replace")
    return AdvancedRssiResult(theta[:2].copy(), float(p0), float(beta),
                              float(info["obj_val"]), int(info["status"]) in (0, 1),
                              str(message).strip(), problem_obj.n_objective,
                              problem_obj.n_gradient, runtime)


def fit_residual_mixture(residuals: np.ndarray, max_iter: int = 200) -> tuple[float, float, float, float]:
    """EM calibration of LOS sigma and a negative-bias NLOS Gaussian component."""
    r = np.asarray(residuals, float)
    r = r[np.isfinite(r)]
    if len(r) < 10:
        raise ValueError("at least ten residuals are required")
    w, bias, s0, s1 = 0.15, float(np.quantile(r, 0.1)), max(np.std(r) / 2, 0.5), max(np.std(r), 1.0)
    for _ in range(max_iter):
        logs = np.column_stack((np.log1p(-w) - np.log(s0) - 0.5 * (r / s0)**2,
                                np.log(w) - np.log(s1) - 0.5 * ((r - bias) / s1)**2))
        q = np.exp(logs[:, 1] - logsumexp(logs, axis=1))
        old = np.array([w, bias, s0, s1])
        w = float(np.clip(q.mean(), 1e-3, 0.49))
        bias = float(min(np.sum(q * r) / np.sum(q), 0.0))
        s0 = float(max(np.sqrt(np.sum((1-q)*r*r) / np.sum(1-q)), 0.2))
        s1 = float(max(np.sqrt(np.sum(q*(r-bias)**2) / np.sum(q)), 0.2))
        if np.max(np.abs(np.array([w, bias, s0, s1]) - old)) < 1e-7:
            break
    return w, bias, s0, s1
