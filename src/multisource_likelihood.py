"""Fenton-Wilkinson approximate likelihood and budget-capped SLSQP refinement."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from .multisource_model import (MultiSourceConfig, MultiSourceEstimate, EvaluationBudgetExceeded,
    INVALID_OBJECTIVE, _pairwise_distances)


def _shadow_moment_factor(sigma_db: float) -> float:
    # E[10^(xi/10)] for xi~N(0,sigma_db^2).
    return float(np.exp((np.log(10.0) ** 2) * sigma_db**2 / 200.0))


def fenton_wilkinson_terms(
    sensors: np.ndarray,
    positions: np.ndarray,
    powers_mw: np.ndarray,
    shadow_sigma_db: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    d = np.maximum(_pairwise_distances(sensors, positions), 1.0)
    a = np.asarray(powers_mw, dtype=float)[None, :] * d ** (-alpha)
    eta = _shadow_moment_factor(float(shadow_sigma_db))
    mean_r = eta * a.sum(axis=1)
    var_r = eta**2 * (eta**2 - 1.0) * np.square(a).sum(axis=1)
    second = np.square(mean_r) + var_r
    tiny = np.finfo(float).tiny
    mean_r = np.maximum(mean_r, tiny)
    second = np.maximum(second, np.square(mean_r) * (1.0 + 1e-14))
    mu = 2.0 * np.log(mean_r) - 0.5 * np.log(second)
    var_log = np.maximum(np.log(second) - 2.0 * np.log(mean_r), 1e-12)
    return mu, var_log


def fenton_wilkinson_objective(
    theta: np.ndarray,
    observed: np.ndarray,
    sensors: np.ndarray,
    cfg: MultiSourceConfig,
) -> float:
    K = cfg.n_sources
    x = np.asarray(theta, dtype=float).reshape(-1)
    if x.size != 3 * K + 1:
        raise ValueError(f"theta must contain 2K positions, K powers, sigma; got {x.size}")
    positions = x[: 2 * K].reshape(K, 2)
    powers = x[2 * K : 3 * K]
    sigma_db = float(x[-1])
    if (not np.all(np.isfinite(x)) or np.any(powers <= 0) or sigma_db <= 0
        or not np.all(np.isfinite(observed)) or np.any(np.asarray(observed) <= 0)):
        return INVALID_OBJECTIVE
    # SLSQP may probe extreme positive P/sigma values when the paper-fidelity
    # ``positive_only`` domain audit is enabled.  Such probes are outside the
    # representable floating-point range of the F-W moments; treat them as an
    # invalid objective point rather than letting an overflow abort the run.
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mu, var_log = fenton_wilkinson_terms(
                sensors, positions, powers, sigma_db, cfg.path_loss_exponent
            )
    except (FloatingPointError, OverflowError):
        return INVALID_OBJECTIVE
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(var_log))):
        return INVALID_OBJECTIVE
    y = np.log(np.maximum(np.asarray(observed, dtype=float), np.finfo(float).tiny))
    obj = np.log(var_log) + np.square(y - mu) / var_log
    return float(np.sum(obj)) if np.all(np.isfinite(obj)) else INVALID_OBJECTIVE


def refine_ml_slsqp(
    observed: np.ndarray,
    sensors: np.ndarray,
    initial_positions: np.ndarray,
    initial_powers_mw: np.ndarray,
    initial_sigma_db: float,
    cfg: MultiSourceConfig,
    *,
    evaluation_budget: int | None = None,
) -> MultiSourceEstimate:
    """Refine the F-W ML objective with SLSQP in dimensionless coordinates."""
    if evaluation_budget is not None and (not isinstance(evaluation_budget, (int, np.integer)) or evaluation_budget < 1):
        raise ValueError("evaluation_budget must be a positive integer or None")
    evaluations = 0
    K = cfg.n_sources
    observed = np.asarray(observed, dtype=float)
    sensors = np.asarray(sensors, dtype=float)
    if (sensors.shape != (len(observed), 2) or observed.ndim != 1
        or not np.all(np.isfinite(observed)) or np.any(observed <= 0)
        or not np.all(np.isfinite(sensors))):
        raise ValueError("finite sensors and strictly positive finite RSS are required")
    p0 = np.asarray(initial_positions, dtype=float).reshape(K, 2)
    pow0 = np.asarray(initial_powers_mw, dtype=float).reshape(K)
    power_scale = 0.5 * (cfg.power_low_mw + cfg.power_high_mw)
    sigma_scale = 5.0

    def pack_real(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        pos = u[: 2 * K].reshape(K, 2).copy()
        pos[:, 0] *= cfg.roi_width_m
        pos[:, 1] *= cfg.roi_height_m
        powers = u[2 * K : 3 * K] * power_scale
        sigma = u[-1] * sigma_scale
        return np.concatenate([pos.ravel(), powers, [sigma]])

    u0_pos = p0.copy()
    u0_pos[:, 0] /= cfg.roi_width_m
    u0_pos[:, 1] /= cfg.roi_height_m
    u0 = np.concatenate([u0_pos.ravel(), pow0 / power_scale, [float(initial_sigma_db) / sigma_scale]])
    bounds: list[tuple[float | None, float | None]] = [(0.0, 1.0)] * (2 * K)
    if cfg.ml_bounds_mode == "generation_box":
        # Historical numerical stabilization used by this reproduction.  The
        # paper's printed Eq. (12) constrains only source coordinates to the ROI;
        # [P_low,P_high] and [sigma_low,sigma_high] are stated later as simulation-
        # generation ranges, not explicit ML constraints.
        bounds.extend([(cfg.power_low_mw / power_scale, cfg.power_high_mw / power_scale)] * K)
        bounds.append((cfg.shadow_sigma_low_db / sigma_scale, cfg.shadow_sigma_high_db / sigma_scale))
    else:
        # Paper-fidelity ablation: remove the simulation-generation upper/lower
        # boxes while retaining the physical domain P>0 and sigma>0.  A tiny
        # positive lower bound prevents SLSQP finite-difference probes from
        # evaluating the undefined/nonphysical zero-or-negative domain.
        eps = 1e-9
        bounds.extend([(eps, None)] * K)
        bounds.append((eps, None))

    def scaled_objective(u: np.ndarray) -> float:
        nonlocal evaluations
        if evaluation_budget is not None and evaluations >= evaluation_budget:
            raise EvaluationBudgetExceeded(evaluations)
        evaluations += 1
        return fenton_wilkinson_objective(pack_real(u), observed, sensors, cfg)

    result = minimize(
        scaled_objective,
        u0,
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": cfg.ml_max_iter, "ftol": 1e-9, "disp": False},
    )
    x = pack_real(np.asarray(result.x, dtype=float))
    final_objective = scaled_objective(result.x)
    feasible = all((lo is None or val >= lo - 1e-10) and
                   (hi is None or val <= hi + 1e-10)
                   for val, (lo, hi) in zip(result.x, bounds))
    accepted = bool(result.success and feasible and np.all(np.isfinite(x))
                    and np.isfinite(final_objective) and final_objective < INVALID_OBJECTIVE)
    return MultiSourceEstimate(
        positions=x[: 2 * K].reshape(K, 2),
        powers_mw=x[2 * K : 3 * K].copy(),
        shadow_sigma_db=float(x[-1]),
        objective=final_objective,
        converged=accepted,
        iterations=1,
        sparse_support_size=0,
        sparse_centers=p0.copy(),
        ml_objective_history=(final_objective,),
        status=int(result.status),
        status_msg=str(result.message) + ("; invalid final likelihood or feasibility" if result.success and not accepted else ""),
        n_objective_evals=evaluations,
    )
