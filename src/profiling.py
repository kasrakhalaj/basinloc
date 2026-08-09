"""Conditional nuisance minimization for screening and identifiability studies.

The outer localization variable is position.  At any fixed position the nuisance
subproblems are simple:

* range bias: one clipped sample mean;
* RSSI ``(P0, beta)``: a two-column bounded linear least-squares problem.

Profiling these variables prevents candidate screening from judging a promising
position using arbitrary nominal nuisance values.  It also makes the architecture
explicit: a nuisance parameter may be fixed, estimated jointly by IPOPT, or minimized
conditionally while position is held fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear, minimize

from .propagation import MeasurementConfig
from .solver import (
    MIN_DIST_M,
    MODE_RANGE_CONSTRAINED,
    MODE_RSSI_CONSTRAINED,
    SolverConfig,
    default_x0,
    gradient,
    objective,
)


@dataclass(frozen=True)
class ProfileResult:
    """Best full decision vector and objective conditional on one position."""

    theta: np.ndarray
    objective: float
    params: dict[str, float]


def profile_nuisance_at_position(
    position: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
) -> ProfileResult:
    """Minimize nuisance variables exactly/convexly for a fixed ``(x, y)``.

    Modes 1 and 3 have no estimated nuisance and therefore reduce to an ordinary
    objective evaluation.  For modes 2 and 4 the returned nuisance values respect
    ``cfg.nuisance_bounded`` and its configured intervals.
    """
    position = np.asarray(position, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if position.size != 2:
        raise ValueError(f"position must have size 2, got {position.size}")
    if len(z) != len(anchors):
        raise ValueError("measurement count must match anchor count")

    theta = default_x0(cfg, anchors)
    theta[0:2] = position
    params: dict[str, float] = {}
    d = np.maximum(np.linalg.norm(anchors - position, axis=1), MIN_DIST_M)

    if cfg.estimates_nuisance and cfg.loss == "huber":
        # Huber profiling is still a tiny convex conditional problem, but no longer
        # has the squared-loss closed forms below. Solve only the 1--2 nuisance
        # coordinates; this remains much cheaper than a full localization solve.
        sigma = meas_cfg.rssi.sigma_db if cfg.uses_rssi else meas_cfg.range_.sigma_d_m
        lb, ub = cfg.bounds()

        def assemble(nu: np.ndarray) -> np.ndarray:
            full = theta.copy()
            full[2:] = nu
            return full

        fit = minimize(
            lambda nu: objective(
                assemble(nu), z, anchors, cfg, sigma, meas_cfg.rssi.d0_m
            ),
            theta[2:],
            jac=lambda nu: gradient(
                assemble(nu), z, anchors, cfg, sigma, meas_cfg.rssi.d0_m
            )[2:],
            bounds=list(zip(lb[2:], ub[2:])),
            method="L-BFGS-B",
        )
        theta[2:] = fit.x
        params = {name: float(value) for name, value in zip(cfg.var_names[2:], fit.x)}
        return ProfileResult(theta=theta, objective=float(fit.fun), params=params)

    if cfg.mode == MODE_RANGE_CONSTRAINED:
        # min_b sum_i (z_i - d_i - b)^2; projection handles the physical box.
        b_hat = float(np.mean(z - d))
        if cfg.uses_nuisance_bounds:
            b_hat = float(np.clip(b_hat, 0.0, cfg.b_max_m))
        theta[2] = b_hat
        params = {"b": b_hat}
    elif cfg.mode == MODE_RSSI_CONSTRAINED:
        # z = [1, -10 log10(d/d0)] @ [P0, beta] + noise.
        design = np.column_stack(
            [np.ones(len(d)), -10.0 * np.log10(d / meas_cfg.rssi.d0_m)]
        )
        if cfg.uses_nuisance_bounds:
            lb, ub = cfg.bounds()
            fit = lsq_linear(design, z, bounds=(lb[2:], ub[2:]), method="bvls")
            nuisance = fit.x
        else:
            nuisance = np.linalg.lstsq(design, z, rcond=None)[0]
        theta[2:4] = nuisance
        params = {"p0": float(nuisance[0]), "beta": float(nuisance[1])}

    sigma = meas_cfg.rssi.sigma_db if cfg.uses_rssi else meas_cfg.range_.sigma_d_m
    value = objective(theta, z, anchors, cfg, sigma, meas_cfg.rssi.d0_m)
    return ProfileResult(theta=theta, objective=value, params=params)
