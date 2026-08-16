"""Literature RSS initializers/estimators used by the focused start study."""
from __future__ import annotations

import numpy as np


def hu_transformed_ls_initializer(
    z: np.ndarray,
    anchors: np.ndarray,
    p0_dbm: float,
    beta: float,
    sigma_db: float = 0.0,
    d0_m: float = 1.0,
) -> np.ndarray:
    """Hu et al. known-variance consistent transformed-LS estimate (step 1).

    BasinLoc uses ``z = P0 - 10 beta log10(d/d0) + eps``.  Exponentiating the
    equivalent log-distance observation produces multiplicative log-normal noise.
    Dividing by its known mean removes the transformation bias, after which
    ``[x, y, ||p||^2]`` is obtained by ordinary linear least squares.
    """
    z = np.asarray(z, dtype=float).reshape(-1)
    a = np.atleast_2d(np.asarray(anchors, dtype=float))
    if len(z) != len(a) or len(a) < 3 or beta <= 0 or sigma_db < 0 or d0_m <= 0:
        raise ValueError(
            "valid RSS for >=3 anchors, beta>0, sigma>=0 and d0>0 required"
        )

    c = np.log(10.0) / (5.0 * beta)
    raw_d2 = d0_m**2 * np.exp(c * (p0_dbm - z))
    corrected_d2 = raw_d2 / np.exp(0.5 * c**2 * sigma_db**2)

    design = np.column_stack((2.0 * a, -np.ones(len(a))))
    rhs = np.sum(a * a, axis=1) - corrected_d2
    return np.linalg.lstsq(design, rhs, rcond=None)[0][:2]


def hu_two_step_estimator(
    z: np.ndarray,
    anchors: np.ndarray,
    p0_dbm: float,
    beta: float,
    sigma_db: float = 0.0,
    d0_m: float = 1.0,
) -> np.ndarray:
    """Hu et al. (2025) known-variance two-step RSS estimator.

    Step 1 is :func:`hu_transformed_ls_initializer`.  Step 2 is exactly one
    Gauss--Newton update on the equivalent model ``y_i = log10(d_i) + omega_i``.
    This is a standalone estimator and never invokes IPOPT.

    Reference: Hu et al., *IEEE Transactions on Signal Processing*, 2025,
    DOI 10.1109/TSP.2025.3641941.
    """
    z = np.asarray(z, dtype=float).reshape(-1)
    a = np.atleast_2d(np.asarray(anchors, dtype=float))
    if len(z) != len(a) or len(a) < 3 or beta <= 0 or sigma_db < 0 or d0_m <= 0:
        raise ValueError(
            "valid RSS for >=3 anchors, beta>0, sigma>=0 and d0>0 required"
        )

    p = hu_transformed_ls_initializer(
        z, a, p0_dbm, beta, sigma_db=sigma_db, d0_m=d0_m
    )

    y = np.log10(d0_m) + (p0_dbm - z) / (10.0 * beta)
    delta = p[None, :] - a
    d2 = np.maximum(np.sum(delta * delta, axis=1), 1e-12)
    f = 0.5 * np.log10(d2)
    jac = delta / (np.log(10.0) * d2[:, None])
    step, *_ = np.linalg.lstsq(jac, y - f, rcond=None)
    return np.asarray(p + step, dtype=float)
