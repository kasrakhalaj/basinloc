"""Leakage-free calibration of RSS propagation and anchor effects."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RssiCalibration:
    p0_dbm: float
    beta: float
    anchor_offsets_db: np.ndarray
    sigma_by_anchor_db: np.ndarray
    residual_covariance_db2: np.ndarray
    p0_std_db: float
    beta_std: float
    residuals_db: np.ndarray


def calibrate_rssi(
    rssi_dbm: np.ndarray, positions: np.ndarray, anchors: np.ndarray, d0_m: float = 1.0
) -> RssiCalibration:
    """Joint OLS fit of a global slope and per-anchor intercepts.

    Only calibration positions should be passed.  Per-anchor intercepts are
    represented as a mean P0 plus zero-mean offsets, removing the otherwise exact
    identifiability redundancy.
    """
    z, p, a = map(lambda x: np.asarray(x, float), (rssi_dbm, positions, anchors))
    if z.shape != (len(p), len(a)) or p.ndim != 2 or a.shape[1:] != (2,):
        raise ValueError("expected RSS (n,m), positions (n,2), anchors (m,2)")
    d = np.maximum(np.linalg.norm(p[:, None, :] - a[None, :, :], axis=2), 1e-6)
    logd = np.log(d / d0_m)
    row, col = np.indices(z.shape)
    observed = np.isfinite(z)
    n_anchor = len(a)
    design = np.zeros((int(observed.sum()), n_anchor + 1))
    design[np.arange(len(design)), col[observed]] = 1.0
    design[:, -1] = logd[observed]
    y = z[observed]
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    intercept = coef[:-1]
    scale = 10.0 / np.log(10.0)
    beta = float(-coef[-1] / scale)
    fitted = intercept[None, :] + coef[-1] * logd
    residual = np.where(observed, z - fitted, np.nan)
    sigma = np.nanstd(residual, axis=0, ddof=1)
    complete = residual[np.all(np.isfinite(residual), axis=1)]
    covariance = np.cov(complete, rowvar=False) if len(complete) > 1 else np.diag(sigma**2)
    dof = max(len(y) - design.shape[1], 1)
    mse = float(np.sum((y - design @ coef)**2) / dof)
    cov_coef = mse * np.linalg.pinv(design.T @ design)
    p0 = float(np.mean(intercept))
    # Covariance of the average of anchor intercepts, including cross terms.
    w = np.r_[np.full(n_anchor, 1/n_anchor), 0.0]
    p0_std = float(np.sqrt(max(w @ cov_coef @ w, 1e-12)))
    beta_std = float(np.sqrt(max(cov_coef[-1, -1], 1e-12)) / scale)
    return RssiCalibration(p0, beta, intercept-p0, sigma, covariance,
                           p0_std, beta_std, residual)
