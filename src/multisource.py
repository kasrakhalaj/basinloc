"""Paper-inspired multi-source RSS localization under log-normal shadow fading.

This module implements the core mechanism in Chu et al.,
"RSS-based Multiple Sources Localization with Unknown Log-normal Shadow Fading"
(arXiv:2110.10435 / IEEE TVT 2022):

* co-channel source powers add in linear RSS scale,
* per-link log-normal shadow fading,
* a sparse grid recovery used only to build an initializer,
* K-means grouping followed by the paper's power-weighted averaging rule,
* Fenton-Wilkinson approximate ML refinement,
* optional sparse-dictionary updating (SDU).

It is a structural reproduction, not a byte-for-byte implementation of the paper.
The paper adopts Bayesian Compressive Sensing (BCS) with a fast RVM implementation.
BasinLoc's default sparse stage is a Python reimplementation of the Tipping--Faul
sequential marginal-likelihood RVM algorithm used by the Ji/Xue/Carin BCS code family.
It performs the characteristic add/re-estimate/delete basis updates, but it is *not* a
line-for-line transliteration of the authors' MATLAB ``BCS_fast_rvm.m``.  The older
simultaneous ARD/BCS-EM and a globally-scaled non-negative FISTA solver remain available
only as explicit diagnostics/ablations.

The paper's adaptive threshold is applied literally with no silent top-K rescue.  If
the sparse stage cannot supply K candidates, callers receive a structured failure so
experiments can report the failure rate rather than silently changing the algorithm.
K-means weighted averaging, Fenton-Wilkinson ML, center-identity matching between SDU
iterations, and dictionary updating otherwise follow the paper's stated flow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from .clustering import cluster_candidates


@dataclass(frozen=True)
class MultiSourceConfig:
    roi_width_m: float = 2000.0
    roi_height_m: float = 2000.0
    n_sensors: int = 90
    n_sources: int = 3
    grid_points: int = 441
    path_loss_exponent: float = 2.5
    shadow_sigma_db: float = 4.0
    shadow_sigma_low_db: float = 2.0
    shadow_sigma_high_db: float = 12.0
    power_low_mw: float = 2000.0
    power_high_mw: float = 4000.0
    sparse_method: str = "bcs_fast_rvm"
    l1_lambda: float = 1e-3
    sdu_iterations: int = 7
    fista_max_iter: int = 2500
    fista_tol: float = 1e-8
    bcs_max_iter: int = 250
    bcs_tol: float = 1e-6
    bcs_alpha_max: float = 1e12
    bcs_damping: float = 0.35
    bcs_initial_noise_fraction: float = 1e-2
    ml_max_iter: int = 400

    def __post_init__(self) -> None:
        side = int(round(np.sqrt(self.grid_points)))
        if side * side != self.grid_points:
            raise ValueError("grid_points must be a perfect square (paper uses 441 or 121)")
        if self.n_sources < 2:
            raise ValueError("multi-source mode requires at least 2 sources")
        if self.n_sensors <= self.n_sources:
            raise ValueError("n_sensors must exceed n_sources")
        if self.roi_width_m <= 0 or self.roi_height_m <= 0:
            raise ValueError("ROI dimensions must be positive")
        if self.path_loss_exponent <= 0 or self.shadow_sigma_db <= 0:
            raise ValueError("path-loss exponent and shadow sigma must be positive")
        if not 0 < self.shadow_sigma_low_db < self.shadow_sigma_high_db:
            raise ValueError("shadow-sigma estimation bounds are invalid")
        if not 0 < self.power_low_mw < self.power_high_mw:
            raise ValueError("power bounds are invalid")
        if self.l1_lambda < 0:
            raise ValueError("l1_lambda must be non-negative")
        if self.sparse_method not in {"bcs_fast_rvm", "bcs_em", "fista"}:
            raise ValueError("sparse_method must be 'bcs_fast_rvm', 'bcs_em', or 'fista'")
        if self.bcs_max_iter <= 0 or self.bcs_tol <= 0:
            raise ValueError("BCS iteration limit and tolerance must be positive")
        if not np.isfinite(self.bcs_alpha_max) or self.bcs_alpha_max <= 1.0:
            raise ValueError("bcs_alpha_max must be finite and greater than one")
        if not 0.0 < self.bcs_damping <= 1.0:
            raise ValueError("bcs_damping must be in (0,1]")
        if not 0.0 < self.bcs_initial_noise_fraction < 1.0:
            raise ValueError("bcs_initial_noise_fraction must be in (0,1)")
        if self.sdu_iterations <= 0:
            raise ValueError("sdu_iterations must be positive")

    @property
    def area_m2(self) -> float:
        return self.roi_width_m * self.roi_height_m


@dataclass(frozen=True)
class MultiSourceScene:
    sensors: np.ndarray
    sources: np.ndarray
    powers_mw: np.ndarray
    observed_rss_linear: np.ndarray


@dataclass(frozen=True)
class MultiSourceEstimate:
    positions: np.ndarray
    powers_mw: np.ndarray
    shadow_sigma_db: float
    objective: float
    converged: bool
    iterations: int
    sparse_support_size: int
    sparse_centers: np.ndarray
    sparse_threshold: float = float("nan")
    sparse_nonzero_count: int = 0
    sparse_threshold_valid: bool = True
    ml_objective_history: tuple[float, ...] = ()
    center_match_history: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class SparseInitialization:
    centers: np.ndarray
    weights: np.ndarray
    mask: np.ndarray
    threshold: float
    nonzero_count: int
    solver: str = ""
    solver_iterations: int = 0


@dataclass(frozen=True)
class SparseRecoveryResult:
    weights: np.ndarray
    solver: str
    iterations: int
    residual_norm: float
    active_count: int
    signed_weights: np.ndarray | None = None


class SparseCandidateError(RuntimeError):
    """Raised when the paper's Eq. (23) threshold leaves fewer than K candidates."""

    def __init__(
        self,
        threshold: float,
        candidate_count: int,
        nonzero_count: int,
        n_sources: int,
        *,
        solver: str = "",
        iteration: int | None = None,
    ):
        self.threshold = float(threshold)
        self.candidate_count = int(candidate_count)
        self.nonzero_count = int(nonzero_count)
        self.n_sources = int(n_sources)
        self.solver = str(solver)
        self.iteration = None if iteration is None else int(iteration)
        where = "" if iteration is None else f" at SDU iteration {iteration}"
        solver_text = "" if not solver else f" ({solver})"
        super().__init__(
            f"Eq. (23) threshold{solver_text}{where} retained {candidate_count} "
            f"candidates for K={n_sources}; "
            "no top-K fallback is permitted in the scientific path"
        )


@dataclass(frozen=True)
class MultiSourceLatents:
    """Shared latent randomness for paired multi-source sweeps.

    Unit-square sensor/source coordinates and unit-interval source powers are sliced
    to the requested configuration. ``shadow_standard_normal`` stores N(0,1)
    link samples so changing ``shadow_sigma_db`` rescales the *same* shadow
    realization instead of drawing a new scene.
    """

    sensor_unit_xy: np.ndarray
    source_unit_xy: np.ndarray
    power_unit: np.ndarray
    shadow_standard_normal: np.ndarray


def sample_scene_latents(
    max_sensors: int,
    max_sources: int,
    rng: np.random.Generator,
) -> MultiSourceLatents:
    if max_sensors <= 0 or max_sources <= 0:
        raise ValueError("max_sensors and max_sources must be positive")
    return MultiSourceLatents(
        sensor_unit_xy=rng.uniform(0.0, 1.0, size=(max_sensors, 2)),
        source_unit_xy=rng.uniform(0.0, 1.0, size=(max_sources, 2)),
        power_unit=rng.uniform(0.0, 1.0, size=max_sources),
        shadow_standard_normal=rng.normal(0.0, 1.0, size=(max_sensors, max_sources)),
    )


def scene_from_latents(cfg: MultiSourceConfig, latents: MultiSourceLatents) -> MultiSourceScene:
    """Build a scene from shared latent randomness for paired comparisons.

    This lets parameter sweeps change one intended factor while preserving the
    underlying realization as far as dimensions permit:

    * shadow-sigma sweeps reuse identical geometry, powers, and standard-normal
      shadow samples;
    * sensor-count sweeps use nested sensor subsets;
    * source-count sweeps use nested source/power subsets;
    * iteration sweeps can reuse the exact same observations.
    """
    su = np.asarray(latents.sensor_unit_xy, dtype=float)
    tu = np.asarray(latents.source_unit_xy, dtype=float)
    pu = np.asarray(latents.power_unit, dtype=float).reshape(-1)
    zz = np.asarray(latents.shadow_standard_normal, dtype=float)
    if su.ndim != 2 or su.shape[1] != 2 or len(su) < cfg.n_sensors:
        raise ValueError("latents do not contain enough sensor coordinates")
    if tu.ndim != 2 or tu.shape[1] != 2 or len(tu) < cfg.n_sources:
        raise ValueError("latents do not contain enough source coordinates")
    if len(pu) < cfg.n_sources:
        raise ValueError("latents do not contain enough source powers")
    if zz.ndim != 2 or zz.shape[0] < cfg.n_sensors or zz.shape[1] < cfg.n_sources:
        raise ValueError("latents do not contain enough shadow samples")

    sensors = su[: cfg.n_sensors].copy()
    sensors[:, 0] *= cfg.roi_width_m
    sensors[:, 1] *= cfg.roi_height_m
    sources = tu[: cfg.n_sources].copy()
    sources[:, 0] *= cfg.roi_width_m
    sources[:, 1] *= cfg.roi_height_m
    powers = cfg.power_low_mw + (cfg.power_high_mw - cfg.power_low_mw) * pu[: cfg.n_sources]
    d = np.maximum(_pairwise_distances(sensors, sources), 1.0)
    shadow_db = cfg.shadow_sigma_db * zz[: cfg.n_sensors, : cfg.n_sources]
    contributions = powers[None, :] * d ** (-cfg.path_loss_exponent) * 10.0 ** (shadow_db / 10.0)
    observed = contributions.sum(axis=1)
    return MultiSourceScene(sensors, sources, powers.copy(), observed)


def regular_grid(cfg: MultiSourceConfig) -> np.ndarray:
    side = int(round(np.sqrt(cfg.grid_points)))
    xs = np.linspace(0.0, cfg.roi_width_m, side)
    ys = np.linspace(0.0, cfg.roi_height_m, side)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([xx.ravel(), yy.ravel()])


def _pairwise_distances(points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(np.asarray(points_a, dtype=float))
    b = np.atleast_2d(np.asarray(points_b, dtype=float))
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def localization_dictionary(sensors: np.ndarray, grid: np.ndarray, alpha: float) -> np.ndarray:
    """Phi[m,n] = max(d_mn,1m)^(-alpha), matching the paper's distance floor."""
    d = np.maximum(_pairwise_distances(sensors, grid), 1.0)
    return d ** (-float(alpha))


def simulate_scene(cfg: MultiSourceConfig, rng: np.random.Generator) -> MultiSourceScene:
    sensors = np.column_stack([
        rng.uniform(0.0, cfg.roi_width_m, cfg.n_sensors),
        rng.uniform(0.0, cfg.roi_height_m, cfg.n_sensors),
    ])
    sources = np.column_stack([
        rng.uniform(0.0, cfg.roi_width_m, cfg.n_sources),
        rng.uniform(0.0, cfg.roi_height_m, cfg.n_sources),
    ])
    powers = rng.uniform(cfg.power_low_mw, cfg.power_high_mw, cfg.n_sources)
    d = np.maximum(_pairwise_distances(sensors, sources), 1.0)
    shadow_db = rng.normal(0.0, cfg.shadow_sigma_db, size=d.shape)
    contributions = powers[None, :] * d ** (-cfg.path_loss_exponent) * 10.0 ** (shadow_db / 10.0)
    observed = contributions.sum(axis=1)
    return MultiSourceScene(sensors, sources, powers, observed)


def sparse_recovery_fista(
    observed: np.ndarray,
    dictionary: np.ndarray,
    lam: float,
    max_iter: int = 2500,
    tol: float = 1e-8,
    coefficient_scale: float = 1.0,
) -> np.ndarray:
    """Solve a non-negative L1 sparse-recovery surrogate with FISTA.

    The paper uses BCS after introducing its relaxed sparse objective.  This compact
    surrogate minimizes a squared-L2 variant with a non-negative L1 penalty.  To keep
    the numerical scale stable *without changing relative penalties across grid atoms*,
    the observation and the entire dictionary are scaled by one common scalar and the
    coefficients are represented in one common physical scale.  Unlike the previous
    implementation, no column-by-column normalization is used.
    """
    r = np.asarray(observed, dtype=float).reshape(-1)
    A = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A.shape[0] != len(r):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("sparse recovery inputs must be finite and RSS must be non-negative")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")

    # One global scaling preserves the relative geometry of dictionary columns.
    # q is dimensionless and s = coefficient_scale*q remains in physical power units.
    r_norm = max(float(np.linalg.norm(r)), 1e-15)
    B = A * (float(coefficient_scale) / r_norm)
    y_obs = r / r_norm

    # Frobenius norm is a safe upper bound on the spectral norm, therefore this is a
    # conservative Lipschitz constant for grad ||y-Bq||_2^2.
    L = max(2.0 * float(np.sum(B * B)), 1e-12)
    threshold = float(lam) / L
    x = np.zeros(B.shape[1], dtype=float)
    y = x.copy()
    t = 1.0
    Bt = B.T
    for _ in range(max_iter):
        grad = 2.0 * (Bt @ (B @ y - y_obs))
        x_new = np.maximum(0.0, y - grad / L - threshold)
        denom = max(1.0, float(np.linalg.norm(x)))
        if np.linalg.norm(x_new - x) / denom < tol:
            x = x_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x * float(coefficient_scale)



def sparse_recovery_bcs_fast_rvm(
    observed: np.ndarray,
    dictionary: np.ndarray,
    *,
    max_iter: int = 250,
    tol: float = 1e-6,
    coefficient_scale: float = 1.0,
    initial_noise_fraction: float = 1e-2,
    noise_update_interval: int = 5,
    noise_damping: float = 0.25,
) -> SparseRecoveryResult:
    """Sequential fast-RVM Bayesian compressive sensing.

    This is a faithful algorithmic reimplementation of the fast marginal-likelihood
    strategy of Tipping & Faul (2003), the algorithmic family used by Ji et al.'s
    ``BCS_fast_rvm`` code.  At each step one basis is added, re-estimated, or deleted
    according to its exact one-dimensional marginal-likelihood improvement.

    The implementation deliberately recomputes the small observation covariance after
    each action instead of reproducing the MATLAB rank-one bookkeeping.  That makes the
    code easier to audit while preserving the same sequential evidence criterion.
    Dictionary columns are normalized only as an internal reparameterization; recovered
    coefficients are transformed back to physical power units before returning.

    The source powers are physically non-negative, so Eq. (23) receives the positive
    part of the posterior mean.  Evidence learning itself remains an unconstrained
    Gaussian RVM, as in standard BCS/RVM regression.
    """
    y_raw = np.asarray(observed, dtype=float).reshape(-1)
    A_raw = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A_raw.shape[0] != len(y_raw):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A_raw)) or not np.all(np.isfinite(y_raw)):
        raise ValueError("BCS inputs must be finite")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if noise_update_interval <= 0:
        raise ValueError("noise_update_interval must be positive")
    if not 0.0 < noise_damping <= 1.0:
        raise ValueError("noise_damping must be in (0,1]")

    # q = s / coefficient_scale and y = y_raw / ||y_raw|| give y ~= B q.
    # Per-column normalization below is a pure change of variables v_j=c_j*q_j.
    y_scale = max(float(np.linalg.norm(y_raw)), 1e-15)
    B = A_raw * (float(coefficient_scale) / y_scale)
    y = y_raw / y_scale
    col_norm = np.linalg.norm(B, axis=0)
    safe = col_norm > 1e-15
    if not np.any(safe):
        return SparseRecoveryResult(
            weights=np.zeros(B.shape[1], dtype=float),
            solver="bcs_fast_rvm",
            iterations=0,
            residual_norm=float(np.linalg.norm(y_raw)),
            active_count=0,
        )
    Phi = np.zeros_like(B)
    Phi[:, safe] = B[:, safe] / col_norm[safe]
    m, n = Phi.shape

    sigma2 = max(
        float(initial_noise_fraction) * float(np.dot(y, y)) / max(m, 1),
        1e-12,
    )
    active = np.zeros(n, dtype=bool)
    alpha = np.full(n, np.inf, dtype=float)
    eye_m = np.eye(m, dtype=float)
    iterations = 0
    last_noise_update = -noise_update_interval

    def _covariance_solve():
        idx = np.flatnonzero(active)
        C = sigma2 * eye_m
        if len(idx):
            C = C + (Phi[:, idx] / alpha[idx][None, :]) @ Phi[:, idx].T
        jitter = max(1e-14, 1e-12 * float(np.trace(C)) / max(m, 1))
        Cj = C + jitter * eye_m
        try:
            inv_y = np.linalg.solve(Cj, y)
            inv_phi = np.linalg.solve(Cj, Phi)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(Cj, rcond=1e-12)
            inv_y = inv @ y
            inv_phi = inv @ Phi
        return idx, inv_y, inv_phi

    def _posterior():
        idx = np.flatnonzero(active)
        if not len(idx):
            return idx, np.empty(0), np.empty((0, 0))
        P = Phi[:, idx]
        precision = np.diag(alpha[idx]) + (P.T @ P) / sigma2
        try:
            Sigma = np.linalg.inv(precision)
        except np.linalg.LinAlgError:
            Sigma = np.linalg.pinv(precision, rcond=1e-12)
        mu = (Sigma @ (P.T @ y)) / sigma2
        return idx, mu, Sigma

    # Start from the empty model.  The same add criterion used later chooses the first
    # relevance vector; no correlation/top-K initializer is injected.
    for it in range(1, max_iter + 1):
        iterations = it
        idx, Cinv_y, Cinv_phi = _covariance_solve()
        S = np.sum(Phi * Cinv_phi, axis=0)
        Q = Phi.T @ Cinv_y
        S = np.maximum(S, 1e-18)

        s = S.copy()
        q = Q.copy()
        if len(idx):
            denom = alpha[idx] - S[idx]
            # The exact identity requires alpha-S>0.  Near-zero values only arise from
            # floating-point cancellation in highly coherent dictionaries.
            denom = np.maximum(denom, 1e-14 * np.maximum(alpha[idx], 1.0))
            s[idx] = alpha[idx] * S[idx] / denom
            q[idx] = alpha[idx] * Q[idx] / denom

        theta = q * q - s
        proposed_alpha = np.full(n, np.inf, dtype=float)
        eligible = theta > max(1e-14, tol * 1e-3)
        proposed_alpha[eligible] = (s[eligible] * s[eligible]) / theta[eligible]

        delta = np.full(n, -np.inf, dtype=float)
        # l_i(alpha) in Tipping--Faul's decomposition; l_i(infinity)=0.
        def contribution(a, ss, qq):
            if not np.isfinite(a) or a <= 0 or ss <= 0:
                return 0.0
            return 0.5 * (np.log(a / (a + ss)) + (qq * qq) / (a + ss))

        inactive = ~active & safe
        add_idx = np.flatnonzero(inactive & eligible)
        for j in add_idx:
            delta[j] = contribution(proposed_alpha[j], s[j], q[j])

        for j in idx:
            old_l = contribution(alpha[j], s[j], q[j])
            if eligible[j]:
                delta[j] = contribution(proposed_alpha[j], s[j], q[j]) - old_l
            elif len(idx) > 1:
                delta[j] = -old_l

        j = int(np.argmax(delta))
        best_delta = float(delta[j])
        action_taken = False
        if np.isfinite(best_delta) and best_delta > tol:
            if not active[j]:
                active[j] = True
                alpha[j] = proposed_alpha[j]
            elif eligible[j]:
                alpha[j] = proposed_alpha[j]
            else:
                active[j] = False
                alpha[j] = np.inf
            action_taken = True

        # Ji-style BCS estimates noise rather than assuming it known.  Updating it much
        # less frequently than the basis actions preserves the sequential character and
        # avoids chasing coherent atoms.
        if np.any(active) and (it - last_noise_update >= noise_update_interval):
            aidx, mu, Sigma = _posterior()
            P = Phi[:, aidx]
            gamma = np.clip(1.0 - alpha[aidx] * np.diag(Sigma), 0.0, 1.0)
            resid = y - P @ mu
            denom_noise = max(float(m) - float(np.sum(gamma)), 1.0)
            target_sigma2 = max(float(np.dot(resid, resid)) / denom_noise, 1e-12)
            # Keep the estimate below total normalized observation energy.
            max_sigma2 = max(float(np.dot(y, y)) / max(m, 1), 1e-12)
            target_sigma2 = min(target_sigma2, max_sigma2)
            old_sigma2 = sigma2
            sigma2 = float(np.exp(
                (1.0 - noise_damping) * np.log(max(sigma2, 1e-18))
                + noise_damping * np.log(target_sigma2)
            ))
            last_noise_update = it
            noise_changed = abs(np.log(sigma2) - np.log(max(old_sigma2, 1e-18))) > tol
        else:
            noise_changed = False

        if not action_taken and not noise_changed:
            break

    aidx, mu, _ = _posterior()
    signed_physical = np.zeros(n, dtype=float)
    if len(aidx):
        q_coeff = mu / col_norm[aidx]
        signed_physical[aidx] = q_coeff * float(coefficient_scale)
    physical = np.maximum(signed_physical, 0.0)
    residual_norm = float(np.linalg.norm(A_raw @ physical - y_raw))
    return SparseRecoveryResult(
        weights=physical,
        solver="bcs_fast_rvm",
        iterations=iterations,
        residual_norm=residual_norm,
        active_count=int(len(aidx)),
        signed_weights=signed_physical,
    )

def sparse_recovery_bcs_em(
    observed: np.ndarray,
    dictionary: np.ndarray,
    *,
    max_iter: int = 250,
    tol: float = 1e-6,
    coefficient_scale: float = 1.0,
    alpha_max: float = 1e12,
    damping: float = 0.35,
    initial_noise_fraction: float = 1e-2,
) -> SparseRecoveryResult:
    """ARD/BCS evidence updates following Ji, Xue & Carin (2008).

    The BCS paper gives the Gaussian posterior

    ``mu = Sigma Phi.T g / sigma^2`` and
    ``Sigma = (Phi.T Phi / sigma^2 + A)^-1``

    together with the Type-II/EM updates ``alpha_i = gamma_i/mu_i^2`` and a
    residual-based noise update.  This implementation evaluates the same posterior
    through the MxM dual covariance ``C = sigma^2 I + Phi A^-1 Phi.T`` so a 441-point
    grid does not require inverting a 441x441 matrix on every iteration.

    Important reproduction guardrail: the localization paper uses the *fast RVM* BCS
    implementation, whereas this routine uses the simpler simultaneous EM/ARD updates.
    It is therefore named ``bcs_em`` and must not be described as an exact port of
    ``BCS_fast_rvm``.  Because source powers are non-negative, the final posterior mean
    is projected to its positive part before Eq. (23); the signed posterior itself is
    still used during evidence learning.
    """
    y_raw = np.asarray(observed, dtype=float).reshape(-1)
    A_raw = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A_raw.shape[0] != len(y_raw):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A_raw)) or not np.all(np.isfinite(y_raw)) or np.any(y_raw < 0):
        raise ValueError("BCS inputs must be finite and RSS must be non-negative")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0,1]")

    # One common scale only.  q is dimensionless and physical power is
    # s = coefficient_scale*q.  Unlike the old code, no atom gets its own scale.
    y_scale = max(float(np.linalg.norm(y_raw)), 1e-15)
    B = A_raw * (float(coefficient_scale) / y_scale)
    y = y_raw / y_scale
    m, n = B.shape

    # A neutral unit-variance ARD prior in q-space.  The noise initialization is a
    # small fraction of the normalized observation energy and is subsequently learned.
    alpha = np.ones(n, dtype=float)
    sigma2 = max(
        float(initial_noise_fraction) * float(np.dot(y, y)) / max(m, 1),
        1e-10,
    )
    mu = np.zeros(n, dtype=float)
    eye_m = np.eye(m, dtype=float)
    eps_mu2 = 1e-18
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        inv_alpha = 1.0 / np.clip(alpha, 1e-18, alpha_max)
        C = sigma2 * eye_m + (B * inv_alpha[None, :]) @ B.T
        # Tiny trace-scaled jitter is numerical insurance, not an algorithmic prior.
        jitter = max(1e-14, 1e-12 * float(np.trace(C)) / max(m, 1))
        try:
            Cinv_y = np.linalg.solve(C + jitter * eye_m, y)
            Cinv_B = np.linalg.solve(C + jitter * eye_m, B)
        except np.linalg.LinAlgError:
            Cinv = np.linalg.pinv(C + jitter * eye_m, rcond=1e-12)
            Cinv_y = Cinv @ y
            Cinv_B = Cinv @ B

        mu_new = inv_alpha * (B.T @ Cinv_y)
        quad = np.sum(B * Cinv_B, axis=0)
        gamma = np.clip(inv_alpha * quad, 0.0, 1.0)

        alpha_target = gamma / np.maximum(mu_new * mu_new, eps_mu2)
        inactive = (gamma < 1e-10) & (np.abs(mu_new) < 1e-8)
        alpha_target[inactive] = alpha_max
        alpha_target = np.clip(alpha_target, 1e-12, alpha_max)

        residual = y - B @ mu_new
        denom = max(float(m) - float(np.sum(gamma)), 1.0)
        sigma2_target = max(float(np.dot(residual, residual)) / denom, 1e-12)

        # Log-space damping keeps positive hyperparameters stable when evidence
        # updates are aggressive on highly coherent localization dictionaries.
        log_alpha = (1.0 - damping) * np.log(alpha) + damping * np.log(alpha_target)
        alpha_new = np.clip(np.exp(log_alpha), 1e-12, alpha_max)
        sigma2_new = float(np.exp(
            (1.0 - damping) * np.log(max(sigma2, 1e-18))
            + damping * np.log(sigma2_target)
        ))

        rel_mu = float(np.linalg.norm(mu_new - mu) / max(1.0, np.linalg.norm(mu)))
        rel_alpha = float(
            np.max(np.abs(np.log(alpha_new) - np.log(alpha)))
        )
        rel_noise = abs(np.log(sigma2_new) - np.log(max(sigma2, 1e-18)))
        mu, alpha, sigma2 = mu_new, alpha_new, sigma2_new
        if rel_mu < tol and rel_alpha < max(10.0 * tol, 1e-5) and rel_noise < max(10.0 * tol, 1e-5):
            break

    signed_physical = mu * float(coefficient_scale)
    physical = np.maximum(signed_physical, 0.0)
    residual_norm = float(np.linalg.norm(A_raw @ physical - y_raw))
    active = int(np.count_nonzero(alpha < min(alpha_max * 1e-3, 1e9)))
    return SparseRecoveryResult(
        weights=physical,
        solver="bcs_em",
        iterations=iterations,
        residual_norm=residual_norm,
        active_count=active,
        signed_weights=signed_physical,
    )


def _run_sparse_recovery(
    observed: np.ndarray,
    dictionary: np.ndarray,
    cfg: MultiSourceConfig,
) -> SparseRecoveryResult:
    power_scale = 0.5 * (cfg.power_low_mw + cfg.power_high_mw)
    if cfg.sparse_method == "bcs_fast_rvm":
        return sparse_recovery_bcs_fast_rvm(
            observed,
            dictionary,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    if cfg.sparse_method == "bcs_em":
        return sparse_recovery_bcs_em(
            observed,
            dictionary,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            alpha_max=cfg.bcs_alpha_max,
            damping=cfg.bcs_damping,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    weights = sparse_recovery_fista(
        observed,
        dictionary,
        cfg.l1_lambda,
        cfg.fista_max_iter,
        cfg.fista_tol,
        coefficient_scale=power_scale,
    )
    return SparseRecoveryResult(
        weights=weights,
        solver="fista",
        iterations=cfg.fista_max_iter,
        residual_norm=float(np.linalg.norm(dictionary @ weights - np.asarray(observed, dtype=float))),
        active_count=int(np.count_nonzero(weights > max(1e-15, 1e-12 * float(np.max(weights))))),
    )


def adaptive_candidate_mask(sparse_weights: np.ndarray, n_sources: int) -> np.ndarray:
    """Apply the paper's Eq. (23) literally: Thr=max(s)-std(s).

    There is deliberately no hidden top-K/top-6K rescue.  If the threshold does not
    leave at least K candidates, the caller must treat that realization as a sparse-stage
    failure rather than silently changing the algorithm.
    """
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    if len(s) < n_sources:
        raise ValueError("sparse vector is shorter than number of sources")
    thr = float(np.max(s) - np.std(s))
    return s >= thr


def _sparse_threshold_diagnostics(
    sparse_weights: np.ndarray,
    n_sources: int,
    *,
    solver: str = "",
) -> tuple[float, np.ndarray, int]:
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    thr = float(np.max(s) - np.std(s))
    mask = s >= thr
    nonzero = int(np.count_nonzero(s > max(1e-15, 1e-12 * float(np.max(s)))))
    if int(mask.sum()) < n_sources:
        raise SparseCandidateError(
            thr, int(mask.sum()), nonzero, n_sources, solver=solver
        )
    return thr, mask, nonzero


def weighted_cluster_centers(
    points: np.ndarray,
    weights: np.ndarray,
    labels: np.ndarray,
    k: int,
) -> np.ndarray:
    """Paper Eq. (24): sparse-power-weighted average inside each K-means cluster."""
    p = np.atleast_2d(np.asarray(points, dtype=float))
    w = np.asarray(weights, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if len(p) != len(w) or len(p) != len(labels):
        raise ValueError("points, weights, and labels must have equal length")
    centers = np.empty((k, 2), dtype=float)
    for cid in range(k):
        members = labels == cid
        if not np.any(members):
            raise RuntimeError(f"empty K-means cluster {cid}")
        ww = np.maximum(w[members], 0.0)
        if float(ww.sum()) <= 0.0:
            centers[cid] = p[members].mean(axis=0)
        else:
            centers[cid] = np.average(p[members], axis=0, weights=ww)
    return centers


def sparse_kmeans_initializer(
    observed: np.ndarray,
    sensors: np.ndarray,
    grid: np.ndarray,
    cfg: MultiSourceConfig,
    seed: int | None = None,
) -> SparseInitialization:
    Phi = localization_dictionary(sensors, grid, cfg.path_loss_exponent)
    recovery = _run_sparse_recovery(observed, Phi, cfg)
    s = recovery.weights
    thr, mask, nonzero = _sparse_threshold_diagnostics(
        s, cfg.n_sources, solver=recovery.solver
    )
    pts = grid[mask]
    ww = s[mask]
    if len(pts) == cfg.n_sources:
        centers = pts.copy()
    else:
        clusters = cluster_candidates(pts, k=cfg.n_sources, seed=seed)
        centers = weighted_cluster_centers(pts, ww, clusters.labels, cfg.n_sources)
    return SparseInitialization(
        centers, s, mask, thr, nonzero,
        solver=recovery.solver,
        solver_iterations=recovery.iterations,
    )


def match_centers_to_reference(
    centers: np.ndarray, reference_positions: np.ndarray
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Order new K-means centers to preserve source/power identity across SDU iterations."""
    c = np.atleast_2d(np.asarray(centers, dtype=float))
    ref = np.atleast_2d(np.asarray(reference_positions, dtype=float))
    if c.shape != ref.shape:
        raise ValueError(f"center/reference shapes must match, got {c.shape} vs {ref.shape}")
    cost = _pairwise_distances(ref, c)
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(ref), dtype=int)
    perm[rows] = cols
    return c[perm].copy(), tuple(int(x) for x in perm)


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
    if np.any(powers <= 0) or sigma_db <= 0:
        return 1e100
    mu, var_log = fenton_wilkinson_terms(
        sensors, positions, powers, sigma_db, cfg.path_loss_exponent
    )
    y = np.log(np.maximum(np.asarray(observed, dtype=float), np.finfo(float).tiny))
    obj = np.log(var_log) + np.square(y - mu) / var_log
    return float(np.sum(obj)) if np.all(np.isfinite(obj)) else 1e100


def refine_ml_slsqp(
    observed: np.ndarray,
    sensors: np.ndarray,
    initial_positions: np.ndarray,
    initial_powers_mw: np.ndarray,
    initial_sigma_db: float,
    cfg: MultiSourceConfig,
) -> MultiSourceEstimate:
    """Refine the F-W ML objective with SLSQP in dimensionless coordinates."""
    K = cfg.n_sources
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
    bounds: list[tuple[float, float]] = [(0.0, 1.0)] * (2 * K)
    # Match the feasible boxes used in the paper-style simulation study.
    bounds.extend([(cfg.power_low_mw / power_scale, cfg.power_high_mw / power_scale)] * K)
    bounds.append((cfg.shadow_sigma_low_db / sigma_scale, cfg.shadow_sigma_high_db / sigma_scale))

    def scaled_objective(u: np.ndarray) -> float:
        return fenton_wilkinson_objective(pack_real(u), observed, sensors, cfg)

    result = minimize(
        scaled_objective,
        u0,
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": cfg.ml_max_iter, "ftol": 1e-9, "disp": False},
    )
    x = pack_real(np.asarray(result.x, dtype=float))
    return MultiSourceEstimate(
        positions=x[: 2 * K].reshape(K, 2),
        powers_mw=x[2 * K : 3 * K].copy(),
        shadow_sigma_db=float(x[-1]),
        objective=float(result.fun),
        converged=bool(result.success and np.isfinite(result.fun)),
        iterations=1,
        sparse_support_size=0,
        sparse_centers=p0.copy(),
        ml_objective_history=(float(result.fun),),
    )

def _replace_weak_grid_points(grid: np.ndarray, sparse_weights: np.ndarray, positions: np.ndarray) -> np.ndarray:
    new_grid = np.asarray(grid, dtype=float).copy()
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    positive = np.flatnonzero(s > max(1e-15, 1e-12 * float(np.max(s))))
    k = len(positions)
    if len(positive) >= k:
        drop = positive[np.argsort(s[positive])[:k]]
    else:
        drop = np.argsort(s)[:k]
    new_grid[drop] = np.asarray(positions, dtype=float)
    return new_grid


def estimate_multisource(
    observed: np.ndarray,
    sensors: np.ndarray,
    cfg: MultiSourceConfig,
    *,
    iterations: int | None = None,
    seed: int | None = None,
    refine: bool = True,
) -> MultiSourceEstimate:
    """Run SR/K-means initialization and optional SDU ML refinement.

    ``iterations=1`` corresponds to the SR-ML ablation (no dictionary update).
    Later iterations reuse the previous ML powers/sigma exactly as in Algorithm 1.
    Because K-means labels are arbitrary, new centers are explicitly matched to the
    previous ML source positions before those powers are reused.
    """
    n_iter = cfg.sdu_iterations if iterations is None else int(iterations)
    if n_iter <= 0:
        raise ValueError("iterations must be positive")
    grid = regular_grid(cfg)
    powers = np.full(cfg.n_sources, 0.5 * (cfg.power_low_mw + cfg.power_high_mw))
    sigma_db = 0.5 * (cfg.shadow_sigma_low_db + cfg.shadow_sigma_high_db)
    last_init: SparseInitialization | None = None
    last_est: MultiSourceEstimate | None = None
    objective_history: list[float] = []
    match_history: list[tuple[int, ...]] = []

    for i in range(n_iter):
        try:
            init = sparse_kmeans_initializer(
                observed, sensors, grid, cfg, None if seed is None else seed + i
            )
        except SparseCandidateError as exc:
            raise SparseCandidateError(
                exc.threshold,
                exc.candidate_count,
                exc.nonzero_count,
                exc.n_sources,
                solver=exc.solver or cfg.sparse_method,
                iteration=i + 1,
            ) from exc
        centers = init.centers
        if last_est is not None:
            centers, perm = match_centers_to_reference(centers, last_est.positions)
        else:
            perm = tuple(range(cfg.n_sources))
        match_history.append(perm)
        last_init = SparseInitialization(
            centers=centers, weights=init.weights, mask=init.mask,
            threshold=init.threshold, nonzero_count=init.nonzero_count,
            solver=init.solver, solver_iterations=init.solver_iterations,
        )

        if not refine:
            return MultiSourceEstimate(
                positions=centers.copy(),
                powers_mw=powers.copy(),
                shadow_sigma_db=sigma_db,
                objective=float("nan"),
                converged=True,
                iterations=1,
                sparse_support_size=int(init.mask.sum()),
                sparse_centers=centers.copy(),
                sparse_threshold=float(init.threshold),
                sparse_nonzero_count=int(init.nonzero_count),
                sparse_threshold_valid=True,
                ml_objective_history=(),
                center_match_history=tuple(match_history),
            )

        last_est = refine_ml_slsqp(observed, sensors, centers, powers, sigma_db, cfg)
        objective_history.append(float(last_est.objective))
        powers = last_est.powers_mw.copy()
        sigma_db = last_est.shadow_sigma_db
        if i + 1 < n_iter:
            grid = _replace_weak_grid_points(grid, init.weights, last_est.positions)

    assert last_est is not None and last_init is not None
    return MultiSourceEstimate(
        positions=last_est.positions,
        powers_mw=last_est.powers_mw,
        shadow_sigma_db=last_est.shadow_sigma_db,
        objective=last_est.objective,
        converged=last_est.converged,
        iterations=n_iter,
        sparse_support_size=int(last_init.mask.sum()),
        sparse_centers=last_init.centers.copy(),
        sparse_threshold=float(last_init.threshold),
        sparse_nonzero_count=int(last_init.nonzero_count),
        sparse_threshold_valid=True,
        ml_objective_history=tuple(objective_history),
        center_match_history=tuple(match_history),
    )


def matched_position_errors(true_positions: np.ndarray, estimated_positions: np.ndarray) -> np.ndarray:
    true = np.atleast_2d(np.asarray(true_positions, dtype=float))
    est = np.atleast_2d(np.asarray(estimated_positions, dtype=float))
    if true.shape != est.shape:
        raise ValueError(f"true and estimated source arrays must have same shape, got {true.shape} vs {est.shape}")
    d = _pairwise_distances(true, est)
    rows, cols = linear_sum_assignment(d)
    return d[rows, cols]


def relative_rmse(errors_m: Iterable[float], cfg: MultiSourceConfig) -> float:
    e = np.asarray(list(errors_m), dtype=float)
    if e.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(e**2) / cfg.area_m2))
