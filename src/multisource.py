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

It is a structural reproduction, not a byte-for-byte implementation of the paper:
the paper uses Bayesian Compressive Sensing (BCS), while BasinLoc uses a compact
non-negative FISTA solver for the relaxed l1 problem in Eq. (22).  Everything after
that sparse-recovery step follows the paper's stated equations closely enough to test
its qualitative claims (shadowing, sensor-count, source-count, and SDU-iteration
trends) without importing a separate BCS package.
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
    l1_lambda: float = 1e-3
    sdu_iterations: int = 7
    fista_max_iter: int = 2500
    fista_tol: float = 1e-8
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
) -> np.ndarray:
    """Solve a normalized non-negative l1 sparse recovery with FISTA.

    The paper solves its relaxed Eq. (22) with Bayesian Compressive Sensing.  We keep
    the same objective shape but normalize the observation and dictionary columns
    before FISTA so the paper's ``lambda=1e-3`` is numerically meaningful across
    random sensor geometries.  The returned coefficients are mapped back to physical
    power units.
    """
    r = np.asarray(observed, dtype=float).reshape(-1)
    A = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A.shape[0] != len(r):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("sparse recovery inputs must be finite and RSS must be non-negative")

    col_norm = np.maximum(np.linalg.norm(A, axis=0), 1e-15)
    r_norm = max(float(np.linalg.norm(r)), 1e-15)
    B = A / col_norm[None, :]
    y_obs = r / r_norm

    # Frobenius norm is an inexpensive upper bound on the spectral norm, hence this
    # is a safe Lipschitz constant for grad ||y-Bx||^2.
    L = max(2.0 * float(np.sum(B * B)), 1e-12)
    threshold = lam / L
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
    return x * r_norm / col_norm

def adaptive_candidate_mask(sparse_weights: np.ndarray, n_sources: int) -> np.ndarray:
    """Paper Eq. (23): Thr=max(s)-std(s), with a safe K-candidate fallback."""
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    if len(s) < n_sources:
        raise ValueError("sparse vector is shorter than number of sources")
    thr = float(np.max(s) - np.std(s))
    mask = s >= thr
    if int(mask.sum()) < n_sources + 1:
        # BCS in the paper typically leaves a cloud around off-grid sources.  A
        # finite-dimensional FISTA solution can be sharper; keep several strongest
        # coefficients so K-means still performs the intended off-grid aggregation.
        keep = min(len(s), max(n_sources + 1, 6 * n_sources))
        idx = np.argsort(s)[-keep:]
        mask = np.zeros_like(s, dtype=bool)
        mask[idx] = True
    return mask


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Phi = localization_dictionary(sensors, grid, cfg.path_loss_exponent)
    s = sparse_recovery_fista(observed, Phi, cfg.l1_lambda, cfg.fista_max_iter, cfg.fista_tol)
    mask = adaptive_candidate_mask(s, cfg.n_sources)
    pts = grid[mask]
    ww = s[mask]
    # In a pathological perfectly sparse case candidate count can equal K, while the
    # generic K-means helper requires k<n. Those points already define the centers.
    if len(pts) == cfg.n_sources:
        return pts.copy(), s, mask
    clusters = cluster_candidates(pts, k=cfg.n_sources, seed=seed)
    centers = weighted_cluster_centers(pts, ww, clusters.labels, cfg.n_sources)
    return centers, s, mask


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

    ``iterations=1`` corresponds to the paper's SR-ML ablation (no dictionary update).
    ``iterations=7`` corresponds to the paper's chosen SDU iteration count.
    ``refine=False`` returns the sparse/K-means rough locations only.
    """
    n_iter = cfg.sdu_iterations if iterations is None else int(iterations)
    if n_iter <= 0:
        raise ValueError("iterations must be positive")
    grid = regular_grid(cfg)
    powers = np.full(cfg.n_sources, 0.5 * (cfg.power_low_mw + cfg.power_high_mw))
    sigma_db = 0.5 * (cfg.shadow_sigma_low_db + cfg.shadow_sigma_high_db)
    last_centers = np.empty((cfg.n_sources, 2), dtype=float)
    last_s = np.zeros(len(grid), dtype=float)
    last_mask = np.zeros(len(grid), dtype=bool)
    last_est: MultiSourceEstimate | None = None

    for i in range(n_iter):
        centers, s, mask = sparse_kmeans_initializer(
            observed, sensors, grid, cfg, None if seed is None else seed + i
        )
        last_centers, last_s, last_mask = centers, s, mask
        if not refine:
            return MultiSourceEstimate(
                positions=centers.copy(),
                powers_mw=powers.copy(),
                shadow_sigma_db=sigma_db,
                objective=float("nan"),
                converged=True,
                iterations=1,
                sparse_support_size=int(mask.sum()),
                sparse_centers=centers.copy(),
            )
        last_est = refine_ml_slsqp(observed, sensors, centers, powers, sigma_db, cfg)
        powers = last_est.powers_mw
        sigma_db = last_est.shadow_sigma_db
        if i + 1 < n_iter:
            grid = _replace_weak_grid_points(grid, s, last_est.positions)

    assert last_est is not None
    return MultiSourceEstimate(
        positions=last_est.positions,
        powers_mw=last_est.powers_mw,
        shadow_sigma_db=last_est.shadow_sigma_db,
        objective=last_est.objective,
        converged=last_est.converged,
        iterations=n_iter,
        sparse_support_size=int(last_mask.sum()),
        sparse_centers=last_centers.copy(),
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
