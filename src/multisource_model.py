"""Configuration, result types, scene generation and assignment metrics."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Iterable
import numpy as np
from scipy.optimize import linear_sum_assignment

INVALID_OBJECTIVE = 1e100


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
    # Candidate extraction after sparse recovery. ``paper_eq23`` is the strict
    # published path. ``spatial_nms`` is an explicitly experimental alternative
    # that keeps a small pool of strong, spatially separated positive BCS peaks
    # before the same K-means / weighted-centroid stage.
    candidate_selection: str = "paper_eq23"
    candidate_pool_factor: int = 2
    candidate_min_separation_cells: float = 1.0
    l1_lambda: float = 1e-3
    sdu_iterations: int = 7
    fista_max_iter: int = 2500
    fista_tol: float = 1e-8
    # Ji/Xue/Carin BCS_fast_rvm.m uses at most 10,000 basis actions and
    # recommends eta=1e-8 for the marginal-likelihood stopping test.
    bcs_max_iter: int = 10000
    bcs_tol: float = 1e-8
    bcs_alpha_max: float = 1e12
    bcs_damping: float = 0.35
    bcs_initial_noise_fraction: float = 1e-2
    ml_max_iter: int = 400
    # ``generation_box`` preserves the historical reproduction behavior by
    # constraining P and sigma to the ranges used to *generate* simulations.
    # ``positive_only`` is an explicit paper-fidelity ablation: Eq. (12) prints
    # only ROI constraints, while positivity is retained because P and sigma are
    # physical positive quantities and the likelihood is undefined at/below zero.
    ml_bounds_mode: str = "generation_box"

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (int, float)) and not np.isfinite(value):
                raise ValueError(f"{item.name} must be finite")
        for name in ("n_sensors", "n_sources", "grid_points", "candidate_pool_factor",
                     "sdu_iterations", "fista_max_iter", "bcs_max_iter", "ml_max_iter"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.grid_points < 4 or self.fista_tol <= 0:
            raise ValueError("grid_points must be >=4 and fista_tol positive")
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
        if self.candidate_selection not in {"paper_eq23", "spatial_nms"}:
            raise ValueError("candidate_selection must be 'paper_eq23' or 'spatial_nms'")
        if self.candidate_pool_factor < 1:
            raise ValueError("candidate_pool_factor must be at least one")
        if self.candidate_min_separation_cells < 0 or not np.isfinite(self.candidate_min_separation_cells):
            raise ValueError("candidate_min_separation_cells must be finite and non-negative")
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
        if self.ml_bounds_mode not in {"generation_box", "positive_only"}:
            raise ValueError("ml_bounds_mode must be 'generation_box' or 'positive_only'")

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
    status: int = 0
    status_msg: str = ""
    n_objective_evals: int = 0


class EvaluationBudgetExceeded(RuntimeError):
    """A refinement exhausted its allocation; no incomplete probe is accepted."""

    def __init__(self, evaluations: int):
        self.evaluations = evaluations
        super().__init__(f"ML objective budget exhausted after {evaluations} evaluations")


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
    active_indices: tuple[int, ...] = ()
    noise_variance: float = float("nan")


class SparseCandidateError(RuntimeError):
    """Raised when sparse candidates cannot form K valid initial centers."""

    def __init__(
        self,
        threshold: float,
        candidate_count: int,
        nonzero_count: int,
        n_sources: int,
        *,
        solver: str = "",
        iteration: int | None = None,
        selection_mode: str = "paper_eq23",
        reason: str = "",
    ):
        self.threshold = float(threshold)
        self.candidate_count = int(candidate_count)
        self.nonzero_count = int(nonzero_count)
        self.n_sources = int(n_sources)
        self.solver = str(solver)
        self.iteration = None if iteration is None else int(iteration)
        self.selection_mode = str(selection_mode)
        self.reason = reason
        where = "" if iteration is None else f" at SDU iteration {iteration}"
        solver_text = "" if not solver else f" ({solver})"
        if self.selection_mode == "paper_eq23":
            detail = "Eq. (23) threshold"
            suffix = "no top-K fallback is permitted in the scientific path"
        else:
            detail = "experimental spatial-NMS candidate selection"
            suffix = "fewer than K positive spatial peaks were recovered"
        super().__init__(
            f"{detail}{solver_text}{where} retained {candidate_count} "
            f"candidates for K={n_sources}; {reason or suffix}"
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


def matched_position_errors(true_positions: np.ndarray, estimated_positions: np.ndarray) -> np.ndarray:
    true = np.atleast_2d(np.asarray(true_positions, dtype=float))
    est = np.atleast_2d(np.asarray(estimated_positions, dtype=float))
    if true.shape != est.shape:
        raise ValueError(f"true and estimated source arrays must have same shape, got {true.shape} vs {est.shape}")
    if true.ndim != 2 or true.shape[1] != 2 or not np.all(np.isfinite([true, est])):
        raise ValueError("source coordinates must be finite (K,2) arrays")
    d = _pairwise_distances(true, est)
    rows, cols = linear_sum_assignment(d**2)
    return d[rows, cols]


def relative_rmse(errors_m: Iterable[float], cfg: MultiSourceConfig) -> float:
    e = np.asarray(list(errors_m), dtype=float)
    if e.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(e**2) / cfg.area_m2))
