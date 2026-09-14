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

It is a structural reproduction of the localization paper, but the default BCS front
end now follows the public Ji/Xue/Carin ``BCS_fast_rvm.m`` reference semantics closely:
the same first-basis initialization, fixed noise variance during basis selection,
Tipping--Faul add/re-estimate/delete updates, stopping rule, and signed active weights
zero-padded back to the full grid. The older simultaneous ARD/BCS-EM and a
globally-scaled non-negative FISTA solver remain available only as explicit
diagnostics/ablations.

The paper's adaptive threshold is applied literally with no silent top-K rescue.  If
the sparse stage cannot supply K candidates, callers receive a structured failure so
experiments can report the failure rate rather than silently changing the algorithm.
K-means weighted averaging, Fenton-Wilkinson ML, center-identity matching between SDU
iterations, and dictionary updating otherwise follow the paper's stated flow.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from .clustering import cluster_candidates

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
    max_iter: int = 10000,
    tol: float = 1e-8,
    coefficient_scale: float = 1.0,
    initial_noise_fraction: float = 1e-2,
) -> SparseRecoveryResult:
    """Reference-semantics port of Ji/Xue/Carin ``BCS_fast_rvm.m``.

    The target localization paper explicitly says that its sparse stage adopts BCS.
    This routine follows Shihao Ji's public MATLAB reference implementation:

    * initialize the first relevance vector from ``(Phi.T @ t)^2 / ||phi_j||^2``;
    * keep the supplied noise variance fixed during sequential basis selection;
    * use the Tipping--Faul add/re-estimate/delete marginal-likelihood formulas;
    * stop with the MATLAB code's relative marginal-likelihood criterion;
    * return the signed posterior mean on the full, zero-padded grid support.

    ``initial_noise_fraction=1e-2`` corresponds to the reference recommendation
    ``sigma2 = std(t)^2 / 1e2`` for noisy/non-exactly-sparse data. NumPy uses
    ``ddof=1`` because MATLAB ``std(t)`` is normalized by N-1 by default.

    ``coefficient_scale`` is retained only for API compatibility with older BasinLoc
    revisions. The reference algorithm is run on the raw dictionary and observations;
    no per-column normalization, global coefficient rescaling, or post-hoc positivity
    clipping is applied.
    """
    t = np.asarray(observed, dtype=float).reshape(-1)
    Phi = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if Phi.shape[0] != len(t):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(Phi)) or not np.all(np.isfinite(t)):
        raise ValueError("BCS inputs must be finite")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if not 0.0 < initial_noise_fraction < 1.0:
        raise ValueError("initial_noise_fraction must be in (0,1)")

    n_obs, n_basis = Phi.shape
    if n_obs < 2:
        raise ValueError("BCS_fast_rvm requires at least two observations")

    phi2 = np.sum(Phi * Phi, axis=0)
    usable = phi2 > np.finfo(float).tiny
    if not np.any(usable):
        zeros = np.zeros(n_basis, dtype=float)
        return SparseRecoveryResult(
            weights=zeros,
            solver="bcs_fast_rvm",
            iterations=0,
            residual_norm=float(np.linalg.norm(t)),
            active_count=0,
            signed_weights=zeros.copy(),
            active_indices=(),
            noise_variance=float("nan"),
        )

    sample_var = float(np.std(t, ddof=1) ** 2)
    sigma2 = max(float(initial_noise_fraction) * sample_var, np.finfo(float).tiny)
    phit = Phi.T @ t
    ratio = np.full(n_basis, -np.inf, dtype=float)
    ratio[usable] = (phit[usable] ** 2) / phi2[usable]
    first = int(np.argmax(ratio))
    max_ratio = float(ratio[first])

    if not np.isfinite(max_ratio) or max_ratio <= sigma2:
        raise RuntimeError(
            "BCS_fast_rvm reference initialization requires "
            "max((Phi.T t)^2/||phi||^2) > sigma2; reduce initial_noise_fraction"
        )

    # MATLAB reference initialization.
    index: list[int] = [first]
    alpha = np.array([phi2[first] / (max_ratio - sigma2)], dtype=float)
    phi = Phi[:, [first]].copy()
    hessian = float(alpha[0] + phi2[first] / sigma2)
    Sig = np.array([[1.0 / hessian]], dtype=float)
    mu = np.array([Sig[0, 0] * phit[first] / sigma2], dtype=float)
    left = (Phi.T @ phi[:, 0]) / sigma2
    S = phi2 / sigma2 - Sig[0, 0] * left * left
    Q = phit / sigma2 - Sig[0, 0] * phit[first] / sigma2 * left

    ml_history: list[float] = []
    iterations = 0
    tiny = np.finfo(float).tiny

    for count in range(1, max_iter + 1):
        iterations = count
        active_idx = np.asarray(index, dtype=int)
        s_vec = S.copy()
        q_vec = Q.copy()

        denom = alpha - S[active_idx]
        if np.any(np.abs(denom) <= tiny):
            raise RuntimeError("BCS_fast_rvm encountered singular alpha-S")

        s_vec[active_idx] = alpha * S[active_idx] / denom
        q_vec[active_idx] = alpha * Q[active_idx] / denom
        theta = q_vec * q_vec - s_vec

        ml = np.full(n_basis, -np.inf, dtype=float)
        positive_theta = np.flatnonzero(theta > 0.0)
        position = {basis: pos for pos, basis in enumerate(index)}

        # Re-estimate active bases with theta > 0.
        ire = np.asarray([j for j in positive_theta if j in position], dtype=int)
        if ire.size:
            which = np.asarray([position[int(j)] for j in ire], dtype=int)
            Alpha = s_vec[ire] ** 2 / theta[ire]
            delta = (alpha[which] - Alpha) / (Alpha * alpha[which])
            arg = 1.0 + S[ire] * delta
            valid = arg > 0.0
            values = np.full(ire.size, -np.inf, dtype=float)
            values[valid] = (
                Q[ire[valid]] ** 2 * delta[valid] / arg[valid]
                - np.log(arg[valid])
            )
            ml[ire] = values

        # Add inactive bases with theta > 0.
        iad = np.asarray([j for j in positive_theta if j not in position], dtype=int)
        if iad.size:
            valid = (S[iad] > 0.0) & (Q[iad] != 0.0)
            values = np.full(iad.size, -np.inf, dtype=float)
            ii = iad[valid]
            values[valid] = (
                (Q[ii] ** 2 - S[ii]) / S[ii]
                + np.log(S[ii] / (Q[ii] ** 2))
            )
            ml[iad] = values

        # Delete active bases with theta <= 0.
        nonpositive_theta = np.flatnonzero(theta <= 0.0)
        ide = np.asarray([j for j in nonpositive_theta if j in position], dtype=int)
        if ide.size:
            which = np.asarray([position[int(j)] for j in ide], dtype=int)
            arg = 1.0 - S[ide] / alpha[which]
            valid = (arg > 0.0) & ((S[ide] - alpha[which]) != 0.0)
            values = np.full(ide.size, -np.inf, dtype=float)
            values[valid] = (
                Q[ide[valid]] ** 2
                / (S[ide[valid]] - alpha[which[valid]])
                - np.log(arg[valid])
            )
            ml[ide] = values

        chosen = int(np.argmax(ml))
        best_ml = float(ml[chosen])
        if not np.isfinite(best_ml):
            break

        ml_history.append(best_ml)
        if (
            count > 2
            and len(ml_history) >= 2
            and abs(ml_history[-1] - ml_history[-2])
            < abs(ml_history[-1] - ml_history[0]) * tol
        ):
            break

        which = position.get(chosen)
        if theta[chosen] > 0.0:
            Alpha = float(s_vec[chosen] ** 2 / theta[chosen])

            if which is not None:  # re-estimate
                Sigii = float(Sig[which, which])
                mui = float(mu[which])
                Sigi = Sig[:, which].copy()
                delta = Alpha - float(alpha[which])
                kappa = delta / (1.0 + Sigii * delta)
                mu = mu - kappa * mui * Sigi
                Sig = Sig - kappa * np.outer(Sigi, Sigi)
                comm = (Phi.T @ (phi @ Sigi)) / sigma2
                S = S + kappa * comm * comm
                Q = Q + kappa * mui * comm
                alpha[which] = Alpha

            else:  # add
                phii = Phi[:, chosen]
                Sigii = 1.0 / (Alpha + S[chosen])
                mui = Sigii * Q[chosen]
                comm1 = (Sig @ (phi.T @ phii)) / sigma2
                ei = phii - phi @ comm1
                off = -Sigii * comm1
                Sig = np.block([
                    [Sig + Sigii * np.outer(comm1, comm1), off[:, None]],
                    [off[None, :], np.array([[Sigii]])],
                ])
                mu = np.concatenate([mu - mui * comm1, [mui]])
                comm2 = (Phi.T @ ei) / sigma2
                S = S - Sigii * comm2 * comm2
                Q = Q - mui * comm2
                index.append(chosen)
                alpha = np.concatenate([alpha, [Alpha]])
                phi = np.column_stack([phi, phii])

        elif which is not None:  # delete
            if len(index) == 1:
                break
            Sigii = float(Sig[which, which])
            mui = float(mu[which])
            Sigi = Sig[:, which].copy()
            Sig = Sig - np.outer(Sigi, Sigi) / Sigii
            Sig = np.delete(np.delete(Sig, which, axis=0), which, axis=1)
            mu = mu - (mui / Sigii) * Sigi
            mu = np.delete(mu, which)
            comm = (Phi.T @ (phi @ Sigi)) / sigma2
            S = S + comm * comm / Sigii
            Q = Q + (mui / Sigii) * comm
            index.pop(which)
            alpha = np.delete(alpha, which)
            phi = np.delete(phi, which, axis=1)

    full = np.zeros(n_basis, dtype=float)
    used = np.asarray(index, dtype=int)
    full[used] = mu

    residual = t - phi @ mu
    noise_denom = float(n_obs - len(index) + alpha @ np.diag(Sig))
    sigma2_reestimated = (
        float(np.dot(residual, residual)) / noise_denom
        if noise_denom > tiny
        else float("nan")
    )

    return SparseRecoveryResult(
        weights=full,
        solver="bcs_fast_rvm",
        iterations=iterations,
        residual_norm=float(np.linalg.norm(Phi @ full - t)),
        active_count=int(len(used)),
        signed_weights=full.copy(),
        active_indices=tuple(int(j) for j in used),
        noise_variance=sigma2_reestimated,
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
    std = float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    thr = float(np.max(s) - std)
    return s >= thr


def _sparse_threshold_diagnostics(
    sparse_weights: np.ndarray,
    n_sources: int,
    *,
    solver: str = "",
) -> tuple[float, np.ndarray, int]:
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    std = float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    thr = float(np.max(s) - std)
    mask = s >= thr
    scale = max(float(np.max(np.abs(s))), 1.0)
    nonzero = int(np.count_nonzero(np.abs(s) > max(1e-15, 1e-12 * scale)))
    if int(mask.sum()) < n_sources:
        raise SparseCandidateError(
            thr, int(mask.sum()), nonzero, n_sources, solver=solver
        )
    return thr, mask, nonzero


def spatial_nms_candidate_mask(
    sparse_weights: np.ndarray,
    grid: np.ndarray,
    n_sources: int,
    *,
    pool_factor: int = 2,
    min_separation_cells: float = 1.0,
) -> np.ndarray:
    """Experimental candidate extraction from spatially separated positive peaks.

    This is intentionally *not* presented as Eq. (23).  It is a conservative
    replacement experiment motivated by the diagnostic observation that the BCS
    posterior often contains good source-near peaks even when the global
    ``max(s)-std(s)`` threshold retains fewer than ``K`` points.

    The routine ranks only positive sparse coefficients (physical source-power
    candidates), greedily suppresses peaks closer than ``min_separation_cells``
    grid spacings, and retains at most ``pool_factor*K`` points.  It never invents
    candidates: if fewer than ``K`` positive spatial peaks exist, the caller still
    receives a structured sparse-candidate failure.
    """
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    g = np.atleast_2d(np.asarray(grid, dtype=float))
    if len(s) != len(g):
        raise ValueError("sparse_weights and grid must have equal length")
    if len(s) < n_sources:
        raise ValueError("sparse vector is shorter than number of sources")
    if pool_factor < 1:
        raise ValueError("pool_factor must be at least one")
    if min_separation_cells < 0 or not np.isfinite(min_separation_cells):
        raise ValueError("min_separation_cells must be finite and non-negative")

    # The initial paper grid is square, but SDU later replaces a few grid points by
    # continuous ML positions.  Using the minimum difference between unique x/y
    # values would therefore collapse the separation radius after the first update.
    # Recover the *nominal* cell spacing from the grid cardinality and ROI span.
    side = int(round(np.sqrt(len(g))))
    if side > 1 and side * side == len(g):
        dx = float(np.ptp(g[:, 0])) / float(side - 1)
        dy = float(np.ptp(g[:, 1])) / float(side - 1)
        cell = min(x for x in (dx, dy) if x > 0.0)
    else:
        ux = np.unique(g[:, 0])
        uy = np.unique(g[:, 1])
        dx = float(np.min(np.diff(ux))) if len(ux) > 1 else float("inf")
        dy = float(np.min(np.diff(uy))) if len(uy) > 1 else float("inf")
        cell = min(dx, dy)
    min_sep_m = float(min_separation_cells) * cell if np.isfinite(cell) else 0.0

    positive = np.maximum(s, 0.0)
    scale = max(float(np.max(positive)), 1.0)
    eps = max(1e-15, 1e-12 * scale)
    order = np.argsort(positive)[::-1]
    target = int(pool_factor) * int(n_sources)
    selected: list[int] = []
    for raw_idx in order:
        idx = int(raw_idx)
        if positive[idx] <= eps:
            break
        if min_sep_m > 0.0 and selected:
            distances = np.linalg.norm(g[np.asarray(selected)] - g[idx], axis=1)
            # Equality is suppressed: with a 100 m grid and one-cell setting,
            # direct horizontal/vertical neighbors are treated as one peak region.
            if np.any(distances <= min_sep_m + 1e-12):
                continue
        selected.append(idx)
        if len(selected) >= target:
            break

    mask = np.zeros(len(s), dtype=bool)
    mask[selected] = True
    return mask


def _candidate_selection_diagnostics(
    sparse_weights: np.ndarray,
    grid: np.ndarray,
    cfg: MultiSourceConfig,
    *,
    solver: str = "",
) -> tuple[float, np.ndarray, int]:
    """Select sparse candidates under the configured strict/experimental policy."""
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    scale = max(float(np.max(np.abs(s))), 1.0)
    nonzero = int(np.count_nonzero(np.abs(s) > max(1e-15, 1e-12 * scale)))
    if cfg.candidate_selection == "paper_eq23":
        return _sparse_threshold_diagnostics(s, cfg.n_sources, solver=solver)

    mask = spatial_nms_candidate_mask(
        s,
        grid,
        cfg.n_sources,
        pool_factor=cfg.candidate_pool_factor,
        min_separation_cells=cfg.candidate_min_separation_cells,
    )
    count = int(mask.sum())
    if count < cfg.n_sources:
        # ``threshold=nan`` makes it impossible to misread this as an Eq. (23)
        # numerical threshold failure while preserving the existing structured
        # exception fields used by the experiment harness.
        raise SparseCandidateError(
            float("nan"), count, nonzero, cfg.n_sources, solver=solver,
            selection_mode="spatial_nms",
        )
    return float("nan"), mask, nonzero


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
        ww = w[members]
        denom = float(np.sum(ww))
        if abs(denom) <= 1e-15 * max(1.0, float(np.sum(np.abs(ww)))):
            raise RuntimeError(f"Eq. (24) weighted center is undefined for cluster {cid}")
        centers[cid] = np.sum(p[members] * ww[:, None], axis=0) / denom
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
    thr, mask, nonzero = _candidate_selection_diagnostics(
        s, grid, cfg, solver=recovery.solver
    )
    pts = grid[mask]
    # Eq. (24) uses sparse power as a positive weight.  The strict paper path is
    # unchanged.  The experimental spatial path deliberately admits only positive
    # peaks, so clipping here is a no-op there and keeps the weighted center valid.
    ww = s[mask] if cfg.candidate_selection == "paper_eq23" else np.maximum(s[mask], 0.0)
    try:
        if not np.all(np.isfinite(ww)) or not np.any(ww != 0):
            raise ValueError("zero or non-finite selected weights")
        if len(np.unique(pts, axis=0)) < cfg.n_sources:
            raise ValueError("fewer than K distinct selected coordinates")
        if len(pts) == cfg.n_sources:
            centers = pts.copy()
        else:
            clusters = cluster_candidates(pts, k=cfg.n_sources, seed=seed)
            centers = weighted_cluster_centers(pts, ww, clusters.labels, cfg.n_sources)
        if not np.all(np.isfinite(centers)):
            raise ValueError("non-finite weighted centers")
    except (ValueError, RuntimeError) as exc:
        raise SparseCandidateError(thr, len(pts), nonzero, cfg.n_sources, solver=recovery.solver,
                                   selection_mode=cfg.candidate_selection, reason=str(exc)) from exc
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

def _replace_weak_grid_points(grid: np.ndarray, sparse_weights: np.ndarray, positions: np.ndarray) -> np.ndarray:
    new_grid = np.asarray(grid, dtype=float).copy()
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    scale = max(float(np.max(np.abs(s))), 1.0)
    active = np.flatnonzero(np.abs(s) > max(1e-15, 1e-12 * scale))
    k = len(positions)
    if len(active) >= k:
        # The paper assumes power-like non-negative sparse entries. With the signed
        # reference BCS posterior, absolute magnitude is the consistent notion of
        # "weakest non-zero contribution" for the SDU replacement step.
        drop = active[np.argsort(np.abs(s[active]))[:k]]
    else:
        drop = np.argsort(np.abs(s))[:k]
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
    total_objective_evals = 0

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
                selection_mode=exc.selection_mode,
                reason=exc.reason,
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
        total_objective_evals += last_est.n_objective_evals
        objective_history.append(float(last_est.objective))
        if not last_est.converged:
            break  # a failed ML point must not seed the next dictionary update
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
        iterations=len(objective_history),
        sparse_support_size=int(last_init.mask.sum()),
        sparse_centers=last_init.centers.copy(),
        sparse_threshold=float(last_init.threshold),
        sparse_nonzero_count=int(last_init.nonzero_count),
        sparse_threshold_valid=True,
        ml_objective_history=tuple(objective_history),
        center_match_history=tuple(match_history),
        status=last_est.status,
        status_msg=last_est.status_msg,
        n_objective_evals=total_objective_evals,
    )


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
