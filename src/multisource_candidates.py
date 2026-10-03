"""Strict and experimental candidate selection and weighted clustering."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from .clustering import cluster_candidates
from .multisource_model import (MultiSourceConfig, SparseInitialization, SparseCandidateError,
    _pairwise_distances, localization_dictionary)
from .multisource_sparse import _run_sparse_recovery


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
