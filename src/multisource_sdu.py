"""Sparse dictionary update and the historical last-refinement pipeline."""
from __future__ import annotations

import numpy as np
from .multisource_model import (MultiSourceConfig, MultiSourceEstimate, SparseInitialization,
    SparseCandidateError, regular_grid)
from .multisource_candidates import sparse_kmeans_initializer, match_centers_to_reference
from .multisource_likelihood import refine_ml_slsqp


def _replace_weak_grid_points(grid: np.ndarray, sparse_weights: np.ndarray, positions: np.ndarray) -> np.ndarray:
    new_grid = np.asarray(grid, dtype=float).copy()
    s = np.asarray(sparse_weights, dtype=float).reshape(-1)
    scale = max(float(np.max(np.abs(s))), 1.0)
    active = np.flatnonzero(np.abs(s) > max(1e-15, 1e-12 * scale))
    k = len(positions)
    if len(active) >= k:
        # Explicit implementation choice for signed BCS coefficients: weakest
        # absolute magnitude, not smallest signed value. See the manuscript's
        # policy disclosure; equivalence to the authors' implementation is unverified.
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
