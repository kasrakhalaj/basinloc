"""Budgeted initializers for nonlinear RSS localization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import differential_evolution

from .propagation import MeasurementConfig, rssi_mean

if TYPE_CHECKING:
    from .solver import SolverConfig


def hu_transformed_ls_initializer(
    z: np.ndarray, anchors: np.ndarray, p0_dbm: float, beta: float,
    sigma_db: float = 0.0, d0_m: float = 1.0,
) -> np.ndarray:
    """Bias-corrected transformed least-squares start.

    This is the log-normal moment correction underlying Hu-style consistent
    linearization: RSS is transformed to squared range, its multiplicative noise
    bias is removed, and ``[x, y, ||p||^2]`` is solved linearly.  It is an
    initializer, not a replacement for likelihood optimization.
    """
    z = np.asarray(z, float)
    a = np.asarray(anchors, float)
    if len(z) != len(a) or len(a) < 3 or beta <= 0 or sigma_db < 0:
        raise ValueError("valid RSS for at least three anchors, beta>0 and sigma>=0 required")
    c = np.log(10.0) / (5.0 * beta)
    raw_d2 = d0_m**2 * np.exp(c * (p0_dbm - z))
    d2 = raw_d2 / np.exp(0.5 * c**2 * sigma_db**2)
    design = np.column_stack((2.0 * a, -np.ones(len(a))))
    rhs = np.sum(a*a, axis=1) - d2
    return np.linalg.lstsq(design, rhs, rcond=None)[0][:2]


@dataclass(frozen=True)
class DifferentialEvolutionStart:
    position: np.ndarray
    objective: float
    n_objective_evals: int
    converged: bool


def differential_evolution_starts(
    z: np.ndarray, anchors: np.ndarray,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    p0_dbm: float, beta: float, sigma_db: float, max_evals: int,
    n_starts: int = 3, seed: int = 0, d0_m: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Return the best distinct DE population members under a shared eval budget."""
    if max_evals < 10 or n_starts <= 0:
        raise ValueError("max_evals>=10 and n_starts>0 required")
    z, anchors = np.asarray(z, float), np.asarray(anchors, float)
    count = 0
    def objective(p):
        nonlocal count
        count += 1
        r = (z-rssi_mean(np.linalg.norm(anchors-p,axis=1),p0_dbm,beta,d0_m))/sigma_db
        return float(r@r)
    popsize = 5
    maxiter = max(0, max_evals//(2*popsize)-1)
    result = differential_evolution(objective,bounds,seed=seed,popsize=popsize,
        maxiter=maxiter,polish=False,workers=1,updating="immediate")
    order = np.argsort(result.population_energies)[:n_starts]
    return np.asarray(result.population[order],float), count


def differential_evolution_start(
    z: np.ndarray, anchors: np.ndarray, bounds: tuple[tuple[float, float], tuple[float, float]],
    p0_dbm: float, beta: float, sigma_db: float, max_evals: int,
    seed: int = 0, d0_m: float = 1.0,
) -> DifferentialEvolutionStart:
    """Global RSS start with an explicit objective-evaluation ceiling."""
    if max_evals < 10:
        raise ValueError("max_evals must be at least 10")
    z, anchors = np.asarray(z, float), np.asarray(anchors, float)
    count = 0

    def objective(p: np.ndarray) -> float:
        nonlocal count
        count += 1
        d = np.linalg.norm(anchors - p, axis=1)
        r = (z - rssi_mean(d, p0_dbm, beta, d0_m)) / sigma_db
        return float(r @ r)

    popsize = 5
    maxiter = max(0, max_evals // (2 * popsize) - 1)
    result = differential_evolution(objective, bounds, seed=seed, popsize=popsize,
                                    maxiter=maxiter, polish=False, workers=1, updating="immediate")
    return DifferentialEvolutionStart(result.x.copy(), float(result.fun), count, bool(result.success))


def differential_evolution_profiled_starts(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    max_evals: int,
    n_starts: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """DE starts using the *active mode's* profiled screening objective.

    The historical DE helper is intentionally specific to RSS localization with
    fixed ``P0`` and ``beta``.  Using it as a comparator for mode 2 is not fair: it
    searches the nominal mode-1 landscape while the other selectors rank positions
    by the mode-2 profiled objective.  This mode-aware variant evaluates each position
    through :func:`profile_nuisance_at_position`, so modes with nuisance variables
    are compared on the same conditional objective used by candidate prescreening.

    ``max_evals`` is an upper budget rounded down to complete DE population
    generations.  The returned count is the actual number of objective evaluations.
    """
    if max_evals < 10 or n_starts <= 0:
        raise ValueError("max_evals>=10 and n_starts>0 required")
    # Lazy import preserves the lightweight Hu/legacy initializers for environments
    # where CyIpopt is not installed. Profiling itself depends on the solver module.
    from .profiling import profile_nuisance_at_position

    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if len(z) != len(anchors):
        raise ValueError("measurement count must match anchor count")

    count = 0

    def profiled_objective(position: np.ndarray) -> float:
        nonlocal count
        count += 1
        return float(
            profile_nuisance_at_position(position, z, anchors, cfg, meas_cfg).objective
        )

    bounds = list(zip(cfg.geo.lower_bounds, cfg.geo.upper_bounds))
    popsize = 5
    population_size = popsize * 2  # dimension is exactly two (x, y)
    maxiter = max(0, max_evals // population_size - 1)
    result = differential_evolution(
        profiled_objective,
        bounds,
        seed=seed,
        popsize=popsize,
        maxiter=maxiter,
        polish=False,
        workers=1,
        updating="immediate",
    )
    order = np.argsort(result.population_energies, kind="stable")[:n_starts]
    return np.asarray(result.population[order], dtype=float), count
