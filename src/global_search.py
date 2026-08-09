"""Cost-aware start selection alternatives to spatial K-means.

K-means groups coordinates without looking at the objective.  The reduction-style
selector below instead asks whether a sampled point has a *better* sampled neighbour
inside a critical radius.  Only sample-local minima survive, which is the core idea
behind MLSL reduction rules.  This finite implementation makes no asymptotic claim;
it exists as a transparent, budget-controlled comparator for the K-means proxy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .candidates import CandidateSet
from .geometry import GeoConfig
from .propagation import MeasurementConfig
from .solver import SolveResult, SolverConfig, solve_localization


@dataclass(frozen=True)
class StartSelection:
    """Selected candidate indices and the reduction radius that produced them."""

    indices: np.ndarray
    radius_m: float
    n_sample_local_minima: int

    @property
    def n_starts(self) -> int:
        return int(len(self.indices))


def reduction_radius_m(
    n_samples: int,
    geo: GeoConfig,
    sigma: float = 2.0,
) -> float:
    """Two-dimensional shrinking critical radius used by the finite selector.

    ``sqrt(area * sigma * log(n) / (pi*n))`` has the MLSL critical-radius scaling
    ``(log(n)/n)^(1/d)`` for ``d=2``. ``sigma`` is exposed and must be calibrated in
    experiments rather than treated as a universal constant.
    """
    if n_samples < 2:
        return float("inf")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    area = geo.extent_e_m * geo.extent_n_m
    return float(np.sqrt(area * sigma * np.log(n_samples) / (np.pi * n_samples)))


def select_reduction_starts(
    candidates: CandidateSet,
    geo: GeoConfig,
    max_starts: int = 3,
    radius_m: float | None = None,
    radius_sigma: float = 2.0,
) -> StartSelection:
    """Select lowest-cost sampled local minima under a critical-distance rule."""
    if max_starts <= 0:
        raise ValueError(f"max_starts must be positive, got {max_starts}")
    points = np.asarray(candidates.points, dtype=float)
    costs = np.asarray(candidates.costs, dtype=float)
    radius = (
        reduction_radius_m(len(points), geo, radius_sigma)
        if radius_m is None else float(radius_m)
    )
    if radius <= 0.0:
        raise ValueError(f"radius_m must be positive, got {radius}")

    finite = np.flatnonzero(np.isfinite(costs) & np.all(np.isfinite(points), axis=1))
    if len(finite) == 0:
        raise ValueError("candidate set contains no finite point/cost pair")
    local_minima: list[int] = []
    for idx in finite:
        better = finite[costs[finite] < costs[idx]]
        if len(better) == 0 or np.all(
            np.linalg.norm(points[better] - points[idx], axis=1) > radius
        ):
            local_minima.append(int(idx))

    ordered = sorted(local_minima, key=lambda i: (costs[i], i))
    selected = np.asarray(ordered[:max_starts], dtype=int)
    return StartSelection(
        indices=selected,
        radius_m=radius,
        n_sample_local_minima=len(local_minima),
    )


def solve_reduction_multistart(
    candidates: CandidateSet,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    max_starts: int = 3,
    radius_m: float | None = None,
    radius_sigma: float = 2.0,
) -> tuple[StartSelection, list[SolveResult]]:
    """Select cost-aware starts and run one local solve from each selected point."""
    selection = select_reduction_starts(
        candidates, cfg.geo, max_starts=max_starts, radius_m=radius_m,
        radius_sigma=radius_sigma,
    )
    results = [
        solve_localization(z, anchors, cfg, meas_cfg, x0=candidates.points[i])
        for i in selection.indices
    ]
    return selection, results
