"""Candidate generation and cost prescreening - the cheap half of MLSL.

The multistart idea this project implements (Rinnooy Kan & Timmer 1987, "Stochastic
Global Optimization Methods, Parts I & II") splits global optimization into a cheap
screening stage and an expensive local stage:

1. scatter many candidate starting points across the domain (this module),
2. score them with a *cheap* criterion and discard the hopeless ones (this module),
3. cluster the survivors into basins of attraction (:mod:`src.clustering`),
4. run the expensive local solver once per basin rather than once per candidate.

Here the cheap criterion is a single evaluation of the *same* objective IPOPT would
minimize - no solve, just one function call per point. 50 points in, 30 out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .geometry import DEFAULT_GEO, GeoConfig
from .propagation import MeasurementConfig
from .profiling import profile_nuisance_at_position
from .solver import SolverConfig, objective

#: Number of candidate starting points generated per run.
DEFAULT_N_CANDIDATES = 50

#: Number kept after the cost prescreen.
DEFAULT_N_SURVIVORS = 30


@dataclass(frozen=True)
class CandidateSet:
    """All candidates plus the prescreen outcome.

    The full set is retained (not just the survivors) because the visualization draws
    all 50 raw points faintly and the 30 survivors prominently, and because the
    pipeline reports final costs against the *original* cost distribution.

    Attributes
    ----------
    points:
        All generated candidates, shape ``(n, 2)``, ENU metres.
    costs:
        Raw objective value at each candidate, shape ``(n,)``, same ordering.
    survivor_idx:
        Indices into ``points`` of the kept candidates, ordered best cost first.
    """

    points: np.ndarray
    costs: np.ndarray
    survivor_idx: np.ndarray

    @property
    def survivors(self) -> np.ndarray:
        """The kept candidate positions, shape ``(k, 2)``, best first."""
        return self.points[self.survivor_idx]

    @property
    def survivor_costs(self) -> np.ndarray:
        """Costs of the kept candidates, shape ``(k,)``, ascending."""
        return self.costs[self.survivor_idx]

    @property
    def median_cost(self) -> float:
        """Median cost over *all* candidates - the pipeline's improvement baseline."""
        return float(np.median(self.costs))

    @property
    def best_cost(self) -> float:
        """Lowest raw candidate cost, before any local solve."""
        return float(np.min(self.costs))


def generate_candidates(
    n: int = DEFAULT_N_CANDIDATES,
    geo: GeoConfig = DEFAULT_GEO,
    seed: int | None = None,
) -> np.ndarray:
    """Generate ``n`` starting points by Latin Hypercube Sampling within the box.

    Why LHS over uniform random
    ---------------------------
    LHS stratifies each axis into ``n`` equal-probability intervals and draws exactly
    one sample per interval, so the marginal coverage of both East and North is
    guaranteed uniform. Plain uniform sampling at the same ``n`` clumps and leaves
    voids purely by chance (a well-known consequence of Poisson-process spacing),
    and a void is exactly what makes a multistart method miss a basin. At the modest
    sample counts used here - 50 points over a 20 km box - that difference is
    material, and LHS costs nothing extra.

    Future work: adaptive sampling
    ------------------------------
    The MLSL literature goes further. Tu & Mayne's "repulsion algorithm" places each
    new sample based on where previous samples and completed local searches already
    landed, pushing new points away from explored basins and so cutting redundant
    local solves. That is a legitimate extension of this project, but plain LHS is
    sufficient and considerably simpler for the scope here, and adaptive resampling
    is deliberately **not** implemented.

    Parameters
    ----------
    n:
        Number of candidates. Must be positive.
    geo:
        Geographic configuration supplying the bounding box.
    seed:
        Seed for reproducibility.

    Returns
    -------
    Array of shape ``(n, 2)`` of ENU ``(E, N)`` coordinates in metres.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    sampler = qmc.LatinHypercube(d=2, seed=seed)
    unit = sampler.random(n)  # (n, 2) in [0, 1)^2
    return qmc.scale(unit, geo.lower_bounds, geo.upper_bounds)


def evaluate_costs(
    points: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
) -> np.ndarray:
    """Evaluate the active mode's raw objective at each candidate position.

    One objective call per point - no IPOPT solve. This is the cheap screening step,
    and it deliberately calls the very same :func:`src.solver.objective` that IPOPT
    minimizes, so a low screening cost really does mean "promising starting point"
    rather than "low score under some proxy metric".

    Nuisance parameters
    -------------------
    Candidates are 2D ``(x, y)`` only, while modes 2 and 4 carry nuisance parameters.
    With ``cfg.screening_nuisance='profiled'`` (the default), each candidate is scored
    using its conditionally optimal nuisance values: clipped mean bias for mode 4 and
    bounded two-variable linear least squares for mode 2. This is still far cheaper
    than an IPOPT solve and ranks positions by the objective they can actually attain.

    ``'nominal'`` preserves the historical ablation in which mode 2 uses configured
    nominal ``P0``/``beta`` and mode 4 uses ``b=0``. Comparing the two policies is a
    useful measurement of how much screening quality was previously lost to nuisance
    mismatch.

    Returns
    -------
    Array of shape ``(len(points),)`` of objective values, aligned with ``points``.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {points.shape}")

    sigma = meas_cfg.rssi.sigma_db if cfg.uses_rssi else meas_cfg.range_.sigma_d_m
    d0_m = meas_cfg.rssi.d0_m

    if cfg.estimates_nuisance and cfg.screening_nuisance == "profiled":
        return np.array(
            [
                profile_nuisance_at_position(p, z, anchors, cfg, meas_cfg).objective
                for p in points
            ],
            dtype=float,
        )

    # Historical nominal-screening ablation: full decision vector with nuisance
    # entries at their initial values; only the position entries vary.
    from .solver import default_x0

    theta = default_x0(cfg, anchors)
    costs = np.empty(len(points), dtype=float)
    for i, p in enumerate(points):
        theta[0:2] = p
        costs[i] = objective(theta, z, anchors, cfg, sigma, d0_m)
    return costs


def prescreen(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    n_candidates: int = DEFAULT_N_CANDIDATES,
    n_survivors: int = DEFAULT_N_SURVIVORS,
    geo: GeoConfig | None = None,
    seed: int | None = None,
    points: np.ndarray | None = None,
) -> CandidateSet:
    """Generate candidates, score them, and keep the best ``n_survivors``.

    Parameters
    ----------
    z, anchors, cfg, meas_cfg:
        Measurement vector, anchor layout, solver mode and noise configuration -
        everything needed to evaluate the active mode's objective.
    n_candidates, n_survivors:
        50 in, 30 out by default. ``n_survivors`` is clamped to ``n_candidates``.
    geo:
        Bounding box to sample within. Defaults to ``cfg.geo``, so the candidates and
        the constrained modes' position bounds always agree.
    seed:
        Seed for the LHS draw.
    points:
        Pre-generated candidates, bypassing LHS. Used by the app and by tests that
        need to score a fixed point set; also lets all four modes be compared on the
        *same* candidates rather than on four independent draws.

    Returns
    -------
    :class:`CandidateSet` with all candidates, all costs, and the survivor indices
    ordered best-first.
    """
    if n_survivors <= 0:
        raise ValueError(f"n_survivors must be positive, got {n_survivors}")

    if points is None:
        points = generate_candidates(n_candidates, geo or cfg.geo, seed=seed)
    else:
        points = np.atleast_2d(np.asarray(points, dtype=float))

    costs = evaluate_costs(points, z, anchors, cfg, meas_cfg)

    keep = min(n_survivors, len(points))
    # argsort is ascending; NaN costs (a target exactly on an anchor, say) sort last,
    # which is the behaviour we want - never let a NaN win the screen.
    survivor_idx = np.argsort(costs, kind="stable")[:keep]

    return CandidateSet(points=points, costs=costs, survivor_idx=survivor_idx)
