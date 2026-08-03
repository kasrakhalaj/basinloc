"""Clustering of surviving candidates into basins, plus centroid refinement.

The expensive half of the MLSL-style pipeline (Rinnooy Kan & Timmer 1987). Having
cheaply screened 50 candidates down to 30 (:mod:`src.candidates`), this module groups
the survivors into a handful of clusters and runs IPOPT **once per cluster** instead
of once per survivor - the entire point of the clustering step.

Where this is a deliberate simplification
-----------------------------------------
Formal MLSL decides whether a sample point needs its own local search using a
probabilistic *critical distance* rule (the "reduction rule"): a point is skipped if
another sample with a lower function value lies within a radius that shrinks as
sampling proceeds, derived from the measure of the domain and the number of samples
drawn so far. This project substitutes **K-means on raw Euclidean (x, y) distance**,
which is simpler, well understood, and adequate at this scale - but it is a *proxy*,
and the two are not the same thing.

The gap is real and worth naming: spatial proximity does not imply shared basin of
attraction. A ridge in the objective can separate two points that sit a few hundred
metres apart into different local minima, and Euclidean K-means cannot see that ridge.
:func:`check_basin_consistency` exists precisely to surface where the proxy breaks
down - it re-solves from non-centroid cluster members and checks whether they land
where the centroid landed. It is a *diagnostic*, never a gate: an inconsistent cluster
is reported, not suppressed, because it is exactly the kind of evidence the report
should discuss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# sklearn 1.9.0 removed the SKLEARN_ALLOW_MKL_VCOMP env var.  KMeans._check_mkl_vcomp
# probes threadpoolctl to detect an MKL+vcomp conflict, but in this conda env the probe
# itself crashes with 0xc06d007f (MKL DLL not fully resolvable after the numpy reinstall).
# The probe only guards against a minor memory leak — it is not correctness-relevant — so
# we neutralise it here once, centrally, for every entry point that imports this module.
KMeans._check_mkl_vcomp = lambda self, X, n_samples: None

from .propagation import MeasurementConfig
from .solver import SolveResult, SolverConfig, solve_localization

#: Default number of clusters (basins) to look for.
DEFAULT_K = 3

#: Candidate k values considered when ``k="auto"``.
AUTO_K_RANGE = (3, 4)

#: Two solved positions closer than this are treated as the same optimum, metres.
#: Chosen well below the ~20 m range-mode CRLB so genuinely distinct minima are never
#: merged, yet far above IPOPT's sub-micron convergence tolerance so numerically
#: identical solutions are never split.
DEFAULT_SAME_OPTIMUM_TOL_M = 1.0

#: Non-centroid members probed per cluster by the basin-consistency check.
DEFAULT_N_PROBES = 2

KSelection = int | Literal["auto"]


@dataclass(frozen=True)
class BasinCheck:
    """Per-cluster basin-of-attraction diagnostic.

    Attributes
    ----------
    cluster_id:
        Index of the cluster this describes.
    consistent:
        True when every probed member converged to the same optimum as the centroid,
        within :data:`DEFAULT_SAME_OPTIMUM_TOL_M`. False means the spatial K-means
        proxy broke down for this cluster - the members are neighbours in ``(x, y)``
        but do not share a basin.
    n_probes:
        How many non-centroid members were probed (0 for singleton clusters, where
        the check is vacuous).
    max_deviation_m:
        Largest distance between a probe's solution and the centroid's solution.
    probe_positions:
        The member positions used as probe starting points.
    skipped_reason:
        Non-empty when the check did not run at all (the caller disabled it). Keeps
        "verified vacuously" distinct from "never verified"; see :attr:`status`.
    """

    cluster_id: int
    consistent: bool
    n_probes: int
    max_deviation_m: float
    probe_positions: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    skipped_reason: str = ""

    @property
    def status(self) -> str:
        """Short human-readable label for the results table.

        Distinguishes "nothing to check" (a singleton cluster - the check is vacuous)
        from "not checked" (the caller disabled it). Both have ``n_probes == 0``, and
        conflating them in the results table would overstate what was verified.
        """
        if self.skipped_reason:
            return f"not checked ({self.skipped_reason})"
        if self.n_probes == 0:
            return "n/a (singleton)"
        return "consistent" if self.consistent else "INCONSISTENT"


@dataclass(frozen=True)
class ClusterResult:
    """Outcome of clustering the surviving candidates.

    Attributes
    ----------
    labels:
        Cluster assignment per survivor, shape ``(n_survivors,)``.
    centroids:
        Cluster centroids (mean of members), shape ``(k, 2)``, ENU metres.
    k:
        Number of clusters actually used.
    silhouette:
        Silhouette score of the chosen partition, or ``None`` when not computed
        (k selection was explicit, or too few points to score).
    silhouette_by_k:
        Scores considered during ``k="auto"`` selection, for reporting.
    """

    labels: np.ndarray
    centroids: np.ndarray
    k: int
    silhouette: float | None = None
    silhouette_by_k: dict[int, float] = field(default_factory=dict)

    def members(self, points: np.ndarray, cluster_id: int) -> np.ndarray:
        """Positions assigned to ``cluster_id``, in survivor order."""
        return np.asarray(points)[self.labels == cluster_id]

    def sizes(self) -> np.ndarray:
        """Member count per cluster, shape ``(k,)``."""
        return np.bincount(self.labels, minlength=self.k)


def cluster_candidates(
    points: np.ndarray,
    k: KSelection = DEFAULT_K,
    seed: int | None = None,
) -> ClusterResult:
    """K-means the surviving candidates and extract cluster centroids.

    Parameters
    ----------
    points:
        Surviving candidate positions, shape ``(n, 2)``.
    k:
        Number of clusters, or ``"auto"`` to choose between
        :data:`AUTO_K_RANGE` by silhouette score. Silhouette measures how much closer
        each point is to its own cluster than to the next-nearest one, so the higher
        score is the partition with better-separated groups - a reasonable stand-in
        for "how many distinct basins do the survivors actually suggest".
    seed:
        Seed for K-means initialization, for reproducibility.

    Returns
    -------
    :class:`ClusterResult` with labels, centroids and any silhouette scores.

    Notes
    -----
    ``k`` is clamped to the number of available points: asking for 4 clusters from 3
    survivors is not meaningful, and sklearn would raise.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {points.shape}")
    n = len(points)
    if n == 0:
        raise ValueError("cannot cluster an empty candidate set")

    def _fit(k_val: int) -> KMeans:
        return KMeans(n_clusters=k_val, n_init=10, random_state=seed).fit(points)

    silhouette_by_k: dict[int, float] = {}

    if k == "auto":
        # Silhouette needs at least k+1 points and at least 2 clusters to be defined.
        viable = [kv for kv in AUTO_K_RANGE if 2 <= kv < n]
        if not viable:
            k_final = max(1, min(min(AUTO_K_RANGE), n))
            model = _fit(k_final)
            score = None
        else:
            for kv in viable:
                model_kv = _fit(kv)
                silhouette_by_k[kv] = float(silhouette_score(points, model_kv.labels_))
            k_final = max(silhouette_by_k, key=silhouette_by_k.__getitem__)
            model = _fit(k_final)
            score = silhouette_by_k[k_final]
    else:
        k_final = max(1, min(int(k), n))
        model = _fit(k_final)
        score = (
            float(silhouette_score(points, model.labels_))
            if 2 <= k_final < n
            else None
        )

    # Recompute centroids as the plain mean of members. sklearn's cluster_centers_
    # are already the means for standard K-means, but computing them explicitly keeps
    # the "centroid = mean of cluster" definition visible and independent of sklearn.
    labels = model.labels_.astype(int)
    centroids = np.array(
        [
            points[labels == c].mean(axis=0) if np.any(labels == c) else model.cluster_centers_[c]
            for c in range(k_final)
        ]
    )

    return ClusterResult(
        labels=labels,
        centroids=centroids,
        k=k_final,
        silhouette=score,
        silhouette_by_k=silhouette_by_k,
    )


def check_basin_consistency(
    points: np.ndarray,
    clusters: ClusterResult,
    centroid_solutions: list[SolveResult],
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    n_probes: int = DEFAULT_N_PROBES,
    tol_m: float = DEFAULT_SAME_OPTIMUM_TOL_M,
) -> list[BasinCheck]:
    """Test whether each cluster really is one basin of attraction.

    For each cluster, pick up to ``n_probes`` non-centroid members, solve IPOPT from
    each, and compare the converged positions against the centroid's converged
    position. Agreement within ``tol_m`` is evidence the cluster is a single basin;
    disagreement means K-means grouped points that the *cost landscape* separates.

    This is the honest check on the Euclidean-clustering proxy described in the module
    docstring. It is a diagnostic only - callers must not gate on it. Inconsistent
    clusters are surfaced in the results table so the limitation is visible rather
    than hidden.

    Parameters
    ----------
    points:
        Survivor positions, aligned with ``clusters.labels``.
    clusters:
        The partition to check.
    centroid_solutions:
        Converged solve from each centroid, indexed by cluster id. Reused rather than
        recomputed, since the pipeline has already paid for these.
    n_probes:
        Non-centroid members to probe per cluster.
    tol_m:
        Distance below which two converged positions count as the same optimum.

    Returns
    -------
    One :class:`BasinCheck` per cluster, in cluster-id order.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    checks: list[BasinCheck] = []

    for cid in range(clusters.k):
        member_idx = np.flatnonzero(clusters.labels == cid)
        centroid_pos = clusters.centroids[cid]

        # Probe the members furthest from the centroid: if any member disagrees with
        # the centroid's basin, the far ones are the likeliest, so this is the
        # sharpest test of the proxy rather than a flattering one.
        if len(member_idx) > 1:
            dists = np.linalg.norm(points[member_idx] - centroid_pos, axis=1)
            order = member_idx[np.argsort(dists)[::-1]]
            chosen = order[: min(n_probes, len(order))]
        else:
            chosen = np.empty(0, dtype=int)

        if len(chosen) == 0:
            checks.append(
                BasinCheck(cluster_id=cid, consistent=True, n_probes=0, max_deviation_m=0.0)
            )
            continue

        reference = centroid_solutions[cid].position
        max_dev = 0.0
        for idx in chosen:
            probe = solve_localization(z, anchors, cfg, meas_cfg, x0=points[idx])
            # A probe that fails to converge is not evidence of a split basin, but it
            # is not evidence of agreement either - treat it as a deviation so the
            # cluster is flagged for inspection rather than silently passing.
            dev = (
                float(np.linalg.norm(probe.position - reference))
                if probe.converged
                else float("inf")
            )
            max_dev = max(max_dev, dev)

        checks.append(
            BasinCheck(
                cluster_id=cid,
                consistent=bool(max_dev <= tol_m),
                n_probes=len(chosen),
                max_deviation_m=max_dev,
                probe_positions=points[chosen].copy(),
            )
        )

    return checks


def polish(
    centroids: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
) -> list[SolveResult]:
    """Re-run IPOPT from each centroid, returning one converged solution per basin.

    Centroid refinement is the committed design. The clustering step's job is to
    cheaply *locate promising basins*; the precision still has to come from the local
    solver, so the pipeline's final outputs are real converged solutions rather than
    raw cluster means. A centroid is the average of screened sample points - there is
    no reason for it to sit at a stationary point of the objective.

    The pipeline exposes this as a toggle (``polish_centroids``) so the report can run
    the "clustering alone vs. clustering + refinement" ablation, but ``True`` is the
    default and the mode used for headline results.
    """
    centroids = np.atleast_2d(np.asarray(centroids, dtype=float))
    return [
        solve_localization(z, anchors, cfg, meas_cfg, x0=c) for c in centroids
    ]
