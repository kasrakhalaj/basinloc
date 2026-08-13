"""Legacy K-means start grouping and basin-consistency diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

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


def _silhouette(points: np.ndarray, labels: np.ndarray, k: int) -> float:
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    scores = np.zeros(len(points))
    for i, label in enumerate(labels):
        own = labels == label
        if own.sum() == 1:
            continue
        a = distances[i, own].sum() / (own.sum() - 1)
        b = min(distances[i, labels == c].mean() for c in range(k) if c != label)
        scores[i] = (b - a) / max(a, b) if max(a, b) else 0.0
    return float(scores.mean())


def _kmeans(
    points: np.ndarray, k: int, seed: int | None, n_init: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy K-means with k-means++ initialization."""
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for _ in range(n_init):
        centers = [points[rng.integers(len(points))]]
        while len(centers) < k:
            d2 = np.min(
                np.sum((points[:, None] - np.asarray(centers)[None, :]) ** 2, axis=2),
                axis=1,
            )
            total = d2.sum()
            index = rng.choice(len(points), p=d2 / total) if total else rng.integers(len(points))
            centers.append(points[index])
        centers = np.asarray(centers, dtype=float)
        for _ in range(100):
            labels = np.argmin(
                np.sum((points[:, None] - centers[None, :]) ** 2, axis=2), axis=1
            )
            updated = np.array([
                points[labels == c].mean(axis=0) if np.any(labels == c) else centers[c]
                for c in range(k)
            ])
            if np.allclose(updated, centers, rtol=0.0, atol=1e-9):
                break
            centers = updated
        inertia = float(np.sum((points - centers[labels]) ** 2))
        if best is None or inertia < best[0]:
            best = inertia, labels.copy(), centers.copy()
    assert best is not None
    return best[1], best[2]


@dataclass(frozen=True)
class BasinCheck:
    """Agreement between a centroid solve and member-start probe solves."""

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
    """Labels, centroids, and silhouette diagnostics for one partition."""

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
    """K-means candidates; ``k='auto'`` selects 3 or 4 by silhouette."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {points.shape}")
    n = len(points)
    if n == 0:
        raise ValueError("cannot cluster an empty candidate set")

    def _fit(k_val: int) -> tuple[np.ndarray, np.ndarray]:
        return _kmeans(points, k_val, seed)

    silhouette_by_k: dict[int, float] = {}

    if k == "auto":
        # Silhouette needs at least k+1 points and at least 2 clusters to be defined.
        viable = [kv for kv in AUTO_K_RANGE if 2 <= kv < n]
        if not viable:
            k_final = max(1, min(min(AUTO_K_RANGE), n))
            labels, centroids = _fit(k_final)
            score = None
        else:
            for kv in viable:
                labels_kv, _ = _fit(kv)
                silhouette_by_k[kv] = _silhouette(points, labels_kv, kv)
            k_final = max(silhouette_by_k, key=silhouette_by_k.__getitem__)
            labels, centroids = _fit(k_final)
            score = silhouette_by_k[k_final]
    else:
        k_final = max(1, min(int(k), n))
        labels, centroids = _fit(k_final)
        score = (
            _silhouette(points, labels, k_final)
            if 2 <= k_final < n
            else None
        )

    return ClusterResult(
        labels=labels.astype(int),
        centroids=centroids,
        k=k_final,
        silhouette=score,
        silhouette_by_k=silhouette_by_k,
    )



def select_best_cluster_members(
    points: np.ndarray,
    costs: np.ndarray,
    clusters: ClusterResult,
) -> np.ndarray:
    """Return one objective-aware representative index per spatial cluster.

    K-means centroids optimize squared *spatial* distance, not the localization
    objective.  A centroid can therefore sit in a relatively poor part of the
    objective landscape even when its cluster contains an excellent sampled start.
    This selector keeps K-means' diversity benefit (one representative per cluster)
    while choosing, inside each cluster, the member with the lowest screening cost.

    The returned indices are local to ``points`` / ``costs``.  In the usual pipeline
    those arrays are ``cand.survivors`` and ``cand.survivor_costs``.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    vals = np.asarray(costs, dtype=float).reshape(-1)
    if pts.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {pts.shape}")
    if len(pts) != len(vals) or len(pts) != len(clusters.labels):
        raise ValueError(
            "points, costs, and cluster labels must have the same length"
        )

    chosen: list[int] = []
    for cid in range(clusters.k):
        members = np.flatnonzero(clusters.labels == cid)
        if len(members) == 0:
            raise ValueError(f"cluster {cid} has no members")
        finite = members[np.isfinite(vals[members])]
        if len(finite):
            best = int(finite[np.argmin(vals[finite])])
        else:
            # Defensive fallback: screening normally makes survivor costs finite.
            # If every member is non-finite, use the actual sampled member nearest
            # the centroid rather than inventing a new point.
            d = np.linalg.norm(pts[members] - clusters.centroids[cid], axis=1)
            best = int(members[np.argmin(d)])
        chosen.append(best)
    return np.asarray(chosen, dtype=int)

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
    """Probe farthest cluster members and compare their optima with the centroid's."""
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
    """Run IPOPT once from each centroid."""
    centroids = np.atleast_2d(np.asarray(centroids, dtype=float))
    return [
        solve_localization(z, anchors, cfg, meas_cfg, x0=c) for c in centroids
    ]
