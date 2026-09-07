"""Minimal K-means grouping for candidate-start diversity."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    centroids: np.ndarray
    k: int
    silhouette: float | None

    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.k)


def _silhouette(points: np.ndarray, labels: np.ndarray, k: int) -> float:
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    scores = np.zeros(len(points), dtype=float)
    for i, label in enumerate(labels):
        own = labels == label
        if own.sum() <= 1:
            continue
        a = distances[i, own].sum() / (own.sum() - 1)
        b = min(distances[i, labels == c].mean() for c in range(k) if c != label)
        scores[i] = (b - a) / max(a, b) if max(a, b) else 0.0
    return float(scores.mean())


def _kmeans(points: np.ndarray, k: int, seed: int | None, n_init: int = 10) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for _ in range(n_init):
        centers = [points[rng.integers(len(points))]]
        while len(centers) < k:
            d2 = np.min(np.sum((points[:, None] - np.asarray(centers)[None, :]) ** 2, axis=2), axis=1)
            centers.append(points[rng.choice(len(points), p=d2 / d2.sum())] if d2.sum() else points[rng.integers(len(points))])
        centers = np.asarray(centers, dtype=float)

        labels = np.zeros(len(points), dtype=int)
        for _ in range(100):
            labels = np.argmin(np.sum((points[:, None] - centers[None, :]) ** 2, axis=2), axis=1)
            # Repair empty groups by moving a farthest point from a non-singleton
            # group. Never return an empty group to start selection.
            counts = np.bincount(labels, minlength=k)
            for cid in np.flatnonzero(counts == 0):
                eligible = np.flatnonzero(counts[labels] > 1)
                residual = np.sum((points[eligible] - centers[labels[eligible]]) ** 2, axis=1)
                index = eligible[np.argmax(residual)]
                counts[labels[index]] -= 1
                labels[index] = cid
                counts[cid] += 1
            new = centers.copy()
            for cid in range(k):
                members = points[labels == cid]
                if len(members):
                    new[cid] = members.mean(axis=0)
            if np.allclose(new, centers, atol=1e-9, rtol=0.0):
                centers = new
                break
            centers = new
        inertia = float(np.sum((points - centers[labels]) ** 2))
        if best is None or inertia < best[0]:
            best = inertia, labels.copy(), centers.copy()
    assert best is not None
    return best[1], best[2]


def cluster_candidates(points: np.ndarray, k: int = 3, seed: int | None = None) -> ClusterResult:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (n,2), got {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must be finite")
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= len(points):
        raise ValueError("k must satisfy 2 <= k <= number of points")
    if len(np.unique(points, axis=0)) < k:
        raise ValueError("at least k distinct points are required")
    labels, centroids = _kmeans(points, k, seed)
    return ClusterResult(labels, centroids, k, _silhouette(points, labels, k) if k < len(points) else None)


def select_best_cluster_members(points: np.ndarray, costs: np.ndarray, clusters: ClusterResult) -> np.ndarray:
    """Choose the lowest-cost sampled member from each spatial cluster."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    costs = np.asarray(costs, dtype=float).reshape(-1)
    if len(points) != len(costs) or len(points) != len(clusters.labels):
        raise ValueError("points, costs and labels must have equal length")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(costs)):
        raise ValueError("points and costs must be finite")
    chosen: list[int] = []
    for cid in range(clusters.k):
        members = np.flatnonzero(clusters.labels == cid)
        if not len(members):
            raise RuntimeError(f"empty K-means cluster {cid}")
        finite = members[np.isfinite(costs[members])]
        if len(finite):
            chosen.append(int(finite[np.argmin(costs[finite])]))
        else:
            d = np.linalg.norm(points[members] - clusters.centroids[cid], axis=1)
            chosen.append(int(members[np.argmin(d)]))
    return np.asarray(chosen, dtype=int)
