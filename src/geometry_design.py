"""Fisher-information and convex-hull geometry diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometryMetrics:
    fim_min_eigenvalue: float
    fim_condition: float
    crlb_rmse_m: float
    target_inside_hull: bool
    hull_area_m2: float
    max_angular_gap_deg: float


def rssi_geometry_metrics(
    target: np.ndarray, anchors: np.ndarray, beta: float, sigma_db: float
) -> GeometryMetrics:
    target, anchors = np.asarray(target, float), np.asarray(anchors, float)
    if len(anchors) < 3 or beta <= 0 or sigma_db <= 0:
        raise ValueError("at least three anchors and positive beta/sigma are required")
    delta = target - anchors
    d2 = np.maximum(np.sum(delta*delta, axis=1), 1e-12)
    jac = -(10*beta/np.log(10.0)) * delta / d2[:, None]
    fim = jac.T @ jac / sigma_db**2
    eig = np.linalg.eigvalsh(fim)
    condition = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    crlb = float(np.sqrt(np.trace(np.linalg.pinv(fim))))
    angles = np.sort(np.mod(np.arctan2(anchors[:, 1]-target[1], anchors[:, 0]-target[0]), 2*np.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2*np.pi])
    points = sorted(map(tuple, np.unique(anchors, axis=0)))
    def cross(o, x, y):
        return (x[0]-o[0])*(y[1]-o[1])-(x[1]-o[1])*(y[0]-o[0])
    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    polygon = np.asarray(lower[:-1] + upper[:-1], float)
    if len(polygon) >= 3:
        nxt = np.roll(polygon, -1, axis=0)
        area = float(abs(np.sum(polygon[:, 0]*nxt[:, 1]-polygon[:, 1]*nxt[:, 0]))/2)
        edge, rel = nxt-polygon, target-polygon
        signs = edge[:, 0]*rel[:, 1] - edge[:, 1]*rel[:, 0]
        inside = bool(np.all(signs >= -1e-10) or np.all(signs <= 1e-10))
    else:
        inside, area = False, 0.0
    return GeometryMetrics(float(eig[0]), condition, crlb, inside, area,
                           float(np.degrees(np.max(gaps))))


def geometry_strata(metrics: list[GeometryMetrics]) -> list[str]:
    """Assign equal-count easy/medium/hard labels by CRLB, hull then conditioning."""
    if len(metrics) < 3:
        raise ValueError("at least three geometries are required for strata")
    score = np.asarray([np.log1p(m.crlb_rmse_m) + np.log1p(m.fim_condition)
                        + (0.0 if m.target_inside_hull else 2.0) for m in metrics])
    order = np.argsort(score, kind="stable")
    labels = np.empty(len(metrics), dtype=object)
    for rank, index in enumerate(order):
        labels[index] = ("easy", "medium", "hard")[min(2, 3*rank // len(metrics))]
    return labels.tolist()


def generate_geometry_strata(
    target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_anchors: int = 6,
    n_per_stratum: int = 10,
    pool_size: int = 300,
    beta: float = 2.5,
    sigma_db: float = 6.0,
    seed: int = 0,
) -> dict[str, list[np.ndarray]]:
    """Generate and select equal-count easy/medium/hard anchor geometries."""
    if n_anchors < 3 or n_per_stratum < 1 or pool_size < 3*n_per_stratum:
        raise ValueError("need >=3 anchors and a pool of at least 3*n_per_stratum")
    rng = np.random.default_rng(seed)
    geometries = [rng.uniform(lower, upper, size=(n_anchors, 2)) for _ in range(pool_size)]
    metrics = [rssi_geometry_metrics(target, anchors, beta, sigma_db) for anchors in geometries]
    labels = geometry_strata(metrics)
    selected = {name: [] for name in ("easy", "medium", "hard")}
    for anchors, label in zip(geometries, labels):
        if len(selected[label]) < n_per_stratum:
            selected[label].append(anchors)
    if any(len(group) != n_per_stratum for group in selected.values()):
        raise RuntimeError("geometry pool did not populate every requested stratum")
    return selected
