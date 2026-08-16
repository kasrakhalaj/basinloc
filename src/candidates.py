"""Latin-hypercube candidates and RSS objective prescreening."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc

from .geometry import DEFAULT_GEO, GeoConfig
from .propagation import RssiParams, rssi_mean


@dataclass(frozen=True)
class CandidateSet:
    points: np.ndarray
    costs: np.ndarray
    survivor_idx: np.ndarray

    @property
    def survivors(self) -> np.ndarray:
        return self.points[self.survivor_idx]

    @property
    def survivor_costs(self) -> np.ndarray:
        return self.costs[self.survivor_idx]


def generate_candidates(n: int = 50, geo: GeoConfig = DEFAULT_GEO, seed: int | None = None) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive")
    unit = qmc.LatinHypercube(d=2, seed=seed).random(n)
    return qmc.scale(unit, geo.lower_bounds, geo.upper_bounds)


def evaluate_rssi_costs(points: np.ndarray, z: np.ndarray, anchors: np.ndarray, rssi: RssiParams) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if points.shape[1] != 2 or len(z) != len(anchors):
        raise ValueError("invalid candidate or measurement shape")
    out = np.empty(len(points), dtype=float)
    for i, p in enumerate(points):
        d = np.linalg.norm(anchors - p, axis=1)
        pred = rssi_mean(d, rssi.p0_dbm, rssi.beta, rssi.d0_m)
        r = (z - pred) / rssi.sigma_db
        out[i] = float(r @ r)
    return out


def prescreen_rssi(
    z: np.ndarray,
    anchors: np.ndarray,
    rssi: RssiParams,
    n_candidates: int = 50,
    n_survivors: int = 30,
    geo: GeoConfig = DEFAULT_GEO,
    seed: int | None = None,
    points: np.ndarray | None = None,
) -> CandidateSet:
    if n_survivors <= 0:
        raise ValueError("n_survivors must be positive")
    if points is None:
        points = generate_candidates(n_candidates, geo, seed)
    else:
        points = np.atleast_2d(np.asarray(points, dtype=float))
    costs = evaluate_rssi_costs(points, z, anchors, rssi)
    keep = min(n_survivors, len(points))
    survivor_idx = np.argsort(costs, kind="stable")[:keep]
    return CandidateSet(points, costs, survivor_idx)
