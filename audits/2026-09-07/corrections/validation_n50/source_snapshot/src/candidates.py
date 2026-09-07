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


def generate_candidates(
    n: int = 50,
    geo: GeoConfig = DEFAULT_GEO,
    seed: int | None = None,
    mode: str = "lhs",
) -> np.ndarray:
    """Generate 2-D candidate positions strictly inside ``geo``.

    Parameters
    ----------
    n:
        Number of candidate points to generate.
    geo:
        Bounding geometry configuration.
    seed:
        Optional RNG seed for reproducible generation.
    mode:
        ``"lhs"`` for Latin-hypercube sampling, or ``"uniform"`` for pure
        pseudo-random uniform sampling.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be positive")
    if mode not in ("lhs", "uniform"):
        raise ValueError(f"mode must be 'lhs' or 'uniform', got {mode!r}")
    lo = np.asarray(geo.lower_bounds, dtype=float)
    hi = np.asarray(geo.upper_bounds, dtype=float)
    if lo.shape != (2,) or hi.shape != (2,) or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("GeoConfig bounds must be finite 2-D vectors")
    if np.any(hi <= lo):
        raise ValueError(f"invalid GeoConfig bounds: lower={lo}, upper={hi}")

    if mode == "lhs":
        unit = qmc.LatinHypercube(d=2, seed=seed).random(n)
        points = qmc.scale(unit, lo, hi)
    else:
        rng = np.random.default_rng(seed)
        points = rng.uniform(lo, hi, size=(n, 2))

    points = np.clip(points, lo, hi)
    if not np.all(geo.contains(points)):
        raise RuntimeError(f"{mode} candidate generation produced a point outside the ROI")
    return points


def evaluate_rssi_costs(points: np.ndarray, z: np.ndarray, anchors: np.ndarray, rssi: RssiParams) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    z = np.asarray(z, dtype=float).reshape(-1)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    if points.ndim != 2 or points.shape[1] != 2 or anchors.ndim != 2 or anchors.shape[1] != 2 or len(z) != len(anchors):
        raise ValueError("invalid candidate or measurement shape")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(anchors)):
        raise ValueError("candidate positions, measurements and anchors must be finite")
    sigma = float(rssi.sigma_db)
    sigma_weight = sigma if sigma > 0.0 else 1.0
    out = np.empty(len(points), dtype=float)
    for i, p in enumerate(points):
        d = np.linalg.norm(anchors - p, axis=1)
        pred = rssi_mean(d, rssi.p0_dbm, rssi.beta, rssi.d0_m)
        r = (z - pred) / sigma_weight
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
    mode: str = "lhs",
) -> CandidateSet:
    if n_survivors <= 0:
        raise ValueError("n_survivors must be positive")
    if points is None:
        points = generate_candidates(n_candidates, geo, seed, mode=mode)
    else:
        points = np.atleast_2d(np.asarray(points, dtype=float))
    costs = evaluate_rssi_costs(points, z, anchors, rssi)
    keep = min(n_survivors, len(points))
    survivor_idx = np.argsort(costs, kind="stable")[:keep]
    return CandidateSet(points, costs, survivor_idx)
