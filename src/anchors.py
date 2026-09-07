"""Random anchor (base-station) generation inside the configured bounding box.

Anchors model **cellular macro-cell base stations**, not indoor WiFi/BLE beacons.
That choice drives the scale of everything else: a 20 km x 20 km map only makes
sense if the anchors are genuinely spread at city scale.

All anchor layouts here are randomly simulated - there is no real deployment data in
this project. The reference city supplies the geographic frame for visualization and
a realistic box extent, nothing more.
"""

from __future__ import annotations

import numpy as np

from .geometry import DEFAULT_GEO, GeoConfig

# At least 3 anchors are required for 2D identifiability: two range/RSSI circles
# generally intersect in two points, so a third independent measurement is needed to
# disambiguate globally. Two nonparallel bearings can still give a full-rank local FIM.
MIN_ANCHORS_2D = 3

# 8-12 anchors is the recommended range for a macro-cell-scale robustness study.
# Across a 20 km box that puts sites roughly 2-3 km apart, consistent with real
# dense-urban macro-cell spacing.
DEFAULT_N_ANCHORS = 10


def generate_anchors(
    n: int = DEFAULT_N_ANCHORS,
    geo: GeoConfig = DEFAULT_GEO,
    seed: int | None = None,
    min_separation_m: float = 0.0,
) -> np.ndarray:
    """Generate ``n`` anchor positions uniformly at random within the bounding box.

    Parameters
    ----------
    n:
        Number of anchors. Must be at least :data:`MIN_ANCHORS_2D`.
    geo:
        Geographic configuration supplying the bounding box.
    seed:
        Seed for reproducibility. ``None`` draws from fresh OS entropy.
    min_separation_m:
        Optional minimum pairwise spacing, in metres. ``0`` (default) means plain
        uniform sampling. When positive, anchors are drawn by rejection so that no
        two sites are closer than this - useful for avoiding degenerate near-coincident
        geometry, since two anchors at nearly the same place contribute nearly the
        same measurement and buy almost no new Fisher information.

    Returns
    -------
    Array of shape ``(n, 2)`` of ENU ``(E, N)`` coordinates in metres.

    Raises
    ------
    ValueError
        If ``n`` is below the 2D identifiability floor.
    RuntimeError
        If ``min_separation_m`` is too large to satisfy by rejection sampling.
    """
    if n < MIN_ANCHORS_2D:
        raise ValueError(
            f"need at least {MIN_ANCHORS_2D} anchors for 2D identifiability, got {n}"
        )
    if min_separation_m < 0.0 or not np.isfinite(min_separation_m):
        raise ValueError("min_separation_m must be non-negative")

    rng = np.random.default_rng(seed)

    if min_separation_m == 0.0:
        return geo.sample_uniform(n, rng)

    # Rejection sampling with a bounded attempt budget.
    accepted: list[np.ndarray] = []
    max_attempts = 200 * n
    for _ in range(max_attempts):
        if len(accepted) == n:
            break
        cand = geo.sample_uniform(1, rng)[0]
        if all(
            np.linalg.norm(cand - existing) >= min_separation_m
            for existing in accepted
        ):
            accepted.append(cand)

    if len(accepted) < n:
        raise RuntimeError(
            f"could not place {n} anchors with min_separation_m="
            f"{min_separation_m} in a {geo.extent_e_m:.0f}x{geo.extent_n_m:.0f} m "
            f"box after {max_attempts} attempts; reduce n or the separation"
        )
    return np.array(accepted, dtype=float)


def generate_target(
    geo: GeoConfig = DEFAULT_GEO,
    seed: int | None = None,
    margin_frac: float = 0.1,
) -> np.ndarray:
    """Generate a random true target position inside the bounding box.

    Parameters
    ----------
    geo:
        Geographic configuration supplying the bounding box.
    seed:
        Seed for reproducibility.
    margin_frac:
        Fraction of each extent to keep clear of the box edge, in ``[0, 0.5)``. The
        default 10 % inset keeps the true target off the boundary, which matters for
        the constrained modes: a ground truth sitting exactly on a bound makes the
        solver's active-set behaviour, and the interpretation of its error, murky.

    Returns
    -------
    Array of shape ``(2,)`` of ENU ``(E, N)`` coordinates in metres.
    """
    if not 0.0 <= margin_frac < 0.5:
        raise ValueError(f"margin_frac must be in [0, 0.5), got {margin_frac}")

    rng = np.random.default_rng(seed)
    e_min, e_max, n_min, n_max = geo.bounds
    e_margin = geo.extent_e_m * margin_frac
    n_margin = geo.extent_n_m * margin_frac
    return np.array(
        [
            rng.uniform(e_min + e_margin, e_max - e_margin),
            rng.uniform(n_min + n_margin, n_max - n_margin),
        ],
        dtype=float,
    )


def anchor_geometry_summary(anchors: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Summary statistics describing anchor geometry relative to a target.

    Useful for diagnosing why a particular random layout localizes badly: poor
    geometry (all anchors on one side, or nearly collinear) inflates the CRLB no
    matter how good the solver is.

    Returns a dict with the min/max/mean anchor-target distance, the mean pairwise
    anchor separation, and ``gdop_proxy`` - the condition number of the matrix of
    unit bearing vectors from the target to each anchor. Large values flag
    near-collinear geometry, where position error along one direction is poorly
    constrained.
    """
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    p = np.asarray(p, dtype=float)

    deltas = p[None, :] - anchors
    dists = np.linalg.norm(deltas, axis=1)

    pairwise = [
        float(np.linalg.norm(anchors[i] - anchors[j]))
        for i in range(len(anchors))
        for j in range(i + 1, len(anchors))
    ]

    # Unit bearings; guard against a target sitting exactly on an anchor.
    safe = np.where(dists > 0.0, dists, 1.0)
    bearings = deltas / safe[:, None]
    cond = float(np.linalg.cond(bearings)) if len(anchors) >= 2 else float("inf")

    return {
        "n_anchors": float(len(anchors)),
        "min_dist_m": float(np.min(dists)),
        "max_dist_m": float(np.max(dists)),
        "mean_dist_m": float(np.mean(dists)),
        "mean_pairwise_sep_m": float(np.mean(pairwise)) if pairwise else 0.0,
        "gdop_proxy": cond,
    }
