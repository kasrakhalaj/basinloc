"""Geographic frame: reference point, bounding box, and ENU <-> lat/lon conversion.

The whole project works in a *local East-North-Up (ENU) tangent plane* measured in
metres, with the origin at a configurable city reference point. Latitude/longitude
only ever appear at the edges of the system (map visualization), never in the solver
or the CRLB math.

The reference city is a configuration value, not a hardcoded constant. Tehran is the
default because it is what the current report uses, but swapping to any other city is
a one-line change::

    lisbon = GeoConfig(name="Lisbon", ref_lat=38.7223, ref_lon=-9.1393)

Nothing downstream of this module knows or cares which city was chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Mean Earth radius (WGS-84 mean radius), metres.
EARTH_RADIUS_M = 6_371_008.8

# Default reference point: Tehran city centre.
TEHRAN_LAT = 35.6892
TEHRAN_LON = 51.3890

# Default bounding-box extent in metres. 20 km x 20 km is city-scale, which is the
# scale that matches macro-cell base-station spacing (1-3 km in dense urban areas).
DEFAULT_EXTENT_M = 20_000.0


@dataclass(frozen=True)
class GeoConfig:
    """Reference point and bounding box for the local ENU working frame.

    Attributes
    ----------
    name:
        Human-readable label for the reference city (used in plots/reports only).
    ref_lat, ref_lon:
        Geodetic coordinates of the ENU origin, in degrees.
    extent_e_m, extent_n_m:
        Full width (East) and height (North) of the bounding box, in metres. The box
        is centred on the origin, so East spans ``[-extent_e_m/2, +extent_e_m/2]``.

    Notes
    -----
    The box is *centred* on the reference point rather than anchored at a corner, so
    the origin (0, 0) is the middle of the map. This keeps the ENU coordinates small
    and symmetric, which in turn keeps the equirectangular approximation (see
    :func:`enu_to_geodetic`) at its most accurate.
    """

    name: str = "Tehran"
    ref_lat: float = TEHRAN_LAT
    ref_lon: float = TEHRAN_LON
    extent_e_m: float = DEFAULT_EXTENT_M
    extent_n_m: float = DEFAULT_EXTENT_M

    def __post_init__(self) -> None:
        if not np.all(np.isfinite([self.ref_lat, self.ref_lon, self.extent_e_m, self.extent_n_m])):
            raise ValueError("geometry values must be finite")
        if not -90.0 <= self.ref_lat <= 90.0:
            raise ValueError(f"ref_lat out of range: {self.ref_lat}")
        if not -180.0 <= self.ref_lon <= 180.0:
            raise ValueError(f"ref_lon out of range: {self.ref_lon}")
        if self.extent_e_m <= 0.0 or self.extent_n_m <= 0.0:
            raise ValueError("bounding-box extents must be positive")

    # -- Bounding box -----------------------------------------------------------

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Bounding box as ``(e_min, e_max, n_min, n_max)`` in ENU metres."""
        half_e = self.extent_e_m / 2.0
        half_n = self.extent_n_m / 2.0
        return (-half_e, half_e, -half_n, half_n)

    @property
    def lower_bounds(self) -> np.ndarray:
        """Lower ``(E, N)`` corner of the box, as a length-2 array."""
        e_min, _, n_min, _ = self.bounds
        return np.array([e_min, n_min], dtype=float)

    @property
    def upper_bounds(self) -> np.ndarray:
        """Upper ``(E, N)`` corner of the box, as a length-2 array."""
        _, e_max, _, n_max = self.bounds
        return np.array([e_max, n_max], dtype=float)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Elementwise test of whether ENU points lie inside the bounding box.

        Parameters
        ----------
        points:
            Array of shape ``(2,)`` or ``(M, 2)`` of ENU ``(E, N)`` coordinates.

        Returns
        -------
        Boolean scalar (for a single point) or boolean array of shape ``(M,)``.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        lo, hi = self.lower_bounds, self.upper_bounds
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        return inside[0] if np.ndim(points) == 1 else inside

    def clip(self, points: np.ndarray) -> np.ndarray:
        """Clamp ENU points into the bounding box (shape-preserving)."""
        pts = np.asarray(points, dtype=float)
        return np.clip(pts, self.lower_bounds, self.upper_bounds)

    # -- Sampling ---------------------------------------------------------------

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` points uniformly at random from the box.

        Returns an array of shape ``(n, 2)`` of ENU ``(E, N)`` coordinates.
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        lo, hi = self.lower_bounds, self.upper_bounds
        return rng.uniform(lo, hi, size=(n, 2))

    # -- Coordinate conversion --------------------------------------------------

    def enu_to_geodetic(self, points: np.ndarray) -> np.ndarray:
        """Convert local ENU metres to ``(lat, lon)`` degrees.

        Uses the **equirectangular** (equidistant-cylindrical) approximation about
        the reference point::

            lat = ref_lat + (N / R) * (180/pi)
            lon = ref_lon + (E / (R * cos(ref_lat))) * (180/pi)

        where ``R`` is the mean Earth radius and ``N``/``E`` are the North/East
        offsets in metres.

        Validity
        --------
        This treats the tangent plane as flat and the East scale factor
        ``cos(ref_lat)`` as constant across the map. Both assumptions are excellent
        at small extents: over the default 20 km x 20 km box the induced error is on
        the order of a metre, far below the ~30 m ranging noise this project
        simulates, so it is not a meaningful error source here. The approximation
        degrades with extent (the ``cos(lat)`` term stops being constant as you move
        North/South), and beyond roughly 30-40 km a proper projection such as UTM
        should be used instead. It is also unsuitable near the poles, where
        ``cos(ref_lat) -> 0``.

        Parameters
        ----------
        points:
            Array of shape ``(2,)`` or ``(M, 2)`` of ENU ``(E, N)`` coordinates.

        Returns
        -------
        Array of the same leading shape holding ``(lat, lon)`` in degrees.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        east, north = pts[:, 0], pts[:, 1]

        cos_lat = np.cos(np.deg2rad(self.ref_lat))
        lat = self.ref_lat + np.rad2deg(north / EARTH_RADIUS_M)
        lon = self.ref_lon + np.rad2deg(east / (EARTH_RADIUS_M * cos_lat))

        out = np.column_stack([lat, lon])
        return out[0] if np.ndim(points) == 1 else out

    def geodetic_to_enu(self, coords: np.ndarray) -> np.ndarray:
        """Convert ``(lat, lon)`` degrees to local ENU metres.

        Exact inverse of :func:`enu_to_geodetic`; see that docstring for the formula
        and its validity assumptions.

        Parameters
        ----------
        coords:
            Array of shape ``(2,)`` or ``(M, 2)`` of ``(lat, lon)`` in degrees.

        Returns
        -------
        Array of the same leading shape holding ENU ``(E, N)`` in metres.
        """
        arr = np.atleast_2d(np.asarray(coords, dtype=float))
        lat, lon = arr[:, 0], arr[:, 1]

        cos_lat = np.cos(np.deg2rad(self.ref_lat))
        north = np.deg2rad(lat - self.ref_lat) * EARTH_RADIUS_M
        east = np.deg2rad(lon - self.ref_lon) * EARTH_RADIUS_M * cos_lat

        out = np.column_stack([east, north])
        return out[0] if np.ndim(coords) == 1 else out

    def bounds_geodetic(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Bounding box corners in geodetic form.

        Returns ``((south_lat, west_lon), (north_lat, east_lon))``, the ordering
        Folium expects for ``fit_bounds``.
        """
        e_min, e_max, n_min, n_max = self.bounds
        sw = self.enu_to_geodetic(np.array([e_min, n_min]))
        ne = self.enu_to_geodetic(np.array([e_max, n_max]))
        return ((float(sw[0]), float(sw[1])), (float(ne[0]), float(ne[1])))


#: Module-level default used when no explicit configuration is supplied.
DEFAULT_GEO = GeoConfig()
