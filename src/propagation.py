"""Measurement models: RSSI log-distance path loss and biased range, plus simulation.

Two observation models, both additive-Gaussian:

**RSSI (log-distance path loss).** The received power at anchor ``i`` from a target
transmitting at power ``P0`` (measured at reference distance ``d0``) is::

    RSSI_i = P0 - 10 * beta * log10(d_i(p) / d0) + n_i,   n_i ~ N(0, sigma^2)   [dB]

where ``P0`` is the reference power in dBm at ``d0 = 1`` m and ``beta`` is the
path-loss exponent. ``sigma`` is the log-normal shadowing, i.e. the standard
deviation of the dB fluctuation. Typical urban macro-cell values are ``sigma ~ 6 dB``
and ``beta ~ 3`` (closer to 4 in dense-urban/NLOS conditions).

**Range (biased).** The measured range to anchor ``i`` is::

    z_i = d_i(p) + b + n_i,   n_i ~ N(0, sigma_d^2)                             [m]

where ``b >= 0`` is a *common systematic bias* modelling NLOS excess path length
(ranging techniques that suffer NLOS always see an *added* delay, never a shorter
one, hence ``b`` is non-negative by physics). ``b = 0`` recovers the plain unbiased
model. ``sigma_d ~ 30 m`` is typical for cellular ranging techniques, far looser
than GPS-grade error.

Every parameter is configurable and none is load-bearing: the defaults are simply
reasonable macro-cell-scale picks, and the same simulator serves the solver, the
CRLB, the tests and the Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# -- Defaults (macro-cell scale) ----------------------------------------------

#: Reference distance of the RSSI model, metres.
D0_M = 1.0

#: Default RSSI shadowing std, dB (typical urban macro shadow fading).
DEFAULT_SIGMA_DB = 6.0

#: Default range-measurement std, metres (typical for cellular ranging).
DEFAULT_SIGMA_D_M = 30.0

#: Default reference power at d0, dBm (nominal macro-cell transmit power at 1 m).
DEFAULT_P0_DBM = -30.0

#: Default path-loss exponent (urban macro-cell; dense urban is higher).
DEFAULT_BETA = 3.0

#: Default true NLOS range bias, metres (0 = LOS).
DEFAULT_B_TRUE_M = 0.0


@dataclass(frozen=True)
class RssiParams:
    """RSSI model parameters (see module docstring for the formula)."""

    p0_dbm: float = DEFAULT_P0_DBM
    beta: float = DEFAULT_BETA
    sigma_db: float = DEFAULT_SIGMA_DB
    d0_m: float = D0_M


@dataclass(frozen=True)
class RangeParams:
    """Range model parameters (see module docstring for the formula)."""

    sigma_d_m: float = DEFAULT_SIGMA_D_M
    b_true_m: float = DEFAULT_B_TRUE_M


@dataclass(frozen=True)
class MeasurementConfig:
    """Both measurement models together; the single knob block passed around.

    ``b_true_m`` is the true NLOS excess-path bias applied to **every** anchor's
    range measurement (see the module docstring). It is the mechanism that lets mode
    3 (``b`` fixed at 0) be compared against mode 4 (``b`` jointly estimated) under
    simulated NLOS conditions: with ``b_true_m > 0``, mode 3 is systematically wrong
    while mode 4 estimates and removes the bias.
    """

    rssi: RssiParams = field(default_factory=RssiParams)
    range_: RangeParams = field(default_factory=RangeParams)


# -- Deterministic mean functions (shared by simulator, solver and CRLB) --------

def rssi_mean(d: np.ndarray, p0: float, beta: float, d0: float = D0_M) -> np.ndarray:
    """Deterministic RSSI at range ``d``: ``P0 - 10*beta*log10(d/d0)``.

    ``d`` may be a scalar or array; ``d0`` is the reference distance in metres.
    """
    d = np.asarray(d, dtype=float)
    # Guard d == 0 (target exactly on top of an anchor): log10(0) = -inf is the
    # correct limiting path loss, but the +eps keeps the arithmetic finite.
    return p0 - 10.0 * beta * np.log10(np.maximum(d, np.finfo(float).eps) / d0)


def rssi_grad_enu(p: np.ndarray, anchors: np.ndarray, p0: float, beta: float,
                  d0: float = D0_M) -> tuple[np.ndarray, np.ndarray]:
    """Partial derivatives of the RSSI mean wrt East and North at ``p``.

    ``p`` is a length-2 ENU point, ``anchors`` is ``(N, 2)``. Returns
    ``(dh_dx, dh_dy)``, each of shape ``(N,)``, matching the CRLB derivation.
    """
    p = np.asarray(p, dtype=float)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    d = np.linalg.norm(anchors - p, axis=1)
    d_safe = np.where(d > 0.0, d, 1.0)  # keep finite on exact-coincident anchors
    c = -10.0 * beta / np.log(10.0)
    dh_dx = c * (p[0] - anchors[:, 0]) / d_safe**2
    dh_dy = c * (p[1] - anchors[:, 1]) / d_safe**2
    return dh_dx, dh_dy


# -- Measurement simulation ----------------------------------------------------

def simulate_rssi_measurements(
    p: np.ndarray,
    anchors: np.ndarray,
    params: RssiParams,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate noisy RSSI observations at each anchor.

    ``z_i = P0 - 10*beta*log10(d_i/d0) + n_i`` with ``n_i ~ N(0, sigma_db**2)``.
    Returns an array of shape ``(N,)`` in dBm. Pass an explicit ``rng`` for
    reproducibility; ``None`` draws from fresh OS entropy.
    """
    p = np.asarray(p, dtype=float)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    rng = np.random.default_rng() if rng is None else rng

    d = np.linalg.norm(anchors - p, axis=1)
    mean = rssi_mean(d, params.p0_dbm, params.beta, params.d0_m)
    return mean + rng.normal(0.0, params.sigma_db, size=len(anchors))


def simulate_range_measurements(
    p: np.ndarray,
    anchors: np.ndarray,
    params: RangeParams,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate noisy, possibly NLOS-biased range observations at each anchor.

    ``z_i = d_i(p) + b_true + n_i`` with ``n_i ~ N(0, sigma_d_m**2)``. The true bias
    is a *common* additive term on every anchor (see the module docstring for the
    NLOS rationale). Returns an array of shape ``(N,)`` in metres.
    """
    p = np.asarray(p, dtype=float)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    rng = np.random.default_rng() if rng is None else rng

    d = np.linalg.norm(anchors - p, axis=1)
    return d + params.b_true_m + rng.normal(0.0, params.sigma_d_m, size=len(anchors))


def simulate_measurements(
    p: np.ndarray,
    anchors: np.ndarray,
    meas_cfg: MeasurementConfig,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Simulate both measurement types for one target, in one call.

    Convenience wrapper returning ``{"rssi": ..., "range": ...}`` with a single RNG
    so the two noise draws stay reproducible as a pair.
    """
    rng = np.random.default_rng() if rng is None else rng
    return {
        "rssi": simulate_rssi_measurements(p, anchors, meas_cfg.rssi, rng),
        "range": simulate_range_measurements(p, anchors, meas_cfg.range_, rng),
    }
