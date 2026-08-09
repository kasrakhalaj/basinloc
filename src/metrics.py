"""Position error, Monte Carlo, CRLB, and distinct-solution summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .propagation import (
    simulate_range_measurements,
    simulate_rssi_measurements,
)
from .solver import SolveResult, solve_localization

#: Converged positions closer than this collapse to one distinct solution, metres.
#: Matches :data:`src.clustering.DEFAULT_SAME_OPTIMUM_TOL_M` deliberately: both answer
#: "are these the same optimum?" and they should not disagree.
DEFAULT_DISTINCT_TOL_M = 1.0

#: Default Monte Carlo trial count for the ensemble-efficiency benchmark.
DEFAULT_MC_TRIALS = 100

#: Default starting-point jitter for the ensemble benchmark, metres. Matches the
#: paired estimator studies' local-start convention:
#: the CRLB is a *local* bound, so starts are perturbed around the truth to isolate
#: estimator efficiency from global-convergence failures.
DEFAULT_MC_JITTER_M = 300.0

#: Bootstrap resamples for the RMSE confidence interval.
DEFAULT_MC_N_BOOT = 2000


@dataclass(frozen=True)
class ErrorMetrics:
    """RMSE, absolute errors, and signed bias against known truth."""

    n: int
    rmse_m: float
    mean_error_m: float
    max_error_m: float
    bias_vector_m: np.ndarray
    bias_magnitude_m: float


def error_metrics(positions: np.ndarray, p_true: np.ndarray) -> ErrorMetrics:
    """Summarize position errors against a 2D truth."""
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    if positions.shape[1] != 2:
        raise ValueError(f"positions must have shape (n, 2), got {positions.shape}")
    p_true = np.asarray(p_true, dtype=float).reshape(-1)
    if p_true.size != 2:
        raise ValueError(f"p_true must be a 2D position, got shape {p_true.shape}")
    if len(positions) == 0:
        raise ValueError("cannot compute metrics over an empty position set")

    deltas = positions - p_true[None, :]
    errs = np.linalg.norm(deltas, axis=1)
    bias = deltas.mean(axis=0)

    return ErrorMetrics(
        n=len(positions),
        rmse_m=float(np.sqrt(np.mean(errs**2))),
        mean_error_m=float(np.mean(errs)),
        max_error_m=float(np.max(errs)),
        bias_vector_m=bias,
        bias_magnitude_m=float(np.linalg.norm(bias)),
    )


def crlb_efficiency(achieved_rmse_m: float, crlb_rmse_bound_m: float) -> float:
    """Ratio ``achieved / bound``. 1.0 is exactly efficient; lower is suspicious.

    The numerator must be an **ensemble** RMSE over repeated noise draws
    (:func:`monte_carlo_efficiency`) for the ratio to mean "efficiency". Feeding it a
    single trial's error yields a ratio that is below 1 about half the time even for a
    correct, efficient estimator, because one draw of a random variable is routinely
    smaller than its own RMS. ``ModeComparisonRow.crlb_ratio`` does exactly that and is
    labelled a single-draw diagnostic for the reader, not an efficiency.

    Returns ``inf`` when the bound is zero or non-positive, which only happens for a
    degenerate FIM that :mod:`src.crlb` would normally have rejected outright.
    """
    if not np.isfinite(crlb_rmse_bound_m) or crlb_rmse_bound_m <= 0.0:
        return float("inf")
    return float(achieved_rmse_m / crlb_rmse_bound_m)


@dataclass(frozen=True)
class MonteCarloEfficiency:
    """Ensemble RMSE, bootstrap interval, bias, and CRLB ratio."""

    rmse_m: float
    rmse_ci_m: tuple[float, float]
    efficiency: float
    bias_magnitude_m: float
    n_trials: int
    n_failed: int


def monte_carlo_efficiency(
    p_true,
    anchors,
    cfg,
    meas_cfg,
    n_trials: int = DEFAULT_MC_TRIALS,
    seed: int | None = None,
    jitter_m: float = DEFAULT_MC_JITTER_M,
    crlb_rmse_bound_m: float | None = None,
    n_boot: int = DEFAULT_MC_N_BOOT,
) -> MonteCarloEfficiency:
    """Estimate local-estimator RMSE over repeated noise draws at fixed geometry."""
    p_true = np.asarray(p_true, dtype=float)
    rng = np.random.default_rng(seed)
    errors: list[np.ndarray] = []
    n_failed = 0

    for _ in range(int(n_trials)):
        if cfg.uses_rssi:
            z = simulate_rssi_measurements(p_true, anchors, meas_cfg.rssi, rng)
        else:
            z = simulate_range_measurements(p_true, anchors, meas_cfg.range_, rng)

        x0 = p_true + rng.normal(0.0, jitter_m, size=2)
        res = solve_localization(z, anchors, cfg, meas_cfg, x0=x0)
        if res.converged:
            errors.append(np.asarray(res.position, dtype=float) - p_true)
        else:
            n_failed += 1

    if not errors:
        nan = float("nan")
        return MonteCarloEfficiency(
            rmse_m=nan, rmse_ci_m=(nan, nan), efficiency=nan,
            bias_magnitude_m=nan, n_trials=0, n_failed=n_failed,
        )

    err = np.asarray(errors)                        # (n, 2)
    sq = np.sum(err**2, axis=1)                     # squared 2-D error per trial
    rmse = float(np.sqrt(sq.mean()))
    bias = float(np.linalg.norm(err.mean(axis=0)))

    idx = rng.integers(0, len(sq), size=(int(n_boot), len(sq)))
    boot = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))

    eff = (
        crlb_efficiency(rmse, crlb_rmse_bound_m)
        if crlb_rmse_bound_m is not None
        else float("nan")
    )

    return MonteCarloEfficiency(
        rmse_m=rmse, rmse_ci_m=(lo, hi), efficiency=eff,
        bias_magnitude_m=bias, n_trials=len(errors), n_failed=n_failed,
    )


def count_distinct_solutions(
    results: list[SolveResult],
    tol_m: float = DEFAULT_DISTINCT_TOL_M,
    converged_only: bool = True,
) -> int:
    """Greedily count solution positions separated by more than ``tol_m``."""
    positions = [
        np.asarray(r.position, dtype=float)
        for r in results
        if (r.converged or not converged_only)
    ]
    if not positions:
        return 0

    representatives: list[np.ndarray] = []
    for pos in positions:
        if not any(np.linalg.norm(pos - rep) <= tol_m for rep in representatives):
            representatives.append(pos)
    return len(representatives)


@dataclass(frozen=True)
class ModeComparisonRow:
    """Flat record used by CLI and app comparison tables."""

    mode: int
    label: str
    best_error_m: float
    best_objective: float
    rmse_m: float
    bias_magnitude_m: float
    crlb_rmse_bound_m: float
    crlb_ratio: float
    n_distinct: int
    n_clusters: int
    all_basins_consistent: bool
    basin_check_ran: bool
    polished: bool
    n_converged: int
    mc_rmse_m: float
    mc_efficiency: float
    mc_n_trials: int
    mc_n_failed: int


#: Column order for :func:`comparison_table` output, for stable rendering.
COMPARISON_COLUMNS = (
    "mode",
    "label",
    "best_error_m",
    "best_objective",
    "rmse_m",
    "bias_magnitude_m",
    "crlb_rmse_bound_m",
    "crlb_ratio",
    "mc_rmse_m",
    "mc_efficiency",
    "mc_n_trials",
    "mc_n_failed",
    "n_distinct",
    "n_clusters",
    "all_basins_consistent",
    "basin_check_ran",
    "polished",
    "n_converged",
)


def comparison_row(result) -> ModeComparisonRow:
    """Build one comparison row from a :class:`src.pipeline.PipelineResult`.

    Kept untyped on the argument to avoid a circular import: :mod:`src.pipeline`
    imports this module for its metrics, so this module cannot import it back.
    """
    metrics = error_metrics(result.final_positions, result.p_true)
    best = result.best_solution
    best_err = float(np.linalg.norm(best.position - np.asarray(result.p_true, float)))
    bound = result.crlb.rmse_bound_m

    # The unpolished ablation arm has no converged solves, so restricting the distinct
    # count to converged results would report 0 for it. Count all final positions
    # there instead - the question "how many separate answers did this produce?" is
    # meaningful either way.
    n_distinct = count_distinct_solutions(
        result.final_solutions, converged_only=result.polished
    )

    # The ensemble benchmark is optional (it costs n_trials extra solves), so a result
    # without one reports nan rather than silently reusing the single-trial number.
    mc = getattr(result, "mc", None)
    nan = float("nan")

    return ModeComparisonRow(
        mode=result.cfg.mode,
        label=result.cfg.label,
        best_error_m=best_err,
        best_objective=float(best.objective),
        rmse_m=metrics.rmse_m,
        bias_magnitude_m=metrics.bias_magnitude_m,
        crlb_rmse_bound_m=float(bound),
        crlb_ratio=crlb_efficiency(best_err, bound),
        mc_rmse_m=mc.rmse_m if mc is not None else nan,
        mc_efficiency=mc.efficiency if mc is not None else nan,
        mc_n_trials=mc.n_trials if mc is not None else 0,
        mc_n_failed=mc.n_failed if mc is not None else 0,
        n_distinct=n_distinct,
        n_clusters=result.clusters.k,
        all_basins_consistent=all(c.consistent for c in result.basin_checks),
        basin_check_ran=result.basin_check_ran,
        polished=result.polished,
        n_converged=sum(1 for s in result.final_solutions if s.converged),
    )


def comparison_table(results: list) -> list[dict]:
    """Render several :class:`src.pipeline.PipelineResult` objects as table rows.

    Returns plain dicts keyed by :data:`COMPARISON_COLUMNS` so the caller can feed
    them straight to ``pandas.DataFrame`` (the app) or to a text table (the CLI
    example) without either path depending on the other.
    """
    rows = []
    for res in results:
        row = comparison_row(res)
        rows.append({col: getattr(row, col) for col in COMPARISON_COLUMNS})
    return rows


def format_comparison_table(rows: list[dict]) -> str:
    """Fixed-width text rendering of :func:`comparison_table`, for the CLI example."""
    if not rows:
        return "(no results)"

    headers = {
        "label": "mode",
        "best_error_m": "err (m)",
        "best_objective": "objective",
        "crlb_rmse_bound_m": "CRLB (m)",
        "mc_rmse_m": "MC RMSE (m)",
        "mc_efficiency": "efficiency",
        "n_distinct": "distinct",
        "n_clusters": "clusters",
        "all_basins_consistent": "basins ok",
    }

    def cell(row: dict, key: str) -> str:
        # A basin flag from a run where the check never executed must not render as
        # "yes" - that would claim verification that did not happen.
        if key == "all_basins_consistent" and not row.get("basin_check_ran", True):
            return "n/a"
        # An absent ensemble benchmark renders as "-", never as a number that could be
        # mistaken for a measured efficiency.
        if key in ("mc_rmse_m", "mc_efficiency") and not row.get("mc_n_trials", 0):
            return "-"
        return _fmt(row[key])

    widths = {
        key: max(len(title), *(len(cell(r, key)) for r in rows))
        for key, title in headers.items()
    }

    head = "  ".join(title.ljust(widths[k]) for k, title in headers.items())
    rule = "-" * len(head)
    body = "\n".join(
        "  ".join(cell(r, k).ljust(widths[k]) for k in headers)
        for r in rows
    )
    return f"{head}\n{rule}\n{body}"


def _fmt(value) -> str:
    """Compact cell formatting: floats to 3 significant-ish digits, bools as yes/no."""
    if isinstance(value, bool):
        return "yes" if value else "NO"
    if isinstance(value, float):
        if not np.isfinite(value):
            return "inf"
        return f"{value:.3g}" if abs(value) >= 1e-3 or value == 0.0 else f"{value:.2e}"
    return str(value)
