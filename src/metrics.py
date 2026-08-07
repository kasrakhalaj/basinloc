"""Accuracy metrics and the multi-mode comparison table.

Everything here compares a *set* of solver outputs against ground truth and against
the CRLB. Three questions are answered:

1. **How accurate is the estimate?** RMSE and bias, the latter separated into a vector
   (which direction the estimator leans) and its magnitude. Bias is the metric that
   separates mode 3 from mode 4 under NLOS: mode 3's misspecified ``b = 0`` produces a
   systematic offset that no amount of averaging removes.
2. **How close to optimal is it?** The CRLB efficiency ratio, ``achieved / bound``.
   Around 1 means the solver is extracting essentially all the information in the data.
   Substantially above 1 means information is being left on the table. Substantially
   *below* 1 is a red flag rather than good news - for an unbiased estimator it is
   impossible, so it points to a biased estimator (mode 3 under NLOS), an unrealistically
   informative starting point, or noise that is not what the FIM assumed.
3. **Did the multistart find one optimum or several?**
   :func:`count_distinct_solutions` collapses converged positions that agree within a
   tolerance. This is the lightweight stand-in for the Boender et al. (1982) Bayesian
   estimate of the number of local minima: that method estimates how many optima exist
   *including ones not yet found*, from the observed counts. Counting distinct observed
   solutions is strictly less than that - it never extrapolates - but it answers the
   question the report actually asks, namely whether these four modes' landscapes are
   multimodal at this geometry.
"""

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
#: efficiency experiment's convention (``JITTER_M`` in ``experiments/analysis.py``):
#: the CRLB is a *local* bound, so starts are perturbed around the truth to isolate
#: estimator efficiency from global-convergence failures.
DEFAULT_MC_JITTER_M = 300.0

#: Bootstrap resamples for the RMSE confidence interval.
DEFAULT_MC_N_BOOT = 2000


@dataclass(frozen=True)
class ErrorMetrics:
    """Accuracy of a set of estimates against a known truth.

    Attributes
    ----------
    n:
        Number of estimates summarized.
    rmse_m:
        Root-mean-square position error, metres. With one estimate this is just its
        error magnitude.
    mean_error_m:
        Mean error magnitude, metres.
    max_error_m:
        Worst single error, metres.
    bias_vector_m:
        Mean *signed* error ``(dE, dN)``, metres. A large magnitude here with small
        spread is the signature of model misspecification rather than noise.
    bias_magnitude_m:
        Norm of ``bias_vector_m``.
    """

    n: int
    rmse_m: float
    mean_error_m: float
    max_error_m: float
    bias_vector_m: np.ndarray
    bias_magnitude_m: float


def error_metrics(positions: np.ndarray, p_true: np.ndarray) -> ErrorMetrics:
    """Summarize position errors of ``positions`` against ``p_true``.

    Parameters
    ----------
    positions:
        Estimated positions, shape ``(n, 2)``. A single ``(2,)`` position is accepted.
    p_true:
        Ground-truth position, shape ``(2,)``.
    """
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
    """Ensemble RMSE over repeated noise draws, and its ratio to the CRLB.

    This is the quantity that the CRLB actually bounds. A single run's
    ``best_error_m`` is one realization of a random variable whose *root-mean-square*
    over the noise ensemble is what the bound constrains; comparing one draw against
    it is a category error, and yields ratios below 1 roughly half the time even for a
    perfectly correct estimator.

    Attributes
    ----------
    rmse_m:
        Root-mean-square position error over all successful trials.
    rmse_ci_m:
        Percentile bootstrap 95% interval for ``rmse_m``. Without it, a ratio of 0.95
        and a ratio of 1.6 can be indistinguishable at this trial count.
    efficiency:
        ``rmse_m / crlb_rmse_bound_m``. Near 1 means the estimator attains the bound.
    bias_magnitude_m:
        Norm of the mean error vector - separates *bias* (model misspecification) from
        *variance* (noise). An efficient-looking RMSE with large bias is not efficient,
        it is a biased estimator that the unbiased CRLB does not bound at all.
    n_trials, n_failed:
        Trials attempted successfully, and trials whose solve did not converge.
    """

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
    """Estimate the ensemble RMSE of the local estimator and compare it to the CRLB.

    Redraws the measurement noise ``n_trials`` times against a *fixed* geometry and
    solves each draw, so the spread reflects noise only. Starting points are jittered
    within ``jitter_m`` of the truth rather than drawn globally: the CRLB is a local
    bound on an estimator that has found the right basin, so a global-search failure
    would contaminate the efficiency figure with a different phenomenon. The global
    search is what the multistart pipeline is measured on separately.

    Non-converged trials are counted in ``n_failed`` and excluded from the RMSE rather
    than folded in at whatever point IPOPT abandoned - including them would report a
    number that is neither the estimator's RMSE nor a bound violation.

    Parameters
    ----------
    crlb_rmse_bound_m:
        The bound to compare against, normally ``PipelineResult.crlb.rmse_bound_m``.
        When omitted, ``efficiency`` is ``nan`` and only the RMSE is reported.
    """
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
    """Count distinct local optima among solver outputs.

    Greedy single-linkage on position: each result joins the first existing group
    whose representative is within ``tol_m``, otherwise it starts a new group. At
    these scales - a handful of results, well-separated optima - greedy grouping and a
    full clustering agree, and greedy keeps the diagnostic trivially inspectable.

    Parameters
    ----------
    results:
        Solver outputs to examine.
    tol_m:
        Positions within this distance count as the same optimum.
    converged_only:
        Skip non-converged results. A solve that hit ``max_iter`` stopped somewhere
        arbitrary, so counting it would inflate the apparent number of optima.
    """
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
    """One mode's row in the four-mode comparison table.

    Attributes
    ----------
    mode, label:
        Which solver mode this summarizes.
    best_error_m:
        Position error of the lowest-objective final solution - the answer the
        pipeline would actually report.
    best_objective:
        That solution's objective value.
    rmse_m:
        RMSE across *all* of that mode's final solutions.
    bias_magnitude_m:
        Magnitude of the mean signed error.
    crlb_rmse_bound_m:
        The applicable CRLB (augmented for constrained modes).
    crlb_ratio:
        ``best_error_m / crlb_rmse_bound_m``.
    n_distinct:
        Distinct optima among the final solutions.
    n_clusters:
        Clusters the survivors were partitioned into.
    all_basins_consistent:
        True when every cluster's basin check passed. False flags that the Euclidean
        K-means proxy broke down somewhere - reported, never suppressed. Read together
        with ``basin_check_ran``: "no cluster failed" and "no cluster was tested" are
        different claims and must not render identically.
    basin_check_ran:
        Whether the basin diagnostic actually executed for this run.
    polished:
        Whether centroid refinement ran. When False this row is the clustering-only
        ablation arm, so ``n_converged`` is 0 by construction and the errors are those
        of raw cluster centroids.
    n_converged:
        How many final solves reported convergence.
    mc_rmse_m, mc_efficiency, mc_n_trials, mc_n_failed:
        Ensemble benchmark of the *local estimator* (:class:`MonteCarloEfficiency`),
        when the pipeline ran one. ``mc_rmse_m`` is what the CRLB actually bounds;
        ``mc_efficiency = mc_rmse_m / crlb_rmse_bound_m`` is the honest efficiency
        figure. ``mc_rmse_m`` is ``nan`` when the pipeline ran with ``mc_trials=0``.
    """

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
