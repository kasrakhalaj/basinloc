"""Explicit experimental restart variants; observations only, never scene truth.

The historical sparse/dictionary-update estimators remain unchanged. These
variants share the legacy pool policy's initialization and local optimizer.
"""
from dataclasses import asdict
from time import perf_counter

import numpy as np
from scipy.stats import qmc

from .multisource import (
    EvaluationBudgetExceeded, SparseCandidateError, refine_ml_slsqp,
    regular_grid, sparse_kmeans_initializer,
)

VARIANTS = ("coverage_only", "fallback_only", "coverage_fallback")
MAX_ATTEMPTS = 7
GLOBAL_STEPS = (2, 4, 6)


def global_starts(cfg, seed, count):
    """Latin-hypercube configurations over the entire 2K-dimensional ROI box."""
    unit = qmc.LatinHypercube(d=2 * cfg.n_sources, seed=seed).random(count)
    return unit.reshape(count, cfg.n_sources, 2) * np.array(
        [cfg.roi_width_m, cfg.roi_height_m]
    )


def restart_policy(observed, sensors, cfg, seed, budget, variant):
    """Return an auditable path and the best completed accepted likelihood.

    coverage_only: cluster, pool, global, pool, global, pool, global.
    fallback_only: unchanged pool schedule on success; seven global attempts
      if sparse candidate construction fails.
    coverage_fallback: combines the two explicitly declared modifications.

    A global attempt is a new full source configuration, not a truth-informed
    perturbation. Failed/unfinished solves never replace an accepted incumbent.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be a positive integer")
    observed = np.asarray(observed, dtype=float)
    sensors = np.asarray(sensors, dtype=float)
    if (observed.ndim != 1 or not len(observed) or sensors.shape != (len(observed), 2)
            or not np.all(np.isfinite(observed)) or np.any(observed <= 0)
            or not np.all(np.isfinite(sensors))):
        raise ValueError("finite sensors and strictly positive finite RSS are required")
    started = perf_counter()
    grid = regular_grid(cfg)
    trace, accepted = [], []
    spent = attempted = 0
    ml_s = selection_s = 0.0
    last = None
    stop = "attempt_limit"
    fallback_used = False
    initial_failure = False
    t = perf_counter()
    try:
        initial = sparse_kmeans_initializer(observed, sensors, grid, cfg, seed)
    except SparseCandidateError as exc:
        initial = None
        initial_failure = True
        trace.append(dict(step=0, status="candidate_failure", message=str(exc), evaluations=0))
    sparse_s = perf_counter() - t

    fallback_used = initial_failure and variant != "coverage_only"
    if initial_failure and not fallback_used:
        stop = "candidate_failure"
        attempts = 0
    else:
        attempts = MAX_ATTEMPTS
    t = perf_counter()
    pool_rng = np.random.default_rng(seed + 700000)
    # Independent streams keep sparse-pool draws identical across ablations.
    broad = global_starts(cfg, seed + 800000, len(GLOBAL_STEPS)) if variant != "fallback_only" and initial is not None else None
    fallback = global_starts(cfg, seed + 900000, MAX_ATTEMPTS) if fallback_used else None
    selection_s += perf_counter() - t
    for step in range(attempts):
        if spent >= budget:
            stop = "budget"
            break
        t = perf_counter()
        powers = np.full(cfg.n_sources, (cfg.power_low_mw + cfg.power_high_mw) / 2)
        sigma = (cfg.shadow_sigma_low_db + cfg.shadow_sigma_high_db) / 2
        if fallback_used:
            centers = fallback[step].copy()
            kind = "global_fallback"
        elif step == 0:
            centers = initial.centers.copy()
            kind = "sparse_cluster"
        else:
            pool = grid[initial.mask]
            # Consume every pool draw even when replaced by a global start.
            centers = pool[pool_rng.choice(len(pool), cfg.n_sources, replace=False)].copy()
            kind = "sparse_pool"
            if broad is not None and step in GLOBAL_STEPS:
                centers = broad[GLOBAL_STEPS.index(step)].copy()
                kind = "global_coverage"
        start = dict(positions=centers, powers_mw=powers, sigma_db=sigma, kind=kind)
        selection_s += perf_counter() - t
        t = perf_counter()
        attempted += 1
        try:
            est = refine_ml_slsqp(observed, sensors, centers, powers, sigma, cfg,
                                 evaluation_budget=budget - spent)
        except EvaluationBudgetExceeded as exc:
            spent += exc.evaluations
            ml_s += perf_counter() - t
            trace.append(dict(step=step, status="budget", evaluations=exc.evaluations, start=start))
            stop = "budget"
            break
        ml_s += perf_counter() - t
        spent += est.n_objective_evals
        record = dict(step=step, status="ok" if est.converged else "ml_failure",
                      start=start, evaluations=est.n_objective_evals, estimate=asdict(est))
        trace.append(record)
        last = record if est.converged else None
        if est.converged:
            accepted.append(record)
    incumbent = min(accepted, key=lambda r: r["estimate"]["objective"]) if accepted else None
    return dict(strategy=variant, trace=trace, last=last, incumbent=incumbent, stop=stop,
                evaluations=spent, budget=budget, attempted_solves=attempted, sparse_calls=1,
                sparse_s=sparse_s, ml_s=ml_s, selection_s=selection_s,
                runtime_s=perf_counter() - started,
                initial_candidate_failure=initial_failure, fallback_used=fallback_used)
