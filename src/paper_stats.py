"""Paper-facing uncertainty and failure summaries."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, statistic=np.mean,
                         n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    values, clusters = np.asarray(values), np.asarray(clusters)
    unique = np.unique(clusters)
    if len(values) != len(clusters) or len(unique) < 2:
        raise ValueError("matching values and at least two clusters are required")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.choice(unique, len(unique), replace=True)
        sample = np.concatenate([values[clusters == c] for c in picked])
        boot[b] = statistic(sample)
    return tuple(float(v) for v in np.quantile(boot, [0.025, 0.975]))


def paired_cluster_effect_ci(a: np.ndarray, b: np.ndarray, clusters: np.ndarray,
                             n_boot: int = 2000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    return float(np.mean(diff)), cluster_bootstrap_ci(diff, clusters, n_boot=n_boot, seed=seed)


@dataclass(frozen=True)
class PaperSummary:
    median_error: float
    p90_error: float
    p95_error: float
    failure_rate: float
    boundary_hit_rate: float
    interval_coverage: float
    mean_objective_evals: float
    mean_runtime_s: float


def paper_summary(errors: np.ndarray, converged: np.ndarray, boundary_hits: np.ndarray,
                  covered: np.ndarray, objective_evals: np.ndarray,
                  runtime_s: np.ndarray) -> PaperSummary:
    arrays = [np.asarray(x) for x in (errors, converged, boundary_hits, covered,
                                      objective_evals, runtime_s)]
    if len(arrays[0]) == 0 or any(len(x) != len(arrays[0]) for x in arrays):
        raise ValueError("all trial arrays must have equal nonzero length")
    finite = np.asarray(errors, float)[np.isfinite(errors)]
    return PaperSummary(float(np.median(finite)), float(np.quantile(finite, .90)),
                        float(np.quantile(finite, .95)), float(1-np.mean(converged)),
                        float(np.mean(boundary_hits)), float(np.mean(covered)),
                        float(np.mean(objective_evals)), float(np.mean(runtime_s)))
