"""Design-level tests for the V3 global-start experiment."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import global_start_study_v2 as v2
from experiments import global_start_study_v3 as v3
from src.candidates import CandidateSet
from src.clustering import cluster_candidates, select_best_cluster_members
from src.solver import SolveResult


def _result(position, objective, x0=None, mode=1):
    p = np.asarray(position, dtype=float)
    start = p.copy() if x0 is None else np.asarray(x0, dtype=float)
    return SolveResult(
        position=p,
        objective=float(objective),
        converged=True,
        status=0,
        status_msg="ok",
        params={},
        mode=mode,
        x0=start,
        n_iter=1,
        n_objective_evals=2,
        n_gradient_evals=1,
        runtime_s=0.001,
    )


def test_reference_diagnostics_separates_single_common_and_rare_best():
    single = [_result([0, 0], 1.0), _result([0.1, 0], 1.0)]
    d = v3._reference_diagnostics(single)
    assert d is not None
    assert d.optimization_regime == "single_observed"

    common = [
        _result([0, 0], 1.0), _result([0.2, 0], 1.0),
        _result([10, 0], 2.0),
    ]
    d = v3._reference_diagnostics(common)
    assert d is not None
    assert d.distinct_optima == 2
    assert d.optimization_regime == "multi_best_common"
    assert d.best_objective_hit_rate == pytest.approx(2 / 3)

    rare = [
        _result([0, 0], 1.0),
        _result([10, 0], 2.0), _result([10.1, 0], 2.0),
        _result([20, 0], 3.0),
    ]
    d = v3._reference_diagnostics(rare)
    assert d is not None
    assert d.optimization_regime == "multi_best_rare"
    assert d.best_objective_hit_rate == pytest.approx(0.25)


def test_kmeans_prefixes_are_ordered_by_cluster_quality_not_cluster_id():
    points = np.array([
        [-100.0, 0.0], [-101.0, 0.0],
        [0.0, 0.0], [1.0, 0.0],
        [100.0, 0.0], [101.0, 0.0],
    ])
    costs = np.array([50.0, 40.0, 1.0, 2.0, 20.0, 30.0])
    cand = CandidateSet(points=points, costs=costs, survivor_idx=np.arange(len(points)))
    seed = 17
    clusters = cluster_candidates(cand.survivors, k=3, seed=seed)
    member_idx = select_best_cluster_members(cand.survivors, cand.survivor_costs, clusters)

    centroid_results = [_result(c, 10 + cid, x0=c) for cid, c in enumerate(clusters.centroids)]
    member_results = [
        _result(cand.survivors[idx], 20 + cid, x0=cand.survivors[idx])
        for cid, idx in enumerate(member_idx)
    ]
    centroid_run = v2.StrategyRun(centroid_results, 6, 0, 0.0)
    member_run = v2.StrategyRun(member_results, 6, 0, 0.0)

    cent, memb = v3._quality_order_kmeans_runs(cand, centroid_run, member_run, seed)
    # The first budget must represent the cluster containing the globally best
    # screened candidate (cost 1 at x=0), regardless of K-means label numbering.
    assert np.linalg.norm(memb.results[0].x0[:2] - np.array([0.0, 0.0])) <= 1.1
    assert np.linalg.norm(cent.results[0].x0[:2] - np.array([0.5, 0.0])) <= 1.1


def test_budget_monotonicity_audit_accepts_nested_improvement_and_flags_worsening():
    cfg = v3.StudyConfig(n_geometries=3, n_trials=1, bootstrap_reps=10)
    base = {
        "geometry": 0,
        "trial": 0,
        "mode": 1,
        "strategy_family": "random",
        "objective_tolerance": 1e-6,
    }
    rows = [
        {**base, "budget": 1, "objective_regret": 3.0},
        {**base, "budget": 2, "objective_regret": 2.0},
        {**base, "budget": 3, "objective_regret": 2.0},
    ]
    audit = v3._budget_monotonicity_audit(rows, cfg)
    row = next(r for r in audit if r["mode"] == 1 and r["strategy_family"] == "random")
    assert row["monotonicity_violations"] == 0

    rows[2]["objective_regret"] = 2.5
    audit = v3._budget_monotonicity_audit(rows, cfg)
    row = next(r for r in audit if r["mode"] == 1 and r["strategy_family"] == "random")
    assert row["monotonicity_violations"] == 1


def test_main_v3_keeps_three_clusters_for_the_nested_1_2_3_budget_design():
    with pytest.raises(ValueError, match="cluster_k=3"):
        v3.StudyConfig(cluster_k=4)
