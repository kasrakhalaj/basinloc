import numpy as np
import pytest

pytest.importorskip("cyipopt")

from experiments import global_start_study_v4 as v4
from src.candidates import CandidateSet


def test_kmeans_nd_handles_four_dimensional_decision_features():
    rng = np.random.default_rng(7)
    groups = [rng.normal(loc=center, scale=0.01, size=(10, 4)) for center in (0.0, 2.0, 4.0)]
    clusters = v4._kmeans_nd(np.vstack(groups), k=3, seed=17)
    assert sorted(clusters.sizes().tolist()) == [10, 10, 10]


def test_top2_diverse_preserves_two_best_cost_starts_and_uses_new_cluster():
    points = np.array([
        [0.0, 0.0], [0.1, 0.0],
        [5.0, 0.0], [5.1, 0.0],
        [10.0, 0.0], [10.1, 0.0],
    ])
    costs = np.array([1.0, 2.0, 3.0, 6.0, 4.0, 5.0])
    cand = CandidateSet(points=points, costs=costs, survivor_idx=np.arange(6))
    clusters = v4._kmeans_nd(v4._normalize_xy(points), k=3, seed=3)
    idx = v4._top2_plus_diverse_indices(cand, clusters)

    assert idx[0] == 0
    assert idx[1] == 1
    assert clusters.labels[idx[2]] not in {clusters.labels[0], clusters.labels[1]}
