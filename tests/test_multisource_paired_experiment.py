"""Regression checks for one-factor-at-a-time pairing in the paper validation study."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from experiments.multisource_paper_validation import FIG9_ITERATIONS, _run_paired_sweep
from src.multisource import MultiSourceConfig


def test_fig9_iteration_schedule_matches_paper():
    assert FIG9_ITERATIONS == (1, 3, 5, 7, 9, 11, 13, 15)


def test_iteration_sweep_keeps_sparse_and_srml_baselines_identical():
    cfg = MultiSourceConfig(
        n_sensors=30,
        n_sources=2,
        grid_points=49,
        shadow_sigma_db=4.0,
        bcs_max_iter=40,
        ml_max_iter=60,
    )
    # Reuse an existing sweep code so the helper's deterministic seed map applies.
    records = _run_paired_sweep(
        "sdu_iterations_sigma4",
        [(1.0, cfg, 1), (3.0, cfg, 3)],
        trials=1,
    )
    for method in ("sparse_kmeans", "sr_ml"):
        rows = sorted(
            [r for r in records if r["method"] == method],
            key=lambda r: r["value"],
        )
        assert len(rows) == 2
        assert rows[0]["scene_seed"] == rows[1]["scene_seed"]
        assert rows[0]["algorithm_seed"] == rows[1]["algorithm_seed"]
        assert rows[0]["status"] == rows[1]["status"]
        assert rows[0]["valid_run"] == rows[1]["valid_run"]
        if rows[0]["valid_run"]:
            assert rows[0]["rrmse"] == rows[1]["rrmse"]
            assert rows[0]["rmse_m"] == rows[1]["rmse_m"]
            assert rows[0]["max_error_m"] == rows[1]["max_error_m"]
            if np.isfinite(rows[0]["objective"]):
                assert rows[0]["objective"] == rows[1]["objective"]
        else:
            assert rows[0]["sparse_candidate_count"] == rows[1]["sparse_candidate_count"]
            assert rows[0]["sparse_threshold"] == rows[1]["sparse_threshold"]
