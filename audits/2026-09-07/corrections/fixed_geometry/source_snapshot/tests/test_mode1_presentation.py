import numpy as np

from experiments.mode1_presentation import (
    HEADLINE_STRATEGIES,
    MODE1_GEO,
    StudyConfig,
    _summary,
    geometry_neighborhood_starts,
)
from src.candidates import CandidateSet
from src.propagation import RssiParams


def test_presentation_defaults_match_requested_mode1_setup():
    cfg = StudyConfig()
    assert MODE1_GEO.extent_e_m == 5000.0
    assert MODE1_GEO.extent_n_m == 5000.0
    assert cfg.n_anchors == 6
    assert cfg.candidate_count == 50
    assert cfg.survivor_count == 30
    assert cfg.local_budget == 3
    assert cfg.noise_levels_db == (2.0, 4.0, 6.0, 8.0)
    assert HEADLINE_STRATEGIES == (
        "top3", "prescreen_kmeans3", "prescreen_kmeans_mean3", "geometry_neighborhood3"
    )


def test_geometry_neighborhood_uses_best_candidate_and_stays_inside_roi():
    points = np.array([
        [2000.0, 2000.0],
        [100.0, -100.0],
        [-1500.0, 1200.0],
        [500.0, 600.0],
    ])
    costs = np.array([8.0, 1.0, 4.0, 3.0])
    cand = CandidateSet(points=points, costs=costs, survivor_idx=np.array([1, 3, 2]))
    anchors = np.array([
        [-2000.0, -1800.0],
        [1900.0, -1700.0],
        [-2100.0, 1700.0],
        [2000.0, 1800.0],
        [0.0, -2200.0],
        [0.0, 2200.0],
    ])
    starts = geometry_neighborhood_starts(
        cand, anchors, RssiParams(p0_dbm=-30.0, beta=3.0, sigma_db=6.0),
        geo=MODE1_GEO, radius_frac=0.08,
    )
    assert starts.shape == (3, 2)
    np.testing.assert_allclose(starts[0], points[1])
    assert np.all(MODE1_GEO.contains(starts))
    assert np.linalg.norm(starts[1] - starts[0]) > 0.0
    assert np.linalg.norm(starts[2] - starts[0]) > 0.0


def test_summary_reports_crlb_and_efficiency_ratio():
    records = []
    for strategy in HEADLINE_STRATEGIES:
        records += [
            {
                "sigma_db": 6.0, "strategy": strategy, "converged": True,
                "position_error_m": 100.0, "crlb_rmse_m": 80.0,
                "success_best_known": True, "objective_regret": 0.0,
                "selection_objective_evals": 50, "local_solves": 3,
                "local_objective_evals": 20, "selection_wall_s": 0.01,
                "local_wall_s": 0.02,
            },
            {
                "sigma_db": 6.0, "strategy": strategy, "converged": True,
                "position_error_m": 200.0, "crlb_rmse_m": 160.0,
                "success_best_known": True, "objective_regret": 0.0,
                "selection_objective_evals": 50, "local_solves": 3,
                "local_objective_evals": 20, "selection_wall_s": 0.01,
                "local_wall_s": 0.02,
            },
        ]
    rows = _summary(records, HEADLINE_STRATEGIES)
    top = next(r for r in rows if r["strategy"] == "top3")
    assert np.isclose(top["rmse_m"], np.sqrt((100.0**2 + 200.0**2) / 2.0))
    assert np.isclose(top["rms_crlb_m"], np.sqrt((80.0**2 + 160.0**2) / 2.0))
    assert np.isclose(top["rmse_over_rms_crlb"], 1.25)


def test_mode1_latin_hypercube_candidates_respect_centered_5km_bounds():
    from src.candidates import generate_candidates

    pts = generate_candidates(1000, MODE1_GEO, seed=12345)
    assert pts.shape == (1000, 2)
    assert np.all(MODE1_GEO.contains(pts))
    assert np.all(pts[:, 0] >= -2500.0) and np.all(pts[:, 0] <= 2500.0)
    assert np.all(pts[:, 1] >= -2500.0) and np.all(pts[:, 1] <= 2500.0)


def test_mode1_roi_is_centered_not_zero_to_5000():
    np.testing.assert_allclose(MODE1_GEO.lower_bounds, [-2500.0, -2500.0])
    np.testing.assert_allclose(MODE1_GEO.upper_bounds, [2500.0, 2500.0])
