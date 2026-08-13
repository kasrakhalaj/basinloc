"""End-to-end tests for the MLSL-style multistart pipeline.

What these assert, in the order the pipeline runs:

- **Sampling.** LHS actually stratifies - every marginal decile of the box is hit, and
  coverage beats what plain uniform sampling manages at the same ``n``.
- **Prescreening.** 50 in, 30 out; survivors are genuinely the cheapest candidates;
  NaN costs never win.
- **Clustering.** k=3 by default, k=4 on request, ``"auto"`` picks from the allowed
  set; centroids are the means of their members.
- **The whole pipeline.** All four modes run end to end and produce one final solution
  per cluster, each better than the median raw candidate - the minimum bar for
  "the local solve did something".
- **The ablation.** ``polish_centroids=False`` runs, returns comparable output, and is
  measurably worse than the polished arm. If refinement did *not* help, the ablation
  would not be worth reporting.
- **Diagnostics.** Basin checks are produced per cluster and never gate the result;
  metrics and the comparison table survive every mode.

The four modes are always compared on a *shared* candidate set, so differences between
them are differences in mode, not in sampling luck.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.anchors import generate_anchors, generate_target
from src.candidates import (
    DEFAULT_N_CANDIDATES,
    DEFAULT_N_SURVIVORS,
    evaluate_costs,
    generate_candidates,
    prescreen,
)
from src.clustering import (
    AUTO_K_RANGE,
    DEFAULT_K,
    check_basin_consistency,
    cluster_candidates,
    polish,
    select_best_cluster_members,
)
from src.crlb import range_crlb
from src.geometry import DEFAULT_GEO
from src.global_search import reduction_radius_m, select_reduction_starts
from src.metrics import (
    COMPARISON_COLUMNS,
    comparison_table,
    count_distinct_solutions,
    crlb_efficiency,
    error_metrics,
    format_comparison_table,
    monte_carlo_efficiency,
)
from src.pipeline import UNPOLISHED_STATUS, run_all_modes, run_pipeline
from src.profiling import profile_nuisance_at_position
from src.propagation import (
    MeasurementConfig,
    RangeParams,
    RssiParams,
    simulate_range_measurements,
    simulate_rssi_measurements,
)
from src.solver import ALL_MODES, MODE_LABELS, SolverConfig, solve_localization

# -- Shared scenario -------------------------------------------------------------

GEO = DEFAULT_GEO
ANCHORS = generate_anchors(10, GEO, seed=123)
P_TRUE = np.array([1200.0, -3400.0])

RSSI_PARAMS = RssiParams(sigma_db=6.0, beta=3.0, p0_dbm=-30.0)
RANGE_PARAMS = RangeParams(sigma_d_m=30.0, b_true_m=40.0)
MEAS_CFG = MeasurementConfig(rssi=RSSI_PARAMS, range_=RANGE_PARAMS)

SEED = 7
MODE_IDS = {m: MODE_LABELS[m] for m in ALL_MODES}


def _measurements(mode: int, seed: int = SEED) -> np.ndarray:
    """Noisy measurements of ``P_TRUE`` in the data type the mode consumes."""
    rng = np.random.default_rng(seed)
    if mode in (1, 2):
        return simulate_rssi_measurements(P_TRUE, ANCHORS, RSSI_PARAMS, rng)
    return simulate_range_measurements(P_TRUE, ANCHORS, RANGE_PARAMS, rng)


def _z_by_mode(seed: int = SEED) -> dict[int, np.ndarray]:
    """One measurement vector per mode; modes sharing a data type share the vector."""
    rssi = _measurements(1, seed)
    rng_z = _measurements(3, seed)
    return {1: rssi, 2: rssi, 3: rng_z, 4: rng_z}


def test_pipeline_uses_bound_aware_crlb_when_range_bias_pins_at_zero():
    z = np.linalg.norm(ANCHORS - P_TRUE, axis=1)
    result = run_pipeline(
        z, ANCHORS, SolverConfig(mode=4, geo=GEO), MEAS_CFG, P_TRUE,
        seed=91, run_basin_check=False,
    )
    position_only = range_crlb(P_TRUE, ANCHORS, RANGE_PARAMS.sigma_d_m)
    assert result.active_nuisance_bounds == ("b",)
    assert result.crlb.rmse_bound_m == pytest.approx(position_only.rmse_bound_m)
    assert result.crlb_free.rmse_bound_m > result.crlb.rmse_bound_m


@pytest.fixture(scope="module")
def all_mode_results():
    """All four modes run once on a shared candidate set - reused across tests.

    Module-scoped because a full four-mode run is dozens of IPOPT solves; the tests
    that only inspect the output should not each pay for their own run.
    """
    return run_all_modes(_z_by_mode(), ANCHORS, MEAS_CFG, P_TRUE, geo=GEO, seed=SEED)


# -- Stage 1: Latin Hypercube sampling ---------------------------------------------

def test_lhs_generates_requested_count_inside_the_box():
    pts = generate_candidates(DEFAULT_N_CANDIDATES, GEO, seed=SEED)

    assert pts.shape == (DEFAULT_N_CANDIDATES, 2)
    lo, hi = GEO.lower_bounds, GEO.upper_bounds
    assert np.all(pts >= lo) and np.all(pts <= hi)


def test_lhs_stratifies_every_marginal_decile():
    """The defining LHS property: one sample per stratum, per axis.

    With n=50 and 10 bins, perfect stratification puts exactly 5 samples in each
    decile of each axis. Uniform sampling would leave bins empty by chance; LHS
    cannot.
    """
    pts = generate_candidates(50, GEO, seed=SEED)
    lo, hi = GEO.lower_bounds, GEO.upper_bounds

    for axis in (0, 1):
        unit = (pts[:, axis] - lo[axis]) / (hi[axis] - lo[axis])
        counts = np.histogram(unit, bins=10, range=(0.0, 1.0))[0]
        assert np.all(counts == 5), f"axis {axis} deciles not stratified: {counts}"


def test_lhs_coverage_beats_uniform_on_average():
    """LHS should leave smaller voids than uniform sampling at equal n.

    Measured as the largest gap between consecutive sorted samples along each axis -
    exactly the "void a multistart method falls into" failure mode. Averaged over
    30 seeds, because either method can get lucky on a single draw.
    """
    def max_gap(points: np.ndarray) -> float:
        gaps = []
        for axis in (0, 1):
            vals = np.sort(points[:, axis])
            edges = np.concatenate([[GEO.lower_bounds[axis]], vals, [GEO.upper_bounds[axis]]])
            gaps.append(np.max(np.diff(edges)))
        return float(np.mean(gaps))

    lhs_gaps, uniform_gaps = [], []
    for s in range(30):
        lhs_gaps.append(max_gap(generate_candidates(50, GEO, seed=s)))
        uniform_gaps.append(max_gap(GEO.sample_uniform(50, np.random.default_rng(s))))

    assert np.mean(lhs_gaps) < np.mean(uniform_gaps), (
        f"LHS mean max-gap {np.mean(lhs_gaps):.1f} m should beat "
        f"uniform {np.mean(uniform_gaps):.1f} m"
    )


# -- Stage 2: prescreening ----------------------------------------------------------

@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS.get)
def test_prescreen_keeps_the_cheapest_thirty_of_fifty(mode):
    cfg = SolverConfig(mode=mode, geo=GEO)
    cand = prescreen(_measurements(mode), ANCHORS, cfg, MEAS_CFG, seed=SEED)

    assert len(cand.points) == DEFAULT_N_CANDIDATES
    assert len(cand.survivor_idx) == DEFAULT_N_SURVIVORS

    # Survivors are sorted best-first and every one beats every discarded candidate.
    assert np.all(np.diff(cand.survivor_costs) >= 0.0)
    discarded = np.setdiff1d(np.arange(len(cand.points)), cand.survivor_idx)
    assert cand.survivor_costs.max() <= cand.costs[discarded].min()


def test_prescreen_costs_match_a_direct_objective_evaluation():
    """The screening criterion must be the objective IPOPT minimizes, not a proxy."""
    cfg = SolverConfig(mode=3, geo=GEO)
    z = _measurements(3)
    pts = generate_candidates(10, GEO, seed=SEED)

    cand = prescreen(z, ANCHORS, cfg, MEAS_CFG, points=pts, n_survivors=5)
    assert cand.costs == pytest.approx(evaluate_costs(pts, z, ANCHORS, cfg, MEAS_CFG))


def test_profiled_range_screening_recovers_conditional_bias():
    """At fixed position, mode 4 has a closed-form clipped bias optimum."""
    cfg = SolverConfig(mode=4, geo=GEO, screening_nuisance="profiled")
    z = _measurements(4)
    profile = profile_nuisance_at_position(P_TRUE, z, ANCHORS, cfg, MEAS_CFG)
    expected = np.clip(
        np.mean(z - np.linalg.norm(ANCHORS - P_TRUE, axis=1)), 0.0, cfg.b_max_m
    )
    assert profile.params["b"] == pytest.approx(expected)


def test_profiled_screening_never_worse_than_nominal_for_joint_modes():
    """Conditional minimization must weakly improve every candidate's score."""
    points = generate_candidates(12, GEO, seed=91)
    for mode in (2, 4):
        z = _measurements(mode)
        profiled = evaluate_costs(
            points, z, ANCHORS,
            SolverConfig(mode=mode, geo=GEO, screening_nuisance="profiled"),
            MEAS_CFG,
        )
        nominal = evaluate_costs(
            points, z, ANCHORS,
            SolverConfig(mode=mode, geo=GEO, screening_nuisance="nominal"),
            MEAS_CFG,
        )
        assert np.all(profiled <= nominal + 1e-10)


def test_reduction_selector_keeps_sample_local_minima_not_spatial_centroids():
    """A lower-cost neighbour suppresses a sample; a separated basin survives."""
    from src.candidates import CandidateSet

    points = np.array([[0.0, 0.0], [10.0, 0.0], [1000.0, 0.0], [1010.0, 0.0]])
    costs = np.array([1.0, 2.0, 3.0, 4.0])
    cand = CandidateSet(points=points, costs=costs, survivor_idx=np.arange(4))
    selected = select_reduction_starts(cand, GEO, max_starts=3, radius_m=100.0)
    assert selected.indices.tolist() == [0, 2]
    assert selected.n_sample_local_minima == 2


def test_reduction_radius_shrinks_as_sample_count_grows():
    assert reduction_radius_m(500, GEO) < reduction_radius_m(50, GEO)


def test_prescreen_sorts_nan_costs_last():
    """A NaN cost must never win the screen - it would poison the whole run.

    A candidate *on* an anchor does not produce NaN (the objective floors distance at
    ``_MIN_DIST_M``), so the NaN is injected via a non-finite candidate coordinate -
    the actual way this could reach the screen.
    """
    cfg = SolverConfig(mode=3, geo=GEO)
    z = _measurements(3)
    pts = generate_candidates(6, GEO, seed=SEED)
    pts[2] = [np.nan, np.nan]

    cand = prescreen(z, ANCHORS, cfg, MEAS_CFG, points=pts, n_survivors=5)

    assert np.isnan(cand.costs[2]), "expected a NaN cost from a NaN candidate"
    # Five survivors out of six candidates: the NaN must be the one discarded, so it
    # has to land in last place rather than anywhere among the survivors.
    assert 2 not in cand.survivor_idx
    assert not np.any(np.isnan(cand.survivor_costs))


# -- Stage 3: clustering -------------------------------------------------------------

def test_multiple_starts_converge_to_same_optimum():
    """Noiseless pipeline sanity case: all survivor starts recover one solution.

    This deliberately easy test checks deterministic solver/pipeline consistency.
    It does *not* establish that noisy RSS objectives are single-basin, and it is not
    evidence that K-means start selection is useful.  The global-start experiment is
    the place where multiple basins and start-policy value are measured.
    """
    z = _measurements(3)
    cfg = SolverConfig(mode=3, geo=GEO)
    cand = prescreen(z, ANCHORS, cfg, MEAS_CFG, seed=SEED)
    solutions = [
        solve_localization(z, ANCHORS, cfg, MEAS_CFG, x0=p) for p in cand.survivors
    ]

    assert all(s.converged for s in solutions), [s.status_msg for s in solutions]
    positions = np.array([s.position for s in solutions])
    spread = float(np.max(np.linalg.norm(positions - positions[0], axis=1)))
    assert spread < 1e-2, f"survivors reached different optima (spread {spread:.3e} m)"


def test_best_cluster_member_uses_objective_not_centroid_distance():
    points = np.array([
        [0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0], [20.0, 0.0], [21.0, 0.0]
    ])
    clusters = cluster_candidates(points, k=3, seed=4)
    # Make the lower-cost member in every cluster unambiguous.
    costs = np.array([9.0, 1.0, 8.0, 2.0, 7.0, 3.0])
    selected = select_best_cluster_members(points, costs, clusters)
    assert len(selected) == 3
    for cid, idx in enumerate(selected):
        members = np.flatnonzero(clusters.labels == cid)
        assert idx in members
        assert costs[idx] == np.min(costs[members])


def test_cluster_defaults_to_three_clusters():
    pts = generate_candidates(30, GEO, seed=SEED)
    res = cluster_candidates(pts, seed=SEED)

    assert res.k == DEFAULT_K == 3
    assert res.centroids.shape == (3, 2)
    assert set(np.unique(res.labels)) <= {0, 1, 2}
    assert res.sizes().sum() == 30


def test_cluster_accepts_k_of_four():
    res = cluster_candidates(generate_candidates(30, GEO, seed=SEED), k=4, seed=SEED)
    assert res.k == 4
    assert res.centroids.shape == (4, 2)


def test_auto_k_picks_from_the_allowed_range_and_records_scores():
    res = cluster_candidates(generate_candidates(30, GEO, seed=SEED), k="auto", seed=SEED)

    assert res.k in AUTO_K_RANGE
    assert set(res.silhouette_by_k) == set(AUTO_K_RANGE)
    # The chosen k must be the argmax of the recorded scores.
    assert res.silhouette == max(res.silhouette_by_k.values())


def test_centroids_are_the_means_of_their_members():
    pts = generate_candidates(30, GEO, seed=SEED)
    res = cluster_candidates(pts, seed=SEED)

    for cid in range(res.k):
        members = res.members(pts, cid)
        assert res.centroids[cid] == pytest.approx(members.mean(axis=0))


def test_cluster_count_is_clamped_to_available_points():
    """Asking for more clusters than points must not raise."""
    res = cluster_candidates(generate_candidates(2, GEO, seed=SEED), k=4, seed=SEED)
    assert res.k == 2


def test_empty_candidate_set_rejected():
    with pytest.raises(ValueError, match="empty candidate set"):
        cluster_candidates(np.empty((0, 2)))


# -- Stage 4: basin-of-attraction diagnostic ------------------------------------------

def test_basin_check_reports_one_entry_per_cluster(all_mode_results):
    for res in all_mode_results:
        assert len(res.basin_checks) == res.clusters.k
        assert [c.cluster_id for c in res.basin_checks] == list(range(res.clusters.k))


def test_basin_check_probes_non_centroid_members():
    """Probes must start from actual cluster members, not from the centroid itself."""
    cfg = SolverConfig(mode=3, geo=GEO)
    z = _measurements(3)
    cand = prescreen(z, ANCHORS, cfg, MEAS_CFG, seed=SEED)
    clusters = cluster_candidates(cand.survivors, seed=SEED)
    solutions = polish(clusters.centroids, z, ANCHORS, cfg, MEAS_CFG)

    checks = check_basin_consistency(
        cand.survivors, clusters, solutions, z, ANCHORS, cfg, MEAS_CFG
    )

    for chk in checks:
        size = int(clusters.sizes()[chk.cluster_id])
        assert chk.n_probes == (min(2, size) if size > 1 else 0)
        for probe in chk.probe_positions:
            assert np.any(np.all(np.isclose(cand.survivors, probe), axis=1))
            assert not np.allclose(probe, clusters.centroids[chk.cluster_id])


def test_basin_check_is_diagnostic_not_a_gate(all_mode_results):
    """An inconsistent cluster must still produce a final solution."""
    for res in all_mode_results:
        assert len(res.final_solutions) == res.clusters.k, (
            f"{res.cfg.label}: clusters were dropped based on the basin check"
        )


# -- The full pipeline -----------------------------------------------------------------

@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS.get)
def test_pipeline_runs_end_to_end_for_every_mode(mode):
    cfg = SolverConfig(mode=mode, geo=GEO)
    res = run_pipeline(_measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=SEED)

    assert len(res.candidates.points) == DEFAULT_N_CANDIDATES
    assert len(res.candidates.survivor_idx) == DEFAULT_N_SURVIVORS
    assert res.clusters.k == DEFAULT_K
    assert len(res.final_solutions) == DEFAULT_K
    assert res.polished
    assert all(s.converged for s in res.final_solutions), [
        s.status_msg for s in res.final_solutions
    ]
    assert res.crlb.rmse_bound_m > 0.0


@pytest.mark.parametrize("k", [3, 4], ids=lambda k: f"k={k}")
def test_pipeline_produces_three_or_four_final_outputs(k):
    cfg = SolverConfig(mode=3, geo=GEO)
    res = run_pipeline(_measurements(3), ANCHORS, cfg, MEAS_CFG, P_TRUE, k=k, seed=SEED)

    assert len(res.final_solutions) == k
    assert res.final_positions.shape == (k, 2)


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS.get)
def test_final_cost_beats_the_median_raw_candidate(mode):
    """The professor's bar: local refinement must improve on the raw screening.

    Compared against the median of all 50 raw candidate costs - a deliberately
    undemanding baseline, so a failure here means the local solve is not working at
    all rather than merely working poorly.
    """
    cfg = SolverConfig(mode=mode, geo=GEO)
    res = run_pipeline(_measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=SEED)

    median = res.candidates.median_cost
    for sol in res.final_solutions:
        assert sol.objective < median, (
            f"{res.cfg.label}: final objective {sol.objective:.4g} did not beat the "
            f"median raw candidate cost {median:.4g}"
        )


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS.get)
def test_best_solution_beats_the_best_raw_candidate(mode):
    """Stronger than the median bar: beat the single best of the 50 screened points."""
    cfg = SolverConfig(mode=mode, geo=GEO)
    res = run_pipeline(_measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=SEED)

    assert res.best_solution.objective <= res.candidates.best_cost


def test_range_modes_localize_within_a_sane_multiple_of_the_crlb():
    """Range modes should land close to the bound - but only mode 4 is *entitled* to.

    Only the range modes are checked numerically. At macro-cell scale the RSSI bound
    is itself kilometres wide (the log-distance model gives an equivalent ranging std
    of ``d * sigma * ln10 / (10*beta)``, ~46% of the distance at sigma=6 dB, beta=3),
    so a metre threshold there would test the physics, not the solver.

    The two range modes get different thresholds on purpose. Mode 4 is correctly
    specified, so the CRLB is a genuine floor and it should sit near it. Mode 3 fixes
    ``b = 0`` while the data carries a 40 m bias, so it is a *biased* estimator and
    the unbiased CRLB does not bound it at all - its ratio is reported as a sanity
    ceiling, not as an efficiency claim.
    """
    bounds = {4: 3.0, 3: 8.0}
    for mode, limit in bounds.items():
        cfg = SolverConfig(mode=mode, geo=GEO)
        res = run_pipeline(_measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=SEED)
        ratio = res.best_error_m / res.crlb.rmse_bound_m
        assert ratio < limit, (
            f"{res.cfg.label}: error {res.best_error_m:.1f} m is {ratio:.1f}x the "
            f"CRLB bound {res.crlb.rmse_bound_m:.1f} m (limit {limit}x)"
        )


def test_mode4_beats_mode3_under_nlos_bias():
    """The headline result, end to end through the pipeline.

    ``b_true = 40 m`` of NLOS excess path length is baked into the range data. Mode 3
    fixes ``b = 0`` and must absorb that as position error; mode 4 estimates ``b`` and
    should not.
    """
    z = _measurements(3)
    res3 = run_pipeline(z, ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE, seed=SEED)
    res4 = run_pipeline(z, ANCHORS, SolverConfig(mode=4, geo=GEO), MEAS_CFG, P_TRUE, seed=SEED)

    assert res4.best_error_m < res3.best_error_m, (
        f"mode 4 ({res4.best_error_m:.1f} m) should beat mode 3 "
        f"({res3.best_error_m:.1f} m) when the data carries a 40 m NLOS bias"
    )
    assert res4.best_solution.params["b"] == pytest.approx(RANGE_PARAMS.b_true_m, abs=25.0)


def test_all_modes_share_one_candidate_set(all_mode_results):
    """Cross-mode comparison is only fair if the sampling is identical."""
    reference = all_mode_results[0].candidates.points
    for res in all_mode_results[1:]:
        assert res.candidates.points == pytest.approx(reference)


def test_solver_nominals_default_to_the_simulated_channel():
    """The solver must assume the channel that actually generated the data.

    Regression test. ``run_all_modes`` used to build ``SolverConfig(mode=m, geo=geo)``
    with the module-default nominals (beta=3, P0=-30 dBm) no matter what channel
    ``meas_cfg`` described. Any caller sweeping beta therefore generated data at one
    exponent and solved at another, silently misspecifying mode 1 and evaluating the
    RSSI CRLB at the wrong beta - with no visible symptom on default settings, where
    the two happened to agree.
    """
    off_default = MeasurementConfig(
        rssi=RssiParams(p0_dbm=-42.0, beta=3.7, sigma_db=RSSI_PARAMS.sigma_db),
        range_=RANGE_PARAMS,
    )
    assert (off_default.rssi.beta, off_default.rssi.p0_dbm) != (
        SolverConfig(mode=1).beta_nominal,
        SolverConfig(mode=1).p0_nominal_dbm,
    ), "fixture must differ from the defaults or the test cannot detect the bug"

    anchors = generate_anchors(10, DEFAULT_GEO, seed=7)
    p_true = generate_target(DEFAULT_GEO, seed=7)
    rng = np.random.default_rng(7)
    z_rssi = simulate_rssi_measurements(p_true, anchors, off_default.rssi, rng)
    z_range = simulate_range_measurements(p_true, anchors, off_default.range_, rng)

    results = run_all_modes(
        {1: z_rssi, 2: z_rssi, 3: z_range, 4: z_range},
        anchors, off_default, p_true, geo=DEFAULT_GEO, seed=7,
    )

    for res in results:
        assert res.cfg.beta_nominal == pytest.approx(off_default.rssi.beta)
        assert res.cfg.p0_nominal_dbm == pytest.approx(off_default.rssi.p0_dbm)


def test_solver_nominals_can_be_misspecified_on_purpose():
    """Overriding the nominals is still allowed - it just has to be explicit."""
    anchors = generate_anchors(10, DEFAULT_GEO, seed=11)
    p_true = generate_target(DEFAULT_GEO, seed=11)
    rng = np.random.default_rng(11)
    z_rssi = simulate_rssi_measurements(p_true, anchors, RSSI_PARAMS, rng)
    z_range = simulate_range_measurements(p_true, anchors, RANGE_PARAMS, rng)

    results = run_all_modes(
        {1: z_rssi, 3: z_range}, anchors, MEAS_CFG, p_true,
        geo=DEFAULT_GEO, seed=11, beta_nominal=RSSI_PARAMS.beta + 0.8,
    )
    for res in results:
        assert res.cfg.beta_nominal == pytest.approx(RSSI_PARAMS.beta + 0.8)


def test_constrained_pipeline_uses_the_augmented_crlb(all_mode_results):
    """Modes 2 and 4 must be judged against the larger, augmented bound."""
    by_mode = {r.cfg.mode: r for r in all_mode_results}

    assert by_mode[2].crlb.param_names == ("x", "y", "p0", "beta")
    assert by_mode[4].crlb.param_names == ("x", "y", "b")
    assert by_mode[1].crlb.param_names == ("x", "y")
    assert by_mode[3].crlb.param_names == ("x", "y")

    # Augmentation can only loosen the bound - the same relation the CRLB suite asserts.
    assert by_mode[2].crlb.rmse_bound_m >= by_mode[1].crlb.rmse_bound_m
    assert by_mode[4].crlb.rmse_bound_m >= by_mode[3].crlb.rmse_bound_m


def test_constrained_pipeline_respects_bounds(all_mode_results):
    for res in all_mode_results:
        if not res.cfg.is_constrained:
            continue
        lo, hi = res.cfg.bounds()
        for sol in res.final_solutions:
            theta = np.concatenate(
                [sol.position, [sol.params[n] for n in res.cfg.var_names[2:]]]
            )
            assert np.all(theta >= lo - 1e-6)
            assert np.all(theta <= hi + 1e-6)


# -- The polish_centroids ablation --------------------------------------------------

def test_ablation_runs_and_returns_comparable_output():
    """``polish_centroids=False`` must produce the same shape of result, not a stub."""
    cfg = SolverConfig(mode=3, geo=GEO)
    res = run_pipeline(
        _measurements(3), ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=SEED,
        polish_centroids=False,
    )

    assert not res.polished
    assert len(res.final_solutions) == res.clusters.k
    assert all(s.status == UNPOLISHED_STATUS for s in res.final_solutions)
    assert all(not s.converged for s in res.final_solutions)
    # Final positions are exactly the raw centroids.
    assert res.final_positions == pytest.approx(res.clusters.centroids)
    assert res.notes, "the ablation arm must carry a caveat note"


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS.get)
def test_polishing_improves_on_raw_centroids(mode):
    """The ablation must show refinement earning its place.

    Compared on *objective*, not on error: the objective is what the solver minimizes,
    so an increase would mean the polish step is broken. Position error is the noisier
    quantity and is reported in the README rather than asserted here.
    """
    cfg = SolverConfig(mode=mode, geo=GEO)
    kwargs = dict(seed=SEED, k=DEFAULT_K)
    polished = run_pipeline(_measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE, **kwargs)
    raw = run_pipeline(
        _measurements(mode), ANCHORS, cfg, MEAS_CFG, P_TRUE,
        polish_centroids=False, **kwargs,
    )

    assert polished.best_solution.objective < raw.best_solution.objective, (
        f"{cfg.label}: polishing did not lower the objective "
        f"({polished.best_solution.objective:.4g} vs {raw.best_solution.objective:.4g})"
    )


def test_basin_check_skipped_without_polishing():
    """Without converged centroid solutions there is no reference to compare against."""
    res = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, polish_centroids=False,
    )

    assert all(c.n_probes == 0 for c in res.basin_checks)
    assert not res.basin_check_ran
    assert all("needs polished centroids" in c.status for c in res.basin_checks)
    assert any("basin check skipped" in n for n in res.notes)


def test_disabling_the_basin_check_produces_vacuous_entries():
    res = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, run_basin_check=False,
    )

    assert len(res.basin_checks) == res.clusters.k
    assert all(c.n_probes == 0 for c in res.basin_checks)
    # "Not checked (disabled)" must be distinguishable from a genuinely vacuous
    # singleton, so a table reader can see the diagnostic did not run.
    assert all(c.status.startswith("not checked") for c in res.basin_checks)
    assert not res.basin_check_ran


# -- Reproducibility ----------------------------------------------------------------

def test_same_seed_reproduces_the_run():
    cfg = SolverConfig(mode=4, geo=GEO)
    z = _measurements(4)
    a = run_pipeline(z, ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=99)
    b = run_pipeline(z, ANCHORS, cfg, MEAS_CFG, P_TRUE, seed=99)

    assert a.candidates.points == pytest.approx(b.candidates.points)
    assert a.final_positions == pytest.approx(b.final_positions)


# -- Metrics ---------------------------------------------------------------------------

def test_error_metrics_on_a_hand_computed_case():
    positions = np.array([[3.0, 4.0], [-3.0, -4.0]])  # errors of 5 m in opposite directions
    m = error_metrics(positions, np.zeros(2))

    assert m.n == 2
    assert m.rmse_m == pytest.approx(5.0)
    assert m.mean_error_m == pytest.approx(5.0)
    assert m.max_error_m == pytest.approx(5.0)
    # Symmetric errors cancel: large RMSE, zero bias. This is the distinction that
    # separates noise from model misspecification.
    assert m.bias_magnitude_m == pytest.approx(0.0)


def test_error_metrics_detects_systematic_bias():
    positions = np.array([[10.0, 0.0], [12.0, 0.0], [11.0, 0.0]])
    m = error_metrics(positions, np.zeros(2))

    assert m.bias_vector_m == pytest.approx([11.0, 0.0])
    assert m.bias_magnitude_m == pytest.approx(11.0)


def test_crlb_efficiency_ratio():
    assert crlb_efficiency(20.0, 10.0) == pytest.approx(2.0)
    assert crlb_efficiency(10.0, 10.0) == pytest.approx(1.0)
    assert np.isinf(crlb_efficiency(10.0, 0.0))


# -- The ensemble benchmark ------------------------------------------------------
#
# Whether the *estimator* attains the CRLB is already established at 500 trials per
# mode in test_crlb_correctness.py. These tests cover the reusable helper and its
# pipeline wiring instead: that it reports the ensemble quantity, separates bias from
# scatter, and never invents an efficiency figure it was not given a bound for.

def test_monte_carlo_efficiency_reports_the_ensemble_not_one_draw():
    """The helper's RMSE must land near the bound where the model is correct.

    Mode 3 with ``b_true = 0`` is correctly specified. Tolerance matches the
    convention in test_crlb_correctness.py ([0.7, 1.5] x CRLB) - at these trial
    counts a tighter band would flake for sampling reasons, not correctness ones.
    """
    unbiased = MeasurementConfig(
        rssi=RSSI_PARAMS, range_=RangeParams(sigma_d_m=30.0, b_true_m=0.0)
    )
    bound = range_crlb(P_TRUE, ANCHORS, sigma_d_m=30.0).rmse_bound_m

    mc = monte_carlo_efficiency(
        P_TRUE, ANCHORS, SolverConfig(mode=3, geo=GEO), unbiased,
        n_trials=200, seed=4242, crlb_rmse_bound_m=bound,
    )

    assert mc.n_trials >= 190, f"{mc.n_failed}/200 solves failed to converge"
    assert 0.7 <= mc.efficiency <= 1.5, (
        f"mode 3 RMSE {mc.rmse_m:.1f} m vs CRLB {bound:.1f} m = {mc.efficiency:.2f}"
    )
    # Correctly specified => the error is scatter, not a systematic offset.
    assert mc.bias_magnitude_m < mc.rmse_m


def test_monte_carlo_efficiency_separates_bias_from_scatter():
    """Mode 3 under a true NLOS bias must show up as bias, not just a larger RMSE.

    This is the distinction that makes the reported efficiency interpretable: a
    misspecified estimator is not bounded by the unbiased CRLB at all, and the bias
    column is what reveals it.
    """
    biased = MeasurementConfig(
        rssi=RSSI_PARAMS, range_=RangeParams(sigma_d_m=30.0, b_true_m=40.0)
    )
    mc = monte_carlo_efficiency(
        P_TRUE, ANCHORS, SolverConfig(mode=3, geo=GEO), biased,
        n_trials=120, seed=99,
    )
    assert mc.bias_magnitude_m > 5.0, (
        f"expected a systematic offset under a 40 m NLOS bias, got "
        f"{mc.bias_magnitude_m:.2f} m"
    )


def test_monte_carlo_ci_brackets_the_point_estimate():
    mc = monte_carlo_efficiency(
        P_TRUE, ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG,
        n_trials=60, seed=5,
    )
    lo, hi = mc.rmse_ci_m
    assert lo <= mc.rmse_m <= hi
    assert np.isnan(mc.efficiency), "no bound supplied => efficiency must not be invented"


def test_pipeline_attaches_the_benchmark_only_when_asked():
    """mc_trials defaults to 0, so the extra solves are strictly opt-in."""
    without = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, run_basin_check=False,
    )
    assert without.mc is None

    with_mc = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, run_basin_check=False, mc_trials=25,
    )
    assert with_mc.mc is not None
    assert with_mc.mc.n_trials + with_mc.mc.n_failed == 25


def test_comparison_table_renders_absent_benchmark_as_a_dash():
    """An unrun benchmark must never render as a number that reads like a result."""
    res = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, run_basin_check=False,
    )
    rows = comparison_table([res])
    assert rows[0]["mc_n_trials"] == 0
    assert np.isnan(rows[0]["mc_rmse_m"])

    text = format_comparison_table(rows)
    assert "MC RMSE (m)" in text
    assert "nan" not in text.lower()


def test_count_distinct_solutions_collapses_near_duplicates(all_mode_results):
    res = all_mode_results[0]
    n = count_distinct_solutions(res.final_solutions, tol_m=1.0)

    assert 1 <= n <= res.clusters.k
    # A tolerance spanning the whole map must collapse everything to one.
    assert count_distinct_solutions(res.final_solutions, tol_m=1e9) == 1


def test_count_distinct_solutions_ignores_unconverged():
    res = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, polish_centroids=False,
    )
    assert count_distinct_solutions(res.final_solutions, converged_only=True) == 0
    assert count_distinct_solutions(res.final_solutions, converged_only=False) >= 1


def test_comparison_table_covers_every_mode(all_mode_results):
    rows = comparison_table(all_mode_results)

    assert len(rows) == len(ALL_MODES)
    assert [r["mode"] for r in rows] == list(ALL_MODES)
    for row in rows:
        assert set(row) == set(COMPARISON_COLUMNS)
        assert row["crlb_rmse_bound_m"] > 0.0
        assert row["n_clusters"] == DEFAULT_K
        assert row["polished"]


def test_comparison_table_renders_as_text(all_mode_results):
    text = format_comparison_table(comparison_table(all_mode_results))

    for mode in ALL_MODES:
        assert MODE_LABELS[mode] in text
    assert len(text.splitlines()) == len(ALL_MODES) + 2  # header + rule + one row each


def test_unverified_basins_render_as_na_not_yes():
    """An unrun diagnostic must not render as a pass in the report table.

    Regression guard: the table previously printed "yes" for a run whose basin check
    never executed, which reads as verification that did not happen.
    """
    res = run_pipeline(
        _measurements(3), ANCHORS, SolverConfig(mode=3, geo=GEO), MEAS_CFG, P_TRUE,
        seed=SEED, run_basin_check=False,
    )
    rows = comparison_table([res])

    assert rows[0]["basin_check_ran"] is False
    body = format_comparison_table(rows).splitlines()[-1]
    assert "n/a" in body
    assert not body.endswith("yes")
