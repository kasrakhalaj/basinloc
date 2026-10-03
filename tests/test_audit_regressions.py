"""Regression cases for the September 2026 scientific/code audit."""
from dataclasses import replace
import itertools
import json

import numpy as np
import pytest

from experiments import large_scale_sampling_study as study
from experiments.multisource_paper_validation import _summary, _sdu_vs_srml
from src.anchors import generate_anchors, generate_target
from src.clustering import cluster_candidates
from src.crlb import SingularFIMError, constrained_crlb, rssi_crlb, rssi_fim_position
from src.initializers import hu_two_step_estimator
from src.multisource import MultiSourceConfig, refine_ml_slsqp, matched_position_errors, simulate_scene, estimate_multisource
from src.propagation import MeasurementConfig, RssiParams, rssi_mean, rssi_grad_enu
from src.research import bias_covariance, paired_rmse_bootstrap
from src.solver import SolverConfig, objective, solve_localization


def test_bound_relaxation_regression_scene258():
    sid = 258
    seed = 84200 + 17*sid
    geo = study.MODE1_GEO
    anchors = generate_anchors(6,geo,seed=seed,min_separation_m=250)
    target = generate_target(geo,seed=seed+1,margin_frac=.1)
    rssi=RssiParams(sigma_db=2)
    z=rssi_mean(np.linalg.norm(anchors-target,axis=1),-30,3)+2*np.random.default_rng(seed+2).standard_normal(6)
    cand=study.prescreen_rssi(z,anchors,rssi,n_candidates=50,n_survivors=30,geo=geo,seed=84200+100000+sid)
    starts=study.geometry_neighborhood_starts(cand,anchors,rssi,geo=geo,radius_frac=.08)
    results=[solve_localization(z,anchors,SolverConfig(geo=geo,position_bounded=True),MeasurementConfig(rssi=rssi),x0=x)
             for x in starts]
    assert all(r.converged for r in results)
    assert all(r.bound_violation_m <= 1e-5 for r in results)
    assert all(r.boundary_hit for r in results)


def test_zero_noise_is_limit_not_infinite_fim():
    anchors=np.array([[-10.,0],[10.,0],[0.,20]])
    result=rssi_crlb(np.array([0.,1]),anchors,0,3)
    assert result.benchmark_kind == "zero_noise_limit"
    assert result.fim_reference_sigma_db == 1
    assert np.all(np.isfinite(result.fim))
    with pytest.raises(ValueError,match="zero noise"):
        rssi_fim_position(np.array([0.,1]),anchors,0,3)
    with pytest.raises(SingularFIMError):
        rssi_crlb(np.zeros(2),np.array([[1.,0],[2.,0],[3.,0]]),0,3)


def test_simulator_and_solver_share_distance_floor():
    anchors=np.array([[0.,0],[1.,0],[0.,1]])
    p=np.array([1e-8,0.])
    z=rssi_mean(np.linalg.norm(anchors-p,axis=1),-30,3)
    assert objective(p,z,anchors,SolverConfig(),1) < 1e-20
    dx,dy=rssi_grad_enu(p,anchors,-30,3)
    assert dx[0] == dy[0] == 0


def test_clusters_accept_singletons_and_reject_impossible_groups():
    result=cluster_candidates(np.array([[0.,0],[1.,1],[2.,2]]),3,42)
    np.testing.assert_equal(result.sizes(),[1,1,1])
    assert result.silhouette is None
    with pytest.raises(ValueError,match="distinct"):
        cluster_candidates(np.ones((30,2)),3)
    points=np.repeat([[0.,0],[1.,1],[2.,2]], [20,4,3],axis=0)
    assert np.all(cluster_candidates(points,3,42).sizes()>0)


@pytest.mark.parametrize("params",[{"sigma_db":-1},{"sigma_db":np.nan},{"beta":np.inf},{"d0_m":0}])
def test_invalid_rss_parameters_rejected(params):
    with pytest.raises(ValueError):
        RssiParams(**params)


def test_hu_rejects_unidentifiable_transformed_system():
    with pytest.raises(ValueError,match="collinear"):
        hu_two_step_estimator(np.ones(3),np.array([[0.,0],[1.,0],[2.,0]]),-30,3)


def test_invalid_likelihood_plateau_is_not_success():
    cfg=MultiSourceConfig(n_sources=2,n_sensors=4,grid_points=25,ml_bounds_mode="positive_only")
    result=refine_ml_slsqp(np.ones(4),np.array([[0.,0],[100.,0],[0.,100],[100.,100]]),
                           np.array([[25.,25],[75.,75]]),np.array([2500.,3000]),1000,cfg)
    assert not result.converged
    assert "invalid" in result.status_msg


def test_matching_minimizes_squared_error_not_distance():
    rng=np.random.default_rng(8123)
    for _ in range(20):
        a,b=rng.normal(size=(2,3,2))
        expected=min(np.sum((a-b[list(p)])**2) for p in itertools.permutations(range(3)))
        assert np.isclose(np.sum(matched_position_errors(a,b)**2),expected)


def test_multisource_ensemble_metric_and_common_success_pairing():
    rows=[dict(sweep="x",value=1,trial=t,method=m,rrmse=e,rmse_m=e,
               valid_run=valid,converged=valid,status="ok" if valid else "ml_failure")
          for t,m,e,valid in [(0,"sr_ml",1.,True),(1,"sr_ml",3.,True),
                              (0,"sdu",2.,True),(1,"sdu",99.,False)]]
    summary=_summary(rows)
    sr=next(r for r in summary if r["method"]=="sr_ml")
    assert sr["mean_rrmse"]==2
    assert np.isclose(sr["ensemble_rrmse"],np.sqrt(5))
    paired=_sdu_vs_srml(rows,"x")
    assert paired["n_common_successful_pairs"]==1
    assert paired["mean_ensemble_rrmse_improvement_srml_minus_sdu"] == -1


def test_bias_covariance_identity_and_paired_bootstrap():
    stats=bias_covariance(np.array([[1.,2],[3.,4],[5.,6]]),np.zeros(2))
    assert abs(stats["decomposition_residual_m2"])<1e-12
    assert np.isclose(stats["bias_norm_m"],5)
    ci=paired_rmse_bootstrap([1,2,3],[1,2,3],n_boot=50)
    assert ci["delta_rmse_m"]==ci["ci_low_m"]==ci["ci_high_m"]==0


def test_main_runner_serializes_raw_traces_and_undefined_ratio(tmp_path):
    cfg=study.StudyConfig(n_scenes=1,candidate_count=3,survivor_count=3,noise_levels_db=(0.,),num_workers=1)
    summary=study.run_large_scale_study(cfg,tmp_path,verbose=False)
    assert all(r["rmse_over_crlb"] is None for r in summary)
    raw=json.loads((tmp_path/"scene_00000_sigma_0.json").read_text())
    assert raw["solve_traces"]["lhs_top3"][0]["x0"]
    assert len(raw["methods"])==15
    meta=json.loads((tmp_path/"metadata.json").read_text())
    assert meta["total_solves"]==sum(r["total_solves"] for r in summary)==33
    assert (tmp_path/"source_snapshot/src/solver.py").exists()
    assert (tmp_path/"comparison_plot.png").exists()
    with pytest.raises(ValueError,match="not empty"):
        study.run_large_scale_study(cfg,tmp_path,verbose=False)


def test_failed_iterates_never_count_as_best_known_hits(monkeypatch):
    original=study.solve_localization
    def fail(*args,**kwargs):
        return replace(original(*args,**kwargs),converged=False)
    monkeypatch.setattr(study,"solve_localization",fail)
    cfg=study.StudyConfig(n_scenes=1,candidate_count=3,survivor_count=3,noise_levels_db=(0.,),num_workers=1)
    raw=study._worker_scene((0,cfg))[0]
    failed=[r for r in raw["methods"] if r["n_solves"]]
    assert all(r["fallback_used"] and not r["hit_best_known"] for r in failed)
    assert all(np.isfinite(r["error_m"]) for r in failed)


def test_multisource_nms_success_exercises_real_ml():
    cfg=MultiSourceConfig(candidate_selection="spatial_nms",sdu_iterations=1)
    scene=simulate_scene(cfg,np.random.default_rng(90700))
    est=estimate_multisource(scene.observed_rss_linear,scene.sensors,cfg,iterations=1,seed=91700)
    assert est.converged
    assert len(est.ml_objective_history)==1
    assert np.all(np.isfinite(est.positions))


def test_active_set_is_explicitly_labeled_equality_benchmark():
    result=constrained_crlb(np.eye(3),("x","y","b"),active=("b",))
    assert result.benchmark_kind == "local_equality_constrained"


def test_failed_ml_stops_sdu_without_propagating(monkeypatch):
    from src import multisource_sdu as ms
    cfg=MultiSourceConfig(n_sources=2,n_sensors=4,grid_points=25)
    calls=[]
    def sparse(*args,**kwargs):
        calls.append(1)
        return ms.SparseInitialization(np.array([[10.,10],[20.,20]]),np.ones(25),np.ones(25,dtype=bool),0.,25)
    def failed(*args,**kwargs):
        return ms.MultiSourceEstimate(np.array([[10.,10],[20.,20]]),np.ones(2)*2500,4,100.,False,1,2,np.zeros((2,2)),status=9,status_msg="iteration limit")
    monkeypatch.setattr(ms,"sparse_kmeans_initializer",sparse)
    monkeypatch.setattr(ms,"refine_ml_slsqp",failed)
    result=ms.estimate_multisource(np.ones(4),np.zeros((4,2)),cfg,iterations=7)
    assert len(calls)==1 and result.iterations==1 and not result.converged
    assert result.status==9
