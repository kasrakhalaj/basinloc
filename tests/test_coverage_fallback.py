from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src import multisource as ms
from src import multisource_restarts as restart
from experiments.budgeted_multisource import policy
from experiments.coverage_fallback_study import check_start, run, verify


def test_start_bounds_allow_roundoff_but_reject_real_violations():
    # Development scene 97: a weighted center lies one ulp above the ROI edge.
    start = np.array([[1600., 1700.], [800., 203.4], [1001.6, 2000.0000000000002]])
    check_start(start, (3, 2), [2000., 2000.])
    for invalid in (2000.001, -0.001, np.nan):
        start[-1, -1] = invalid
        with pytest.raises(ValueError, match="invalid start"):
            check_start(start, (3, 2), [2000., 2000.])


def setup_fake(monkeypatch, *, failed_initial=False):
    cfg=ms.MultiSourceConfig(candidate_selection="spatial_nms",candidate_min_separation_cells=0.)
    grid=ms.regular_grid(cfg);mask=np.zeros(len(grid),bool);mask[:6]=True
    def initialize(*args):
        if failed_initial:
            raise ms.SparseCandidateError(1.,1,1,3)
        return SimpleNamespace(centers=grid[:3].copy(),mask=mask)
    monkeypatch.setattr(restart,"sparse_kmeans_initializer",initialize)
    calls=[]
    def solve(observed,sensors,positions,powers,sigma,cfg,*,evaluation_budget):
        calls.append(positions.copy())
        if evaluation_budget<10:raise ms.EvaluationBudgetExceeded(evaluation_budget)
        return ms.MultiSourceEstimate(positions=positions.copy(),powers_mw=powers.copy(),
            shadow_sigma_db=sigma,objective=100.-len(calls),converged=True,iterations=1,
            sparse_support_size=0,sparse_centers=positions.copy(),n_objective_evals=10)
    monkeypatch.setattr(restart,"refine_ml_slsqp",solve)
    return cfg,np.ones(4),np.array([[0,0],[100,0],[0,100],[100,100]]),calls


def test_global_samples_cover_rectangle_and_are_reproducible():
    cfg=ms.MultiSourceConfig(roi_width_m=1400,roi_height_m=800)
    first=restart.global_starts(cfg,12,7)
    np.testing.assert_array_equal(first,restart.global_starts(cfg,12,7))
    unit=first/np.array([1400,800])
    assert unit.shape==(7,3,2) and np.all((unit>=0)&(unit<1))
    # Each coordinate occupies every Latin-hypercube stratum once.
    np.testing.assert_array_equal(np.sort(np.floor(unit.reshape(7,6)*7),axis=0),np.tile(np.arange(7)[:,None],(1,6)))


@pytest.mark.parametrize("variant",restart.VARIANTS)
def test_candidate_failure_is_explicit_and_fallback_is_opt_in(monkeypatch,variant):
    cfg,obs,sensors,calls=setup_fake(monkeypatch,failed_initial=True)
    path=restart.restart_policy(obs,sensors,cfg,123,5000,variant)
    assert path["trace"][0]["status"]=="candidate_failure"
    assert path["initial_candidate_failure"]
    if variant=="coverage_only":
        assert not calls and path["incumbent"] is None and not path["fallback_used"]
    else:
        assert len(calls)==7 and path["fallback_used"]
        assert all(t["start"]["kind"]=="global_fallback" for t in path["trace"][1:])
        assert path["incumbent"]["estimate"]["objective"]==93.


def test_coverage_replaces_only_declared_pool_starts(monkeypatch):
    cfg,obs,sensors,calls=setup_fake(monkeypatch)
    base=restart.restart_policy(obs,sensors,cfg,123,5000,"fallback_only")
    broad=restart.restart_policy(obs,sensors,cfg,123,5000,"coverage_only")
    for step in (0,1,3,5):
        np.testing.assert_array_equal(base["trace"][step]["start"]["positions"],broad["trace"][step]["start"]["positions"])
    for step in (2,4,6):
        assert broad["trace"][step]["start"]["kind"]=="global_coverage"
        assert not np.array_equal(base["trace"][step]["start"]["positions"],broad["trace"][step]["start"]["positions"])


def test_incumbent_survives_rejection_and_budget_interruption(monkeypatch):
    cfg,obs,sensors,calls=setup_fake(monkeypatch)
    original=restart.refine_ml_slsqp
    def reject_second(*args,**kwargs):
        est=original(*args,**kwargs)
        return replace(est,converged=False,objective=-1000.) if len(calls)==2 else est
    monkeypatch.setattr(restart,"refine_ml_slsqp",reject_second)
    path=restart.restart_policy(obs,sensors,cfg,123,25,"coverage_fallback")
    assert path["evaluations"]==25 and path["stop"]=="budget"
    assert [r["status"] for r in path["trace"]]==["ok","ml_failure","budget"]
    assert path["incumbent"]["step"]==0 and path["incumbent"]["estimate"]["objective"]==99.


def test_fallback_only_matches_real_legacy_baseline_on_success():
    cfg=ms.MultiSourceConfig(candidate_selection="spatial_nms",candidate_min_separation_cells=0.)
    scene=ms.scene_from_latents(cfg,ms.sample_scene_latents(90,3,np.random.default_rng(2650907)))
    args=(scene.observed_rss_linear,scene.sensors,cfg,123,5000)
    legacy=policy(*args,"multistart");new=restart.restart_policy(*args,"fallback_only")
    assert legacy["incumbent"] is not None
    assert legacy["evaluations"]==new["evaluations"]
    for a,b in zip(legacy["trace"],new["trace"]):
        np.testing.assert_array_equal(a["start"]["positions"],b["start"]["positions"])
        assert a["status"]==b["status"]
    np.testing.assert_array_equal(legacy["incumbent"]["estimate"]["positions"],new["incumbent"]["estimate"]["positions"])


def test_smoke_verification_rejects_modified_raw_data(tmp_path):
    import json
    out=tmp_path/"smoke"
    run(out,"smoke")
    assert verify(out)["method_records"]==8
    raw_path=out/"scene_00000.json"
    raw=json.loads(raw_path.read_text());raw["scene"]["sources"][0][0]+=50
    raw_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match="raw evaluation mismatch"):
        verify(out)
    with pytest.raises(ValueError,match="new or empty"):
        run(out,"smoke")
