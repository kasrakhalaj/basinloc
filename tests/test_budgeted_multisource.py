import numpy as np
import pytest

from src import multisource as ms
from src import multisource_likelihood as ml
from experiments.budgeted_multisource import policy, evaluate, run


def fixture_scene():
    cfg=ms.MultiSourceConfig(candidate_selection='spatial_nms',candidate_min_separation_cells=0.)
    latents=ms.sample_scene_latents(90,3,np.random.default_rng(2650907))
    return cfg,ms.scene_from_latents(cfg,latents)


def test_objective_counter_and_high_cap_preserve_refinement(monkeypatch):
    cfg,scene=fixture_scene()
    init=ms.sparse_kmeans_initializer(scene.observed_rss_linear,scene.sensors,ms.regular_grid(cfg),cfg,1)
    original=ms.fenton_wilkinson_objective
    calls=[]
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(ml,'fenton_wilkinson_objective',counted)
    args=(scene.observed_rss_linear,scene.sensors,init.centers,np.full(3,3000.),7.,cfg)
    first=ms.refine_ml_slsqp(*args)
    assert first.n_objective_evals==len(calls)>0
    calls.clear()
    second=ms.refine_ml_slsqp(*args,evaluation_budget=100000)
    assert second.n_objective_evals==len(calls)==first.n_objective_evals
    np.testing.assert_array_equal(first.positions,second.positions)
    assert first.objective==second.objective


def test_hard_cap_counts_probes_and_never_overruns(monkeypatch):
    cfg,scene=fixture_scene()
    original=ms.fenton_wilkinson_objective
    calls=[]
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(ml,'fenton_wilkinson_objective',counted)
    with pytest.raises(ms.EvaluationBudgetExceeded) as caught:
        ms.refine_ml_slsqp(scene.observed_rss_linear,scene.sensors,scene.sources+10,np.full(3,3000.),7.,cfg,evaluation_budget=3)
    assert caught.value.evaluations==len(calls)==3


def test_policy_paths_share_first_start_and_enforce_total_cap():
    cfg,scene=fixture_scene()
    paths=[policy(scene.observed_rss_linear,scene.sensors,cfg,123,1000,s) for s in ('single','multistart','sdu')]
    first=paths[0]['trace'][0]['start']
    for p in paths:
        assert p['evaluations']==sum(r['evaluations'] for r in p['trace'])<=1000
        np.testing.assert_array_equal(p['trace'][0]['start']['positions'],first['positions'])
        if p['incumbent'] is not None:
            assert p['incumbent']['estimate']['objective']==min(r['estimate']['objective'] for r in p['trace'] if r['status']=='ok')


def test_budget_interruption_is_not_an_accepted_estimate():
    cfg,scene=fixture_scene()
    p=policy(scene.observed_rss_linear,scene.sensors,cfg,123,1,'sdu')
    assert p['stop']=='budget' and p['evaluations']==1
    assert p['incumbent'] is None and p['last'] is None
    assert all(not r['valid'] and r['budget_stop'] for r in evaluate(p,scene.sources,cfg))


def test_validation_protocol_cannot_be_silently_changed(tmp_path):
    with pytest.raises(ValueError,match='validation protocol'):
        run(tmp_path/'validation',scenes=2,phase='validation')
    assert not (tmp_path/'validation').exists()


def test_incumbent_survives_budget_interruption_after_completed_solve(monkeypatch):
    from experiments import budgeted_multisource as experiment
    cfg,scene=fixture_scene()
    original=experiment.refine_ml_slsqp
    count=0
    def capped(*args,**kwargs):
        nonlocal count
        count+=1
        if count==2:
            raise ms.EvaluationBudgetExceeded(kwargs['evaluation_budget'])
        return original(*args,**kwargs)
    monkeypatch.setattr(experiment,'refine_ml_slsqp',capped)
    p=policy(scene.observed_rss_linear,scene.sensors,cfg,123,100000,'sdu')
    assert p['stop']=='budget' and p['evaluations']==100000
    assert p['incumbent']['step']==0 and p['last']['step']==0
    assert all(r['valid'] and r['budget_stop'] for r in evaluate(p,scene.sources,cfg))
