import numpy as np
import csv

from experiments.multisource_resolution import ideal_threshold, summarize_trajectory, trace_policy
from src.multisource import (MultiSourceConfig, estimate_multisource, sample_scene_latents,
                            scene_from_latents, spatial_nms_candidate_mask)


def test_threshold_closed_form_matches_direct_zero_padded_std():
    rng=np.random.default_rng(612)
    for k in (2,3,6):
        p=rng.uniform(2000,4000,size=(30,k))
        for n in (121,441):
            full=np.zeros((len(p),n))
            full[:,:k]=p
            expected=full.max(axis=1)-full.std(axis=1,ddof=1)
            np.testing.assert_allclose(ideal_threshold(p,n),expected,rtol=1e-14)
            retained=np.sum(p>=ideal_threshold(p,n)[:,None],axis=1)==k
            condition=p.max(axis=1)-p.min(axis=1)<=full.std(axis=1,ddof=1)
            np.testing.assert_equal(retained,condition)


def test_exact_recovery_counterexample_and_large_grid_limit():
    p=np.array([3800.,3000.,2200.])
    assert np.sum(p>=ideal_threshold(p,441))==1
    thresholds=[ideal_threshold(p,n) for n in (121,441,10000,1000000)]
    assert np.all(np.diff(thresholds)>0)
    assert 0<p.max()-thresholds[-1]<10


def test_nms_retains_ideal_separated_support_without_grid_dilution():
    side=21
    xx,yy=np.meshgrid(np.arange(side)*100.,np.arange(side)*100.)
    grid=np.column_stack([xx.ravel(),yy.ravel()])
    weights=np.zeros(len(grid))
    idx=np.array([0,220,440])
    weights[idx]=[3800,3000,2200]
    mask=spatial_nms_candidate_mask(weights,grid,3,pool_factor=2,min_separation_cells=1.)
    np.testing.assert_array_equal(np.flatnonzero(mask),idx)


def test_incumbent_uses_likelihood_not_error_and_retains_after_failure():
    cfg=MultiSourceConfig()
    trace=[dict(iteration=1,status='ok',objective=5.,rmse_m=10.,runtime_s=.1),
           dict(iteration=2,status='ok',objective=4.,rmse_m=100.,runtime_s=.1),
           dict(iteration=3,status='candidate_failure',runtime_s=.1)]
    rows={r['variant']:r for r in summarize_trajectory(trace,'nms',cfg)}
    assert rows['sdu_incumbent']['rmse_m']==100
    assert rows['sdu_incumbent']['retained_after_later_failure']
    assert not rows['sdu_last']['valid']
    assert rows['sr_ml']['ml_solves']==1 and rows['sdu_last']['ml_solves']==2


def test_resolution_trace_matches_existing_sdu_numerically():
    cfg=MultiSourceConfig(candidate_selection='spatial_nms')
    latents=sample_scene_latents(90,3,np.random.default_rng(2650907))
    scene=scene_from_latents(cfg,latents)
    trace=trace_policy(scene,cfg,2750907,iterations=2)
    first=estimate_multisource(scene.observed_rss_linear,scene.sensors,cfg,iterations=1,seed=2750907)
    np.testing.assert_allclose(trace[0]['positions'],first.positions,atol=1e-9)
    assert trace[0]['objective']==first.objective
    if trace[-1]['status']=='ok':
        last=estimate_multisource(scene.observed_rss_linear,scene.sensors,cfg,iterations=2,seed=2750907)
        np.testing.assert_allclose(trace[-1]['positions'],last.positions,atol=1e-9)


def test_legacy_sweep_csv_serializes_missing_numbers_as_empty(tmp_path):
    from experiments.multisource_paper_validation import _write_csv
    path=tmp_path/'records.csv'
    _write_csv(path,[dict(valid=False,rmse_m=float('nan'),objective=float('inf'))])
    with path.open() as f:
        row=next(csv.DictReader(f))
    assert row==dict(valid='False',rmse_m='',objective='')


def test_undefined_or_constant_trend_is_unknown_not_a_negative_finding():
    from experiments.multisource_paper_validation import _trend
    for values in ([float('nan')]*3,[1.]*3):
        rows=[dict(sweep='noise',method='sdu',value=i,ensemble_rrmse=v) for i,v in enumerate(values)]
        result=_trend(rows,'noise','increase')
        assert result['observed_direction_matches_expected'] is None
        assert np.isnan(result['spearman_rho'])
