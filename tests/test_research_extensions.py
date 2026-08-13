import numpy as np

from src.advanced_rssi import (GaussianPrior, RssiLikelihoodConfig,
                               fit_residual_mixture, rssi_nll_and_gradient,
                               solve_advanced_rssi)
from src.calibration import calibrate_rssi
from src.datasets import spatial_farthest_split
from src.geometry_design import generate_geometry_strata, geometry_strata, rssi_geometry_metrics
from src.initializers import (differential_evolution_profiled_starts,
                              hu_transformed_ls_initializer)
from src.propagation import rssi_mean


def finite_difference(fun, x, step=1e-6):
    out = np.empty_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x); d[i] = step
        out[i] = (fun(x+d)-fun(x-d))/(2*step)
    return out


def test_advanced_mixture_map_gradient():
    anchors = np.array([[-5,-4],[5,-4],[5,4],[-5,4],[0,7]], float)
    truth = np.array([1.,-.5,-44.,2.2])
    d = np.linalg.norm(anchors-truth[:2], axis=1)
    z = rssi_mean(d,truth[2],truth[3]) + np.array([.2,-.4,-8.,.1,.3])
    cfg = RssiLikelihoodConfig(sigma_db=np.arange(5)+2, mixture_weight=.2,
        nlos_bias_db=-9, nlos_sigma_db=5,
        p0_prior=GaussianPrior(-45,4), beta_prior=GaussianPrior(2.3,.5))
    value, grad = rssi_nll_and_gradient(truth,z,anchors,cfg)
    numeric = finite_difference(lambda x:rssi_nll_and_gradient(x,z,anchors,cfg)[0],truth)
    assert np.isfinite(value)
    np.testing.assert_allclose(grad,numeric,rtol=2e-5,atol=2e-5)


def test_censored_gradient_and_solver():
    anchors=np.array([[-8,-8],[8,-8],[8,8],[-8,8],[0,12]],float)
    theta=np.array([1.,2.,-43.,2.1])
    z=rssi_mean(np.linalg.norm(anchors-theta[:2],axis=1),theta[2],theta[3])
    threshold=float(z[2]+.2)
    z[2]=np.nan
    cfg=RssiLikelihoodConfig(sigma_db=2.,detection_threshold_dbm=threshold,
        p0_prior=GaussianPrior(-43,2),beta_prior=GaussianPrior(2.1,.3))
    _,g=rssi_nll_and_gradient(theta,z,anchors,cfg)
    num=finite_difference(lambda x:rssi_nll_and_gradient(x,z,anchors,cfg)[0],theta)
    np.testing.assert_allclose(g,num,rtol=3e-5,atol=3e-5)
    result=solve_advanced_rssi(z,anchors,cfg,[0,0],p0_fixed=-43,beta_fixed=2.1)
    assert result.converged and np.linalg.norm(result.position-theta[:2]) < 2


def test_calibration_recovers_anchor_effects():
    rng=np.random.default_rng(4)
    anchors=np.array([[-8,-8],[8,-8],[8,8],[-8,8]],float)
    pos=rng.uniform(-5,5,(300,2)); p0=-42.; beta=2.3
    offsets=np.array([-3.,-1.,1.,3.])
    d=np.linalg.norm(pos[:,None]-anchors[None,:],axis=2)
    z=rssi_mean(d,p0,beta)+offsets+rng.normal(0,.2,d.shape)
    fit=calibrate_rssi(z,pos,anchors)
    assert abs(fit.p0_dbm-p0)<.1 and abs(fit.beta-beta)<.02
    np.testing.assert_allclose(fit.anchor_offsets_db,offsets,atol=.1)


def test_spatial_split_has_no_position_leakage():
    pos=np.repeat(np.indices((5,6)).reshape(2,-1).T,2,axis=0)
    cal,test=spatial_farthest_split(pos,.3,7)
    assert not (set(map(tuple,pos[cal])) & set(map(tuple,pos[test])))


def test_hu_initializer_exact_and_geometry_strata():
    anchors=np.array([[-5,-5],[5,-5],[5,5],[-5,5]],float); p=np.array([1.,2.])
    z=rssi_mean(np.linalg.norm(anchors-p,axis=1),-40,2)
    np.testing.assert_allclose(hu_transformed_ls_initializer(z,anchors,-40,2),p,atol=1e-9)
    metrics=[rssi_geometry_metrics(np.array([0.,0.]), anchors*s,2,3) for s in (.5,1,3)]
    assert sorted(geometry_strata(metrics)) == ["easy","hard","medium"]
    generated=generate_geometry_strata(p,[-10,-10],[10,10],n_anchors=4,
                                        n_per_stratum=2,pool_size=18,seed=1)
    assert {key:len(value) for key,value in generated.items()} == {
        "easy":2,"medium":2,"hard":2}


def test_em_mixture_detects_negative_component():
    rng=np.random.default_rng(2)
    residual=np.r_[rng.normal(0,1,1500),rng.normal(-10,2,500)]
    w,bias,s0,s1=fit_residual_mixture(residual)
    assert .15<w<.35 and -11<bias<-9 and .7<s0<1.4 and 1.3<s1<2.8


def test_mode_aware_de_respects_budget_and_returns_three_positions():
    from src.geometry import GeoConfig
    from src.propagation import MeasurementConfig, RssiParams
    from src.solver import SolverConfig

    geo = GeoConfig(name="tiny", extent_e_m=20.0, extent_n_m=20.0)
    anchors = np.array([[-8., -8.], [8., -8.], [8., 8.], [-8., 8.], [0., 9.]])
    truth = np.array([1.0, -2.0])
    meas = MeasurementConfig(rssi=RssiParams(p0_dbm=-40.0, beta=2.2, sigma_db=2.0))
    z = rssi_mean(np.linalg.norm(anchors-truth, axis=1), meas.rssi.p0_dbm, meas.rssi.beta)
    cfg = SolverConfig(mode=2, geo=geo, p0_nominal_dbm=-40.0, beta_nominal=2.2)
    points, n_eval = differential_evolution_profiled_starts(
        z, anchors, cfg, meas, max_evals=50, n_starts=3, seed=12
    )
    assert points.shape == (3, 2)
    assert n_eval <= 50
    assert np.all(geo.contains(points))
