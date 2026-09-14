from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from experiments.multisource_followup import conditions,make_scene,observations,run
from experiments.multisource_mechanisms import scaled_information
from src.multisource import fenton_wilkinson_terms,sample_scene_latents


def test_surrogate_is_exact_for_one_lognormal_contribution():
    sensors=np.array([[0.,0.],[300.,400.]])
    sources=np.array([[100.,100.]])
    powers=np.array([3000.]); z=np.array([[.2],[-1.3]])
    np.testing.assert_allclose(observations(sensors,sources,powers,8.,2.5,z,'sum'),
                               observations(sensors,sources,powers,8.,2.5,z,'surrogate'),rtol=1e-12)


def test_surrogate_log_moments_match_fitted_model():
    n=100000
    sensors=np.tile([[100.,100.]],(n,1))
    sources=np.array([[300.,400.],[800.,500.],[500.,700.]])
    powers=np.array([2000.,3000.,4000.])
    z=np.random.default_rng(91301).normal(size=(n,3))
    logy=np.log(observations(sensors,sources,powers,4.,2.5,z,'surrogate'))
    mu,var=fenton_wilkinson_terms(sensors[:1],sources,powers,4.,2.5)
    assert abs(logy.mean()-mu[0])<.01*np.sqrt(var[0])
    assert abs(logy.var()/var[0]-1)<.02


def test_factorial_pairing_bounds_and_exact_separation():
    latents=sample_scene_latents(90,3,np.random.default_rng(123))
    scenes={}
    for name,cfg,budget,dgp,control in conditions('controlled'):
        scene=make_scene(cfg,latents,dgp,control,987)
        separation,ratio,coverage=control
        assert np.isclose(pdist(scene.sources).min(),separation)
        assert np.isclose(scene.powers_mw.max()/scene.powers_mw.min(),ratio)
        assert np.all((scene.sources>=0)&(scene.sources<=2000))
        assert np.all((scene.powers_mw>=cfg.power_low_mw)&(scene.powers_mw<=cfg.power_high_mw))
        scenes[control]=scene
    for s in (100.,700.):
        for r in (1.,10.):
            a=scenes[s,r,'wide']; b=scenes[s,r,'corner']
            np.testing.assert_array_equal(a.sources,b.sources)
            np.testing.assert_array_equal(a.powers_mw,b.powers_mw)
            np.testing.assert_array_equal(a.sensors/4,b.sensors)
    for c in ('wide','corner'):
        np.testing.assert_array_equal(scenes[100.,1.,c].sources,scenes[100.,10.,c].sources)


def test_scaled_surrogate_fim_psd_and_step_stability():
    _,cfg,_,dgp,_=conditions('confirmation')[0]
    scene=make_scene(cfg,sample_scene_latents(90,3,np.random.default_rng(3)),dgp,None,5)
    args=(scene.sensors,scene.sources,scene.powers_mw,4.,2.5)
    f=scaled_information(*args)
    np.testing.assert_allclose(f,f.T,atol=1e-10)
    assert np.linalg.eigvalsh(f).min()>-1e-8
    np.testing.assert_allclose(f,scaled_information(*args,step=2e-5),rtol=1e-4,atol=.01)


def test_followup_refuses_nonempty_directory(tmp_path):
    (tmp_path/'keep').touch()
    with pytest.raises(ValueError,match='empty'):
        run('confirmation',tmp_path,smoke=True)


def test_approximation_pairing_preserves_truth_and_sensors():
    latents=sample_scene_latents(90,3,np.random.default_rng(5))
    for sigma in (2.,8.):
        design=[d for d in conditions('approximation') if d[1].shadow_sigma_db==sigma]
        a,b=[make_scene(d[1],latents,d[3],None,1) for d in design]
        for key in ('sensors','sources','powers_mw'):
            np.testing.assert_array_equal(asdict(a)[key],asdict(b)[key])
        assert not np.array_equal(a.observed_rss_linear,b.observed_rss_linear)
