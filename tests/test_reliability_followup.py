"""Checks for the frozen diagnostic/stress harness, not changes to estimation."""
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from experiments.coverage_stress import paired_scenes, paired_mean_ci, run, verify
from experiments.reliability_diagnosis import (MultiSourceConfig, independent_objective,
    error_m, probes, verify_trace, select_cases, read, bound_hits)
from src.multisource import fenton_wilkinson_objective
from src.research import json_safe, write_json
from src.verification import verify_input_hashes


def test_geometry_intervention_preserves_sources_and_link_draws():
    cfg = MultiSourceConfig()
    scenes = paired_scenes(cfg, 551)
    a, b = scenes['full'], scenes['corner']
    np.testing.assert_array_equal(a['sources'], b['sources'])
    np.testing.assert_array_equal(a['powers_mw'], b['powers_mw'])
    np.testing.assert_array_equal(a['sensors']/4, b['sensors'])
    assert not np.allclose(a['observed_rss_linear'], b['observed_rss_linear'])


def test_independent_likelihood_matching_and_bounds():
    cfg = MultiSourceConfig()
    scene = paired_scenes(cfg, 553)['full']
    e = dict(positions=scene['sources'], powers_mw=scene['powers_mw'], shadow_sigma_db=4.)
    theta = np.r_[scene['sources'].ravel(), scene['powers_mw'], 4.]
    assert independent_objective(scene, e, cfg) == pytest.approx(
        fenton_wilkinson_objective(theta, scene['observed_rss_linear'], scene['sensors'], cfg), abs=1e-9)
    assert error_m(scene, dict(e, positions=scene['sources'][[2, 0, 1]])) == 0
    assert not bound_hits(e, cfg)['any']
    e['powers_mw'] = [2000., 3000., 4000.]
    assert bound_hits(e, cfg)['power']


def test_probe_exhaustion_is_counted_not_accepted():
    cfg = MultiSourceConfig()
    scene = paired_scenes(cfg, 554)['full']
    path = json_safe(probes(scene, cfg, [scene['sources']], 1))
    assert path['evaluations'] == 1 and path['incumbent'] is None
    assert verify_trace(path, scene, cfg, 1, 1) is None
    path['evaluations'] = 0
    with pytest.raises(ValueError, match='accounting'):
        verify_trace(path, scene, cfg, 1, 1)


def test_selection_contains_all_tails_and_reproducible_controls():
    index = [dict(scene_id=i, bad=i < 7) for i in range(500)]
    ids = select_cases(index)
    assert len(ids) == 35 and set(range(7)) <= set(ids)
    assert ids == select_cases(index)


def test_paired_bootstrap_sign_and_perfect_pair_cancellation():
    assert paired_mean_ci([0, 0, 0])['ci_high'] == 0
    result = paired_mean_ci([-1, -1, -1])
    assert result['difference'] == result['ci_low'] == result['ci_high'] == -1
    with pytest.raises(ValueError):
        paired_mean_ci([])


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp('coverage-stress')
    run(out, 'smoke')
    return out


def test_stress_verifier_recomputes_cis_and_rejects_corruption(smoke):
    report = read(smoke/'verification.json')
    verify_input_hashes(smoke, report)
    path = smoke/'summary.json'; original = path.read_bytes()
    wrong = deepcopy(read(path))
    wrong['effects']['corner']['failed_or_over500']['ci_low'] += .1
    try:
        write_json(path, wrong)
        with pytest.raises(ValueError):
            verify(smoke)
        with pytest.raises(ValueError, match='hash mismatch'):
            verify_input_hashes(smoke, report)
    finally:
        path.write_bytes(original)


def test_stress_verifier_rejects_unpaired_measurement(smoke):
    path = smoke/'scene_00000.json'; original = path.read_bytes()
    wrong = read(path)
    wrong['scenes']['corner']['observed_rss_linear'][0] *= 2
    try:
        write_json(path, wrong)
        with pytest.raises(ValueError):
            verify(smoke)
    finally:
        path.write_bytes(original)


def test_stress_verifier_rejects_changed_incumbent(smoke):
    path = smoke/'scene_00000.json'; original = path.read_bytes()
    wrong = read(path)
    wrong['paths']['full']['coverage_fallback']['incumbent']['estimate']['objective'] += 1
    try:
        write_json(path, wrong)
        with pytest.raises(ValueError, match='incumbent'):
            verify(smoke)
    finally:
        path.write_bytes(original)
