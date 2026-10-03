"""Frozen two-policy, paired full-coverage/corner-coverage synthetic stress test."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.multisource import MultiSourceConfig, sample_scene_latents, scene_from_latents
from src.multisource_restarts import restart_policy
from src.research import write_json, json_safe, paired_rmse_bootstrap
from src.verification import require, compare_values
from experiments.budgeted_multisource import policy, evaluate
from experiments.reliability_diagnosis import (read, begin, seal, verify_provenance,
    verify_trace, bound_hits, error_m)

METHODS = ('multistart', 'coverage_fallback')
GEOMETRIES = ('full', 'corner')
SAMPLES = {'full': (300, 33010000), 'smoke': (2, 33020000)}


def paired_scenes(cfg, seed):
    latent = sample_scene_latents(cfg.n_sensors, cfg.n_sources, np.random.default_rng(seed))
    base = scene_from_latents(cfg, latent)
    scenes = {}
    for name, fraction in (('full', 1.), ('corner', .25)):
        sensors = base.sensors*fraction
        distance = np.maximum(np.linalg.norm(sensors[:, None]-base.sources[None, :], axis=2), 1.)
        amplitude = base.powers_mw*distance**(-cfg.path_loss_exponent)
        observed = np.sum(amplitude*np.exp(np.log(10)/10*cfg.shadow_sigma_db*latent.shadow_standard_normal), axis=1)
        scenes[name] = dict(sensors=sensors, sources=base.sources, powers_mw=base.powers_mw,
                            observed_rss_linear=observed)
    return scenes


def row_for(sid, geometry, scene, path, cfg):
    row = evaluate(path, np.asarray(scene['sources']), cfg)[0]
    return dict(scene_id=sid, geometry=geometry, **row,
                bound_hits=bound_hits(path['incumbent']['estimate'], cfg) if row['valid'] else None)


def paired_mean_ci(delta):
    delta = np.asarray(delta, dtype=float)
    require(delta.ndim == 1 and len(delta) > 0 and np.isfinite(delta).all(), 'invalid paired effects')
    rng = np.random.default_rng(3304)
    draws = [float(np.mean(delta[rng.integers(0, len(delta), len(delta))])) for _ in range(4000)]
    return dict(n_pairs=len(delta), difference=float(delta.mean()),
                ci_low=float(np.percentile(draws, 2.5)) if len(delta) > 1 else None,
                ci_high=float(np.percentile(draws, 97.5)) if len(delta) > 1 else None,
                bootstrap_unit='latent scene', bootstrap_replicates=4000)


def summarize(rows):
    ids = sorted({r['scene_id'] for r in rows})
    by = {(r['scene_id'], r['geometry'], r['method']): r for r in rows}
    require(len(by) == len(rows) == 4*len(ids), 'missing/duplicate paired rows')
    summary = []; effects = {}; deltas = {}
    for g in GEOMETRIES:
        for method in METHODS:
            rr = [by[sid, g, method] for sid in ids]
            good = [r for r in rr if r['valid']]
            errors = np.array([r['rmse_m'] for r in good])
            summary.append(dict(geometry=g, method=method, n=len(rr), returned=len(good),
                failed_or_over500=sum(not r['valid'] or r['large_error'] for r in rr),
                failed_or_over500_rate=float(np.mean([not r['valid'] or r['large_error'] for r in rr])),
                conditional_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                median_m=float(np.median(errors)) if len(errors) else None,
                p90_m=float(np.percentile(errors, 90)) if len(errors) else None,
                p99_m=float(np.percentile(errors, 99)) if len(errors) else None,
                max_error_m=float(errors.max()) if len(errors) else None,
                boundary_hit_rate_returned=float(np.mean([r['bound_hits']['any'] for r in good])) if good else None,
                mean_objective_evaluations=float(np.mean([r['evaluations'] for r in rr])),
                mean_runtime_s=float(np.mean([r['runtime_s'] for r in rr])),
                budget_stops=sum(r['budget_stop'] for r in rr)))
        pairs = [(by[sid, g, 'coverage_fallback'], by[sid, g, 'multistart']) for sid in ids]
        deltas[g] = np.array([int(not a['valid'] or a['large_error'])-
                              int(not b['valid'] or b['large_error']) for a, b in pairs])
        common = [(a, b) for a, b in pairs if a['valid'] and b['valid']]
        effects[g] = dict(primary=g == 'corner', failed_or_over500=paired_mean_ci(deltas[g]),
            no_output=paired_mean_ci([int(not a['valid'])-int(not b['valid']) for a, b in pairs]),
            common_output_rmse=paired_rmse_bootstrap([a['rmse_m'] for a, b in common],
                [b['rmse_m'] for a, b in common], seed=3304, n_boot=4000) if common else None,
            bad_removed=int(np.sum(deltas[g] == -1)), bad_introduced=int(np.sum(deltas[g] == 1)))
    effects['corner_minus_full_effect'] = paired_mean_ci(deltas['corner']-deltas['full'])
    return dict(summary=summary, effects=effects)


def run(out, phase):
    count, seed = SAMPLES[phase]
    cfg = MultiSourceConfig(candidate_selection='spatial_nms', candidate_min_separation_cells=0.)
    meta = begin(out, cfg, study='coverage_stress', phase=phase, scenes=count, seed=seed,
                 budget=5000, max_attempts=7, methods=METHODS, geometries=GEOMETRIES)
    rows = []
    for sid in range(count):
        scenes = paired_scenes(cfg, seed+17*sid)
        paths = {g: {} for g in GEOMETRIES}
        runs = [(g, m) for g in GEOMETRIES for m in METHODS]
        order = np.random.default_rng(seed+300000+sid).permutation(4)
        for idx in order:
            g, method = runs[idx]; scene = scenes[g]
            runner = policy if method == 'multistart' else restart_policy
            paths[g][method] = runner(scene['observed_rss_linear'], scene['sensors'], cfg,
                                     seed+100000+sid, 5000, method)
        rr = [row_for(sid, g, scenes[g], paths[g][m], cfg) for g in GEOMETRIES for m in METHODS]
        rows.extend(rr)
        write_json(out/f'scene_{sid:05d}.json', dict(scene_id=sid, scenes=scenes, paths=paths,
                    run_order=[runs[i] for i in order], rows=rr))
        if (sid+1) % max(1, count//20) == 0:
            print(f'coverage {phase}: {sid+1}/{count} paired scenes', flush=True)
    write_json(out/'summary.json', summarize(rows))
    meta['status'] = 'complete'; write_json(out/'metadata.json', meta)
    verify(out)


def verify(out):
    meta = verify_provenance(out); cfg = MultiSourceConfig(**meta['config'])
    require(meta['study'] == 'coverage_stress', 'wrong study')
    require((meta['scenes'], meta['seed']) == SAMPLES[meta['phase']], 'unregistered sample')
    require(meta['methods'] == list(METHODS) and meta['geometries'] == list(GEOMETRIES), 'study design')
    expected_cfg = MultiSourceConfig(candidate_selection='spatial_nms', candidate_min_separation_cells=0.)
    compare_values(meta['config'], asdict(expected_cfg))
    files = sorted(out.glob('scene_*.json')); require(len(files) == meta['scenes'], 'scene count')
    rows = []
    for sid, file in enumerate(files):
        raw = read(file); require(raw['scene_id'] == sid, 'scene IDs')
        require(set(raw['scenes']) == set(GEOMETRIES) == set(raw['paths']), 'geometry set')
        compare_values(raw['scenes'], json_safe(paired_scenes(cfg, meta['seed']+17*sid)))
        latent = sample_scene_latents(cfg.n_sensors, cfg.n_sources, np.random.default_rng(meta['seed']+17*sid))
        runs = [(g, m) for g in GEOMETRIES for m in METHODS]
        order = np.random.default_rng(meta['seed']+300000+sid).permutation(4)
        compare_values(raw['run_order'], [list(runs[i]) for i in order])
        expected_rows = []
        for g in GEOMETRIES:
            scene = raw['scenes'][g]
            require(set(raw['paths'][g]) == set(METHODS), 'method set')
            # Independently replay lognormal measurement draws using powers of ten.
            d = np.maximum(np.linalg.norm(np.asarray(scene['sensors'])[:, None]-
                           np.asarray(scene['sources'])[None, :], axis=2), 1.)
            y = (np.asarray(scene['powers_mw'])*d**(-cfg.path_loss_exponent)*
                 10**(cfg.shadow_sigma_db*latent.shadow_standard_normal/10)).sum(axis=1)
            require(np.allclose(scene['observed_rss_linear'], y, rtol=1e-12, atol=1e-15), 'measurement replay')
            for m in METHODS:
                path = raw['paths'][g][m]; require(path['strategy'] == m, 'method mislabeled')
                best = verify_trace(path, scene, cfg, 5000, 7)
                row = row_for(sid, g, scene, path, cfg)
                if best is not None:
                    require(np.isclose(row['rmse_m'], error_m(scene, best['estimate']),
                                       rtol=1e-12, atol=1e-9), 'independent assignment mismatch')
                expected_rows.append(row)
        compare_values(raw['rows'], expected_rows); rows.extend(expected_rows)
    compare_values(read(out/'summary.json'), summarize(rows))
    return seal(out, scenes=len(files), method_records=len(rows),
                checks='Source/protocol hashes; scene pairing and independent measurement replay; randomized order; all budgets, bounds and accepted likelihoods; independent assignment; rows, summaries and all paired CIs recomputed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--phase', choices=SAMPLES, default='smoke')
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    if args.verify:
        print(json.dumps(verify(args.out), indent=2))
    else:
        run(args.out, args.phase)
