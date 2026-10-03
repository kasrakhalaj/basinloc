"""Exploratory tail-case probes; never a deployable truth-informed estimator."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.multisource import (MultiSourceConfig, EvaluationBudgetExceeded,
    _run_sparse_recovery, localization_dictionary, regular_grid,
    spatial_nms_candidate_mask, refine_ml_slsqp)
from src.multisource_restarts import global_starts
from src.research import (snapshot_sources, write_json, json_safe, objective_tolerance)
from src.verification import require, compare_values, verify_input_hashes
from experiments.multisource_mechanisms import scene_features, scaled_information

PROTOCOL = ROOT / 'docs/RELIABILITY_DIAGNOSTIC_PROTOCOL_2026-10-03.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def independent_objective(scene, estimate, cfg):
    """Moment form, independently arranged from the production log-moment code."""
    p = np.asarray(estimate['positions']); powers = np.asarray(estimate['powers_mw'])
    d = np.maximum(cdist(scene['sensors'], p), 1.)
    a = powers * d**(-cfg.path_loss_exponent)
    v = (np.log(10)*estimate['shadow_sigma_db']/10)**2
    mean = a.sum(axis=1)*np.exp(v/2)
    variance = (a*a).sum(axis=1)*np.exp(v)*np.expm1(v)
    lv = np.maximum(np.log1p(variance/mean**2), 1e-12)
    lm = np.log(mean)-lv/2
    return float(np.sum(np.log(lv)+(np.log(scene['observed_rss_linear'])-lm)**2/lv))


def error_m(scene, estimate):
    """Exhaustive matching, independent of the production Hungarian assignment."""
    truth = np.asarray(scene['sources']); p = np.asarray(estimate['positions'])
    return float(np.sqrt(min(np.mean(np.sum((truth-p[list(order)])**2, axis=1))
                             for order in itertools.permutations(range(len(truth))))))


def parameter_bounds(cfg):
    lo = np.r_[np.zeros(2*cfg.n_sources), np.full(cfg.n_sources, cfg.power_low_mw),
               cfg.shadow_sigma_low_db]
    hi = np.r_[np.tile([cfg.roi_width_m, cfg.roi_height_m], cfg.n_sources),
               np.full(cfg.n_sources, cfg.power_high_mw), cfg.shadow_sigma_high_db]
    return lo, hi


def bound_hits(estimate, cfg):
    x = np.r_[np.asarray(estimate['positions']).ravel(), estimate['powers_mw'],
              estimate['shadow_sigma_db']]
    lo, hi = parameter_bounds(cfg)
    hits = (x-lo <= 1e-6*(hi-lo)) | (hi-x <= 1e-6*(hi-lo))
    k = cfg.n_sources
    return dict(position=bool(hits[:2*k].any()), power=bool(hits[2*k:3*k].any()),
                sigma=bool(hits[-1]), any=bool(hits.any()))


def verify_trace(path, scene, cfg, budget, attempts):
    """Explicit gates shared by the two new studies; no fitting during verification."""
    trace = path['trace']; accepted = []; lo, hi = parameter_bounds(cfg)
    require(path['budget'] == budget, 'budget declaration')
    require(path['evaluations'] == sum(t['evaluations'] for t in trace) <= budget,
            'objective accounting')
    require(path['attempted_solves'] == sum('start' in t for t in trace) <= attempts,
            'attempt accounting')
    for t in trace:
        require(t['status'] in ('ok', 'ml_failure', 'budget', 'candidate_failure'), 'trace status')
        require(type(t['evaluations']) is int and t['evaluations'] >= 0, 'evaluation count')
        if 'start' in t:
            s = t['start']; p = np.asarray(s['positions'])
            require(p.shape == (cfg.n_sources, 2), 'start shape')
            x = np.r_[p.ravel(), s['powers_mw'], s['sigma_db']]
            require(x.shape == lo.shape and np.isfinite(x).all()
                    and np.all(x >= lo-1e-6) and np.all(x <= hi+1e-6), 'start bounds')
            require(t['evaluations'] > 0, 'unaccounted solve')
        if t['status'] not in ('ok', 'ml_failure'):
            continue
        e = t['estimate']
        require(e['n_objective_evals'] == t['evaluations'], 'estimate accounting')
        require(e['converged'] == (t['status'] == 'ok'), 'acceptance mismatch')
        if t['status'] != 'ok':
            continue
        p = np.asarray(e['positions']); x = np.r_[p.ravel(), e['powers_mw'], e['shadow_sigma_db']]
        require(p.shape == (cfg.n_sources, 2) and x.shape == lo.shape
                and np.isfinite(x).all() and np.all(x >= lo-1e-6)
                and np.all(x <= hi+1e-6), 'accepted bounds')
        require(np.isclose(independent_objective(scene, e, cfg), e['objective'],
                           rtol=1e-9, atol=1e-8), 'independent objective mismatch')
        accepted.append(t)
    best = min(accepted, key=lambda t: t['estimate']['objective']) if accepted else None
    require(best == path['incumbent'], 'wrong incumbent')
    return best


def begin(out, cfg, **fields):
    require(not out.exists() or not any(out.iterdir()), 'output must be empty')
    out.mkdir(parents=True, exist_ok=True)
    (out/'protocol.md').write_bytes(PROTOCOL.read_bytes())
    meta = dict(status='running', config=asdict(cfg), protocol_sha256=digest(PROTOCOL),
                provenance=snapshot_sources(ROOT, out), **fields)
    write_json(out/'metadata.json', meta)
    return meta


def verify_provenance(out):
    meta = read(out/'metadata.json')
    require(meta['status'] == 'complete', 'incomplete study')
    require(digest(out/'protocol.md') == meta['protocol_sha256'], 'protocol changed')
    for name, expected in meta['provenance']['source_sha256'].items():
        path = (out/'source_snapshot'/name).resolve()
        require(path.is_relative_to((out/'source_snapshot').resolve())
                and path.is_file() and digest(path) == expected, 'source changed: '+name)
    # Verification must use the same experiment/statistics implementation as the run.
    for name in ('experiments/reliability_diagnosis.py', 'experiments/coverage_stress.py',
                 'src/research.py', 'experiments/multisource_mechanisms.py'):
        require(digest(ROOT/name) == meta['provenance']['source_sha256'][name],
                'run the archived verifier with its archived sources: '+name)
    return meta


def seal(out, **counts):
    files = sorted(out.glob('*.json')) + [out/'protocol.md']
    report = dict(status='verified', **counts,
                  input_sha256={p.name: digest(p) for p in files if p.name != 'verification.json'})
    write_json(out/'verification.json', report)
    return report


def probes(scene, cfg, positions, budget, *, oracle=False):
    trace = []; spent = 0
    for step, p in enumerate(positions):
        if spent >= budget:
            break
        start = dict(positions=p, powers_mw=np.asarray(scene['powers_mw']) if oracle else
                     np.full(cfg.n_sources, (cfg.power_low_mw+cfg.power_high_mw)/2),
                     sigma_db=cfg.shadow_sigma_db if oracle else
                     (cfg.shadow_sigma_low_db+cfg.shadow_sigma_high_db)/2)
        try:
            est = refine_ml_slsqp(scene['observed_rss_linear'], scene['sensors'],
                                 p, start['powers_mw'], start['sigma_db'], cfg,
                                 evaluation_budget=budget-spent)
        except EvaluationBudgetExceeded as exc:
            trace.append(dict(step=step, start=start, status='budget', evaluations=exc.evaluations))
            spent += exc.evaluations
            break
        spent += est.n_objective_evals
        trace.append(dict(step=step, start=start, status='ok' if est.converged else 'ml_failure',
                          evaluations=est.n_objective_evals, estimate=asdict(est)))
    accepted = [t for t in trace if t['status'] == 'ok']
    return dict(trace=trace, evaluations=spent, budget=budget, attempted_solves=len(trace),
                incumbent=min(accepted, key=lambda t: t['estimate']['objective']) if accepted else None)


def outcome(scene, record, cfg):
    if record is None:
        return None
    e = record['estimate']
    distances = cdist(scene['sensors'], e['positions'])
    return dict(objective=e['objective'], rmse_m=error_m(scene, e), bounds=bound_hits(e, cfg),
                minimum_sensor_distance_m=float(distances.min()),
                links_within_1mm_of_floor=int(np.sum(np.abs(distances-1.) <= .001)))


def diagnostic_row(raw, cfg):
    scene = raw['original']['scene']
    original = raw['original']['paths']['coverage_fallback']['incumbent']
    candidates = [r for r in (original, raw['global']['incumbent']) if r is not None]
    best = min(candidates, key=lambda r: r['estimate']['objective']) if candidates else None
    a, b = outcome(scene, original, cfg), outcome(scene, best, cfg)
    lower = a is not None and b is not None and b['objective'] < a['objective']-objective_tolerance(a['objective'])
    return dict(scene_id=raw['scene_id'], group=raw['group'], original=a, extended=b,
                oracle=outcome(scene, raw['oracle']['incumbent'], cfg),
                truth_objective=independent_objective(scene, dict(positions=scene['sources'],
                    powers_mw=scene['powers_mw'], shadow_sigma_db=cfg.shadow_sigma_db), cfg),
                lower_objective=lower,
                search_recoverable=bool(lower and b['rmse_m'] < a['rmse_m']-1.),
                lower_objective_without_better_error=bool(lower and b['rmse_m'] >= a['rmse_m']-1.))


def diagnosis_summary(rows):
    return {g: dict(n=len(rr), search_recoverable=sum(r['search_recoverable'] for r in rr),
                   lower_objective_without_better_error=sum(r['lower_objective_without_better_error'] for r in rr),
                   extended_over500=sum(r['extended'] is None or r['extended']['rmse_m'] > 500 for r in rr),
                   oracle_over500=sum(r['oracle'] is not None and r['oracle']['rmse_m'] > 500 for r in rr),
                   oracle_no_output=sum(r['oracle'] is None for r in rr))
            for g in ('tail', 'control') for rr in [[r for r in rows if r['group'] == g]]}


def select_cases(index):
    bad = [r['scene_id'] for r in index if r['bad']]
    good = [r['scene_id'] for r in index if not r['bad']]
    selected = np.random.default_rng(33003000).choice(good, min(28, len(good)), replace=False)
    return sorted(bad + selected.tolist())


def candidate_diagnostic(scene, cfg):
    grid = regular_grid(cfg)
    recovery = _run_sparse_recovery(np.asarray(scene['observed_rss_linear']),
        localization_dictionary(np.asarray(scene['sensors']), grid, cfg.path_loss_exponent), cfg)
    mask = spatial_nms_candidate_mask(recovery.weights, grid, cfg.n_sources,
        pool_factor=cfg.candidate_pool_factor, min_separation_cells=cfg.candidate_min_separation_cells)
    candidates = grid[mask]
    return dict(candidate_positions=candidates, candidate_count=int(mask.sum()),
                worst_source_to_candidate_m=float(cdist(scene['sources'], candidates).min(axis=1).max()) if len(candidates) else None)


def diagnose(folder, out):
    old_verification = read(folder/'verification.json')
    verify_input_hashes(folder, old_verification)
    cfg = MultiSourceConfig(**read(folder/'metadata.json')['config'])
    index = []
    for file in sorted(folder.glob('scene_*.json')):
        raw = read(file); row = next(r for r in raw['rows'] if r['method'] == 'coverage_fallback')
        index.append(dict(scene_id=raw['scene_id'], bad=not row['valid'] or row['large_error'],
                          input_sha256=digest(file)))
    ids = select_cases(index)
    meta = begin(out, cfg, study='diagnosis', scenes=len(ids), selected_ids=ids,
                 input_folder=str(folder.resolve()), input_verification_sha256=digest(folder/'verification.json'))
    write_json(out/'selection.json', index)
    (out/'input_verification.json').write_bytes((folder/'verification.json').read_bytes())
    rows = []
    for sid in ids:
        original_path = folder/f'scene_{sid:05d}.json'
        # Preserve the original bytes separately inside the case for hash verification.
        original_text = original_path.read_bytes().decode('utf-8')
        original = json.loads(original_text); scene = original['scene']
        eig = np.linalg.eigvalsh(scaled_information(np.asarray(scene['sensors']),
            np.asarray(scene['sources']), np.asarray(scene['powers_mw']), cfg.shadow_sigma_db, cfg.path_loss_exponent))
        raw = dict(scene_id=sid, group='tail' if next(r['bad'] for r in index if r['scene_id'] == sid) else 'control',
            original=original, original_text=original_text,
            geometry=scene_features(scene, cfg), information_eigenvalues=eig,
            **candidate_diagnostic(scene, cfg),
            global_search_seed=33004000+sid,
            oracle=probes(scene, cfg, [np.asarray(scene['sources'])], 5000, oracle=True))
        raw['global'] = probes(scene, cfg, global_starts(cfg, 33004000+sid, 32), 20000)
        raw['row'] = diagnostic_row(raw, cfg)
        rows.append(raw['row']); write_json(out/f'scene_{sid:05d}.json', raw)
        print(f"diagnosis: {len(rows)}/{len(ids)}", flush=True)
    write_json(out/'summary.json', diagnosis_summary(rows))
    meta['status'] = 'complete'; write_json(out/'metadata.json', meta)
    verify(out)


def verify(out):
    meta = verify_provenance(out); cfg = MultiSourceConfig(**meta['config'])
    require(meta['study'] == 'diagnosis', 'wrong study')
    index = read(out/'selection.json'); ids = select_cases(index)
    require(ids == meta['selected_ids'] and len(ids) == meta['scenes'], 'case selection')
    require(digest(out/'input_verification.json') == meta['input_verification_sha256'], 'input verification changed')
    old_hashes = read(out/'input_verification.json')['input_sha256']
    require({f"scene_{r['scene_id']:05d}.json" for r in index} ==
            {n for n in old_hashes if n.startswith('scene_') and n.endswith('.json')}, 'input scene coverage')
    require(len(index) == len({r['scene_id'] for r in index}), 'duplicate input scene')
    for item in index:
        require(item['input_sha256'] == old_hashes[f"scene_{item['scene_id']:05d}.json"], 'input binding')
    files = sorted(out.glob('scene_*.json'))
    require([int(p.stem.split('_')[1]) for p in files] == ids, 'raw case set')
    rows = []
    for file in files:
        raw = read(file); sid = raw['scene_id']; item = next(r for r in index if r['scene_id'] == sid)
        require(sha256(raw['original_text'].encode('utf-8')).hexdigest()
                == item['input_sha256'], 'original raw data changed')
        compare_values(raw['original'], json.loads(raw['original_text']))
        scene = raw['original']['scene']
        row = next(r for r in raw['original']['rows'] if r['method'] == 'coverage_fallback')
        require(item['bad'] == (not row['valid'] or row['large_error']), 'incorrect case group')
        require(raw['group'] == ('tail' if item['bad'] else 'control'), 'group label')
        for key, budget, attempts in (('global', 20000, 32), ('oracle', 5000, 1)):
            verify_trace(raw[key], scene, cfg, budget, attempts)
            starts = global_starts(cfg, 33004000+sid, 32) if key == 'global' else [scene['sources']]
            for t, start in zip(raw[key]['trace'], starts):
                compare_values(t['start']['positions'], json_safe(start))
                expected_power = scene['powers_mw'] if key == 'oracle' else [3000.]*cfg.n_sources
                compare_values(t['start']['powers_mw'], expected_power)
                require(t['start']['sigma_db'] == (cfg.shadow_sigma_db if key == 'oracle' else 7.), 'sigma start')
        verify_trace(raw['original']['paths']['coverage_fallback'], scene, cfg, 5000, 7)
        for key, value in candidate_diagnostic(scene, cfg).items():
            compare_values(raw[key], json_safe(value))
        compare_values(raw['geometry'], scene_features(scene, cfg))
        eig = np.linalg.eigvalsh(scaled_information(np.asarray(scene['sensors']), np.asarray(scene['sources']),
            np.asarray(scene['powers_mw']), cfg.shadow_sigma_db, cfg.path_loss_exponent))
        compare_values(raw['information_eigenvalues'], eig.tolist())
        expected = diagnostic_row(raw, cfg); compare_values(raw['row'], expected); rows.append(expected)
    compare_values(read(out/'summary.json'), diagnosis_summary(rows))
    return seal(out, scenes=len(ids), checks='Input/source/protocol hashes; selected raw-case binding; starts; budgets; bounds; independent likelihood and exhaustive matching; information spectrum; summary reconstruction')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=ROOT/'results/coverage_fallback_2026-09-27/confirmation')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    if args.verify:
        print(json.dumps(verify(args.out), indent=2))
    else:
        diagnose(args.input, args.out)
