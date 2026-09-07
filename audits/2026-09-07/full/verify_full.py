"""Reconstruct full-run numerical claims from saved raw records, without refitting."""
from pathlib import Path
import csv
import hashlib
import json
import runpy
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.research import paired_rmse_bootstrap, write_json

BASE=ROOT/'results/full_2026-09-07'
HERE=Path(__file__).resolve().parent


def csv_rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def snapshot_check(folder,meta):
    for name,digest in meta['provenance']['source_sha256'].items():
        assert hashlib.sha256((folder/'source_snapshot'/name).read_bytes()).hexdigest()==digest


def fixed_check(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    snapshot_check(folder,meta)
    table=csv_rows(folder/'summary.csv')
    diagnostics=[]
    solves=0
    for file in sorted(folder.glob('scene_*_sigma_*.json')):
        raw=json.loads(file.read_text())
        sid=int(file.stem.split('_')[1]); sigma=float(file.stem.split('_')[-1])
        truth=np.asarray(raw['truth'])
        for method,rr in raw['results'].items():
            estimates=np.asarray([r['position'] for r in rr])
            delta=estimates-truth
            mse=np.mean(np.sum(delta**2,axis=1))
            bias=delta.mean(axis=0)
            trace=np.sum(np.var(estimates,axis=0,ddof=0))
            row=next(r for r in table if r['method']==method and float(r['sigma_db'])==sigma)
            np.testing.assert_allclose([mse,trace,np.linalg.norm(bias)],
                [float(row[k]) for k in ('mse_m2','trace_covariance_m2','bias_norm_m')],rtol=1e-11)
            assert np.isclose(mse,trace+bias@bias,rtol=1e-12)
            assert len(rr)==meta['config']['trials']
            solves+=sum(len(r['solves']) for r in rr)
            # Resample noise realizations within one geometry, never across truths.
            rng=np.random.default_rng(43100+sid)
            idx=rng.integers(0,len(rr),size=(4000,len(rr)))
            means=delta[idx].mean(axis=1)
            rmses=np.sqrt(np.mean(np.sum(delta[idx]**2,axis=2),axis=1))
            benchmark=float(row['regular_crlb_m'])
            diagnostics.append(dict(run=folder.name,**row,bias_e_m=bias[0],bias_n_m=bias[1],
                bias_e_ci_low=np.percentile(means[:,0],2.5),bias_e_ci_high=np.percentile(means[:,0],97.5),
                bias_n_ci_low=np.percentile(means[:,1],2.5),bias_n_ci_high=np.percentile(means[:,1],97.5),
                ratio_ci_low=np.percentile(rmses,2.5)/benchmark,ratio_ci_high=np.percentile(rmses,97.5)/benchmark))
    assert len(diagnostics)==len(table)==8
    return dict(actual_solves=solves,summary_rows=len(table),raw_decomposition_verified=True),diagnostics


def multisource_check(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    assert meta['status']=='complete'
    snapshot_check(folder,meta)
    records=csv_rows(folder/'records.csv')
    summary=csv_rows(folder/'summary.csv')
    count=0; objective_max_diff=0.; actual_solves=0
    for file in sorted(folder.glob('scene_*.json')):
        raw=json.loads(file.read_text()); scene=raw['scene']
        truth=np.asarray(scene['sources']); sensors=np.asarray(scene['sensors'])
        for policy,trace in raw['traces'].items():
            accepted=[]
            for point in trace:
                if 'objective' not in point:
                    continue
                actual_solves+=1
                if point['status']!='ok':
                    continue
                accepted.append(point)
                pos=np.asarray(point['positions'])
                cost=np.sum((truth[:,None,:]-pos[None,:,:])**2,axis=2)
                i,j=linear_sum_assignment(cost)
                assert np.isclose(np.sqrt(cost[i,j].mean()),point['rmse_m'],rtol=1e-12)
                assert np.all(pos>=-1e-6) and np.all(pos<=2000+1e-6)
                # Independent lognormal-moment reconstruction of the F-W NLL.
                d=np.maximum(np.linalg.norm(sensors[:,None,:]-pos[None,:,:],axis=2),1.)
                base=np.asarray(point['powers_mw'])[None,:]*d**(-meta['config']['path_loss_exponent'])
                v=(np.log(10)*point['sigma_db']/10)**2
                mean=np.sum(base,axis=1)*np.exp(v/2)
                variance=np.sum(base**2,axis=1)*np.exp(v)*np.expm1(v)
                logvar=np.maximum(np.log1p(variance/mean**2),1e-12)
                logmean=np.log(mean)-logvar/2
                expected=np.sum(np.log(logvar)+(np.log(scene['observed_rss_linear'])-logmean)**2/logvar)
                objective_max_diff=max(objective_max_diff,abs(expected-point['objective']))
                assert np.isclose(expected,point['objective'],rtol=1e-9,atol=1e-8)
            incumbent=next(r for r in raw['rows'] if r['policy']==policy and r['variant']=='sdu_incumbent')
            assert incumbent['valid']==bool(accepted)
            if accepted:
                best=min(accepted,key=lambda r:r['objective'])
                assert incumbent['objective']==best['objective'] and incumbent['rmse_m']==best['rmse_m']
        count+=1
    assert count==meta['scenes'] and len(records)==9*count
    assert actual_solves==meta['actual_ml_solves']
    for row in summary:
        rr=[r for r in records if r['method']==row['method']]
        good=[float(r['rmse_m']) for r in rr if r['valid']=='True']
        assert len(good)==int(row['valid'])
        assert np.isclose(1-len(good)/len(rr),float(row['failure_rate']))
        if good:
            assert np.isclose(np.sqrt(np.mean(np.square(good))),float(row['conditional_ensemble_rmse_m']))
    return dict(scenes=count,records=len(records),actual_ml_solves=actual_solves,
                max_independent_objective_difference=objective_max_diff,source_hashes_verified=True)


def main():
    previous=ROOT/'audits/2026-09-07/corrections/verify_corrected.py'
    check_mode1=runpy.run_path(str(previous))['check_run']
    results={}
    for name in ('mode1_n50','mode1_n10'):
        results[name]=check_mode1(BASE/name)
        print(name,results[name],flush=True)
    fixed=[]
    for sid in range(3):
        for bounds in ('unbounded','bounded'):
            name=f'fixed_g{sid}_{bounds}'
            results[name],rows=fixed_check(BASE/name); fixed.extend(rows)
    with (HERE/'fixed_geometry_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(fixed[0])); writer.writeheader(); writer.writerows(fixed)
    for name in ('multisource_resolution','multisource_positive_only'):
        results[name]=multisource_check(BASE/name)
        print(name,results[name],flush=True)
    for name in ('multisource_sweeps_strict','multisource_sweeps_nms'):
        folder=BASE/name
        source=folder/'multisource_paper_validation.json'
        data=json.loads(source.read_text())
        snapshot_check(folder,data['meta'])
        assert len(data['records'])==47*30*3
        assert all(r['paired_baseline_invariant'] for r in data['pairing_checks'])
        for row in data['summary']:
            rr=[r for r in data['records'] if r['sweep']==row['sweep'] and r['value']==row['value'] and r['method']==row['method']]
            good=[r['rmse_m'] for r in rr if r['valid_run']]
            assert len(rr)==30 and len(good)==row['n_valid']
            if good:
                assert np.isclose(np.sqrt(np.mean(np.square(good))),row['ensemble_rmse_m'])
        # These already-running legacy jobs exported non-standard NaN tokens.
        # Preserve originals; supply a clearly named, numerical-equivalent JSON.
        for check in data['paper_alignment_checks']:
            if 'spearman_rho' in check and not np.isfinite(check['spearman_rho']):
                check['observed_direction_matches_expected']=None
        write_json(folder/'multisource_paper_validation.strict.json',data)
        results[name]=dict(records=len(data['records']),settings=47,trials_per_setting=30,
            statuses={s:sum(r['status']==s for r in data['records']) for s in sorted({r['status'] for r in data['records']})},
            pairing_verified=True,original_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            strict_json_note='Nonfinite values and undefined trend flags normalized to null; original preserved')
    generation=csv_rows(BASE/'multisource_resolution/records.csv')
    positive=csv_rows(BASE/'multisource_positive_only/records.csv')
    by={(r['scene_id'],r['method']):r for r in generation}
    sensitivity=[]
    for method in sorted({r['method'] for r in positive if r['policy']!='strict_eq23'}):
        pairs=[(r,by[(r['scene_id'],method)]) for r in positive if r['method']==method]
        good=[(a,b) for a,b in pairs if a['valid']=='True' and b['valid']=='True']
        sensitivity.append(dict(method=method,scope='positive-only minus generation-box, first 100 identical scenes',
            positive_failure_rate=np.mean([a['valid']!='True' for a,b in pairs]),
            generation_failure_rate=np.mean([b['valid']!='True' for a,b in pairs]),
            effect=paired_rmse_bootstrap([float(a['rmse_m']) for a,b in good],[float(b['rmse_m']) for a,b in good],n_boot=4000)))
    write_json(HERE/'bounds_sensitivity.json',sensitivity)
    results['verification_code_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (Path(__file__),previous)}
    write_json(HERE/'verification.json',results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
