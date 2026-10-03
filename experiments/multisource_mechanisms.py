"""Exploratory saved-scene diagnosis; no truth-dependent estimator decisions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import Delaunay, distance

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.multisource import (MultiSourceConfig, _run_sparse_recovery,
    localization_dictionary, regular_grid, spatial_nms_candidate_mask,
    fenton_wilkinson_terms)
from src.research import snapshot_sources, write_json
from src.verification import require
from experiments.multisource_resolution import binomial_interval


def scaled_information(sensors,positions,powers,sigma,alpha,step=1e-5):
    """Full F-W FIM in coordinates [position/2000, power/3000, sigma/4].

    Local surrogate-information diagnostic, not an inequality-constrained bound.
    The units/scales matter to the condition number; no parameter-invariant claim.
    """
    k=len(powers)
    scale=np.r_[np.full(2*k,2000.),np.full(k,3000.),4.]
    u=np.r_[positions.ravel(),powers,sigma]/scale
    def moments(x):
        physical=x*scale
        mu,var=fenton_wilkinson_terms(sensors,physical[:2*k].reshape(k,2),
                                    physical[2*k:3*k],physical[-1],alpha)
        return mu,np.log(var)
    _,logvar=moments(u)
    derivatives=[]
    for j in range(len(u)):
        h=min(step,u[j]/4) if j>=2*k else step
        delta=np.zeros_like(u); delta[j]=h
        plus=moments(u+delta); minus=moments(u-delta)
        derivatives.append([(plus[i]-minus[i])/(2*h) for i in range(2)])
    dmu=np.array([d[0] for d in derivatives]).T
    dlogvar=np.array([d[1] for d in derivatives]).T
    return dmu.T@(dmu/np.exp(logvar)[:,None])+.5*dlogvar.T@dlogvar


def scene_features(scene,cfg):
    sensors=np.asarray(scene['sensors']); sources=np.asarray(scene['sources'])
    powers=np.asarray(scene['powers_mw'])
    eig=np.linalg.eigvalsh(scaled_information(sensors,sources,powers,cfg.shadow_sigma_db,cfg.path_loss_exponent))
    return dict(min_separation_m=float(distance.pdist(sources).min()),
        power_ratio=float(powers.max()/powers.min()),
        outside_hull_fraction=float(np.mean(Delaunay(sensors).find_simplex(sources)<0)),
        worst_nearest_sensor_m=float(distance.cdist(sources,sensors).min(axis=1).max()),
        scaled_fim_min_eigenvalue=float(eig[0]),
        log10_scaled_fim_condition=float(np.log10(eig[-1]/max(eig[0],eig[-1]*1e-16))))


def diagnose(folder,out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('diagnostic output must be empty')
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((folder/'metadata.json').read_text())
    provenance=snapshot_sources(ROOT,out)
    records=[]
    for file in sorted(folder.glob('scene_*.json')):
        raw=json.loads(file.read_text()); scene=raw['scene']; cfg=MultiSourceConfig(**meta['configs'][raw['setting']])
        grid=regular_grid(cfg); sensors=np.asarray(scene['sensors'])
        recovery=_run_sparse_recovery(np.array(scene['observed_rss_linear']),
                                     localization_dictionary(sensors,grid,cfg.path_loss_exponent),cfg)
        mask=spatial_nms_candidate_mask(recovery.weights,grid,cfg.n_sources,
                                      pool_factor=cfg.candidate_pool_factor,min_separation_cells=0.)
        candidates=grid[mask]
        initial_failure=raw['paths']['single']['trace'][0]['status']=='candidate_failure'
        # The original zero-radius selector admits every positive peak up to 2K.
        require(initial_failure==(len(candidates)<cfg.n_sources), 'candidate failure diagnostic disagrees with trace')
        nearest=distance.cdist(np.array(scene['sources']),candidates).min(axis=1) if len(candidates) else np.full(cfg.n_sources,np.inf)
        record=dict(scene_id=raw['scene_id'],initial_failure=initial_failure,
            no_output=raw['paths']['single']['incumbent'] is None,
            **scene_features(scene,cfg),candidate_count=int(mask.sum()),
            worst_source_to_candidate_m=float(nearest.max()),
            sources_without_candidate_150m=int(np.sum(nearest>150)),
            candidate_positions=candidates,candidate_weights=recovery.weights[mask],
            recovery_residual_norm=recovery.residual_norm)
        records.append(record)
    features=('min_separation_m','power_ratio','outside_hull_fraction','worst_nearest_sensor_m',
              'log10_scaled_fim_condition','candidate_count','worst_source_to_candidate_m')
    summary={}
    failure=np.array([r['initial_failure'] for r in records])
    for key in features:
        values=np.array([r[key] for r in records]); finite=np.isfinite(values)
        edges=np.unique(np.quantile(values[finite],[0,.25,.5,.75,1]))
        groups=[]
        for j in range(len(edges)-1):
            keep=finite&(values>=edges[j])&((values<=edges[j+1]) if j==len(edges)-2 else (values<edges[j+1]))
            n=int(keep.sum()); f=int(failure[keep].sum())
            groups.append(dict(low=edges[j],high=edges[j+1],n=n,failures=f,
                               failure_rate=f/n if n else None,ci=binomial_interval(f,n) if n else None))
        summary[key]=dict(success_median=float(np.median(values[~failure])),
                          failure_median=float(np.median(values[failure])),quartile_groups=groups)
    write_json(out/'diagnosis.json',dict(scope='exploratory association; no causal or independent-validation claim',
        n=len(records),failures=int(failure.sum()),summary=summary,records=records))
    write_json(out/'metadata.json',dict(status='complete',input=str(folder),provenance=provenance))
    print(json.dumps(dict(n=len(records),failures=int(failure.sum()),summary=summary),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); diagnose(args.input,args.out)
