"""Frozen follow-up experiments reusing the unchanged budgeted estimator policies."""
import argparse
import csv
from dataclasses import asdict, replace
import itertools
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.multisource import MultiSourceConfig, MultiSourceScene, sample_scene_latents, scene_from_latents
from src.research import snapshot_sources, write_json
from experiments.budgeted_multisource import policy, evaluate, summarize


def observations(sensors,sources,powers,sigma,alpha,z,dgp):
    """Independent moment construction; paired surrogate normals are N(0,1)."""
    amplitudes=powers/np.maximum(np.linalg.norm(sensors[:,None]-sources[None,:],axis=2),1.)**alpha
    v=(np.log(10)*sigma/10)**2
    if dgp=='sum':
        return np.sum(amplitudes*np.exp(np.sqrt(v)*z),axis=1)
    if dgp!='surrogate':
        raise ValueError('unknown DGP')
    mean=amplitudes.sum(axis=1)*np.exp(v/2)
    variance=np.sum(amplitudes**2,axis=1)*np.exp(v)*np.expm1(v)
    logvar=np.log1p(variance/mean**2)
    return np.exp(np.log(mean)-logvar/2+np.sqrt(logvar)*z.sum(axis=1)/np.sqrt(z.shape[1]))


def conditions(phase):
    cfg=MultiSourceConfig(candidate_selection='spatial_nms',candidate_min_separation_cells=0.)
    if phase=='budget':
        return [(f'budget_{b}',cfg,b,'sum',None) for b in (500,1500,3000,6000)]
    if phase=='approximation':
        return [(f'sigma_{s}_{d}',replace(cfg,shadow_sigma_db=s),6000,d,None)
                for s,d in itertools.product((2.,8.),('sum','surrogate'))]
    if phase=='controlled':
        cfg=replace(cfg,power_low_mw=200.,power_high_mw=20000.)
        return [(f'sep_{s}_ratio_{r}_coverage_{c}',cfg,6000,'sum',(s,r,c))
                for s,r,c in itertools.product((100.,700.),(1.,10.),('wide','corner'))]
    if phase=='confirmation':
        return [('primary',cfg,5000,'sum',None)]
    raise ValueError('unknown phase')


def make_scene(cfg,latents,dgp,control,rng_seed):
    original=scene_from_latents(cfg,latents)
    sensors=original.sensors; sources=original.sources; powers=original.powers_mw
    if control is not None:
        separation,ratio,coverage=control
        rng=np.random.default_rng(rng_seed)
        angle=rng.uniform(0,2*np.pi); u=np.array([np.cos(angle),np.sin(angle)])
        center=1000+rng.uniform(-150,150,2)
        sources=np.array([center-u*separation/2,center+u*separation/2,center+700*np.array([-u[1],u[0]])])
        powers=np.array([3000*np.sqrt(ratio),3000,3000/np.sqrt(ratio)])[rng.permutation(3)]
        if coverage=='corner':
            sensors=sensors/4
    observed=observations(sensors,sources,powers,cfg.shadow_sigma_db,cfg.path_loss_exponent,
                          latents.shadow_standard_normal[:cfg.n_sensors,:cfg.n_sources],dgp)
    return MultiSourceScene(sensors,sources,powers,observed)


def run(phase,out,smoke=False):
    designs=conditions(phase)
    seed={'budget':7130901,'approximation':7130902,'controlled':7130903,'confirmation':7130904}[phase]
    scenes={'budget':100,'approximation':200,'controlled':100,'confirmation':1000}[phase]
    if smoke:
        seed+=10000000; scenes=2
    if out.exists() and any(out.iterdir()):
        raise ValueError('output directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.md').write_bytes((ROOT/'docs/MECHANISM_PROTOCOL_2026-09-13.md').read_bytes())
    meta=dict(status='running',phase=phase,smoke=smoke,scenes=scenes,seed=seed,
              budget=max(d[2] for d in designs),budgets={d[0]:d[2] for d in designs},
              configs={d[0]:asdict(d[1]) for d in designs},
              data_generating_processes={d[0]:d[3] for d in designs},
              provenance=snapshot_sources(ROOT,out))
    write_json(out/'metadata.json',meta)
    rows=[]; started=perf_counter(); calls=attempts=0
    for sid in range(scenes):
        latents=sample_scene_latents(90,3,np.random.default_rng(seed+17*sid))
        rng=np.random.default_rng(seed+900000+sid)
        order=rng.permutation(['single','multistart','sdu'])
        for index in rng.permutation(len(designs)):
            name,cfg,budget,dgp,control=designs[index]
            scene=make_scene(cfg,latents,dgp,control,seed+200000+sid)
            paths={str(s):policy(scene.observed_rss_linear,scene.sensors,cfg,seed+100000+sid,budget,str(s)) for s in order}
            rr=[dict(scene_id=sid,setting=name,**r) for p in paths.values() for r in evaluate(p,scene.sources,cfg)]
            values=[r['objective'] for r in rr if r['valid']]; reference=min(values) if values else None
            for r in rr:
                r['best_known_objective']=reference
                r['objective_miss']=bool(r['valid'] and r['objective']>reference+1e-5*(1+abs(reference)))
            rows.extend(rr)
            calls+=sum(p['evaluations'] for p in paths.values()); attempts+=sum(p['attempted_solves'] for p in paths.values())
            write_json(out/f'scene_{sid:05d}_{name}.json',dict(scene_id=sid,setting=name,scene=asdict(scene),paths=paths,rows=rr))
        if (sid+1)%max(1,scenes//10)==0:
            print(f'{phase}: {sid+1}/{scenes}',flush=True)
    summary,effects=summarize(rows)
    for name,data in (('records',rows),('summary',summary)):
        with (out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    write_json(out/'paired.json',effects)
    meta.update(status='complete',elapsed_s=perf_counter()-started,actual_ml_evaluations=calls,actual_ml_attempts=attempts)
    write_json(out/'metadata.json',meta)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',required=True,choices=('budget','approximation','controlled','confirmation'))
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args(); run(args.phase,args.out,args.smoke)
