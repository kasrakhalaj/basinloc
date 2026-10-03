"""Additional design/replay checks independent of the local estimator policies."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.multisource import sample_scene_latents
from src.research import write_json
from src.verification import require


def compare_numeric(a,b,where='root'):
    """Replay tolerance excludes timing only, never objectives or decisions."""
    if isinstance(a,dict):
        require(a.keys()==b.keys(), where)
        for k in a:
            if k not in {'runtime_s','sparse_s','ml_s','selection_s'}:
                compare_numeric(a[k],b[k],where+'.'+k)
    elif isinstance(a,list):
        require(len(a)==len(b), where)
        for j,(x,y) in enumerate(zip(a,b)):
            compare_numeric(x,y,where+f'[{j}]')
    elif isinstance(a,float):
        require(np.isclose(a,b,rtol=1e-9,atol=1e-7), where)
    else:
        require(a==b, where)


def verify(base, report=None):
    base=Path(base).resolve()
    original=ROOT/'results/refinements_2026-09-07/exploratory_b5000'
    count=0; inputs=[]
    for old in sorted(original.glob('scene_*.json')):
        new=base/'sensitivity_rerun'/old.name
        inputs.extend([old,new])
        compare_numeric(json.loads(old.read_text()),json.loads(new.read_text()),old.name)
        count+=1
    require(count==513, "experiments/verify_followup_design.py:42 validation failed")
    bound_counts=defaultdict(lambda:dict(valid=0,position=0,power=0,sigma=0,non_global_witness=0))
    maximum_relative_dgp_difference=0.; files=0
    for phase in ('budget','approximation','controlled','confirmation'):
        folder=base/phase
        inputs.append(folder/'metadata.json')
        meta=json.loads((folder/'metadata.json').read_text())
        require(meta['status']=='complete' and not meta['smoke'], "experiments/verify_followup_design.py:48 validation failed")
        for path in sorted(folder.glob('scene_*.json')):
            inputs.append(path)
            raw=json.loads(path.read_text()); scene=raw['scene']; cfg=meta['configs'][raw['setting']]
            latents=sample_scene_latents(90,3,np.random.default_rng(meta['seed']+17*raw['scene_id']))
            sensors=np.array(scene['sensors']); sources=np.array(scene['sources']); powers=np.array(scene['powers_mw'])
            distances=np.maximum(np.linalg.norm(sensors[:,None,:]-sources[None,:,:],axis=2),1.)
            amplitude=powers/distances**cfg['path_loss_exponent']
            sigma=cfg['shadow_sigma_db']; z=latents.shadow_standard_normal
            dgp=meta['data_generating_processes'][raw['setting']]
            v=(np.log(10)*sigma/10)**2
            mean=np.exp(v/2)*amplitude.sum(axis=1)
            second=mean**2+np.exp(v)*(np.exp(v)-1)*np.sum(amplitude**2,axis=1)
            mu=2*np.log(mean)-.5*np.log(second)
            variance=np.maximum(np.log(second)-2*np.log(mean),1e-12)
            if dgp=='sum':
                expected=np.sum(amplitude*10**(sigma*z/10),axis=1)
            else:
                expected=np.exp(mu+np.sqrt(variance)*np.sum(z,axis=1)/np.sqrt(3))
            actual=np.array(scene['observed_rss_linear'])
            truth_objective=float(np.sum(np.log(variance)+(np.log(actual)-mu)**2/variance))
            require(np.all((sources>=0)&(sources<=2000)), "experiments/verify_followup_design.py:68 validation failed")
            require(np.all((powers>=cfg['power_low_mw'])&(powers<=cfg['power_high_mw'])), "experiments/verify_followup_design.py:69 validation failed")
            require(cfg['shadow_sigma_low_db']<=sigma<=cfg['shadow_sigma_high_db'], "experiments/verify_followup_design.py:70 validation failed")
            maximum_relative_dgp_difference=max(maximum_relative_dgp_difference,float(np.max(abs(actual-expected)/expected)))
            np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=0)
            if phase=='controlled':
                fields=raw['setting'].split('_'); separation=float(fields[1]); ratio=float(fields[3]); coverage=fields[5]
                require(np.isclose(pdist(sources).min(),separation), "experiments/verify_followup_design.py:75 validation failed")
                require(np.isclose(powers.max()/powers.min(),ratio), "experiments/verify_followup_design.py:76 validation failed")
                np.testing.assert_array_equal(sensors,latents.sensor_unit_xy*(500 if coverage=='corner' else 2000))
            else:
                np.testing.assert_array_equal(sensors,latents.sensor_unit_xy*2000)
                np.testing.assert_array_equal(sources,latents.source_unit_xy*2000)
                np.testing.assert_array_equal(powers,2000+2000*latents.power_unit)
            for row in raw['rows']:
                p=raw['paths']['sdu' if row['method'].startswith('sdu') else row['method']]
                chosen=p['last'] if row['method']=='sdu_last' else p['incumbent']
                if chosen is None:
                    continue
                est=chosen['estimate']; group=bound_counts[(phase,raw['setting'],row['method'])]; group['valid']+=1
                group['non_global_witness']+=int(est['objective']>truth_objective+1e-5*(1+abs(truth_objective)))
                pos=np.array(est['positions']); power=np.array(est['powers_mw']); shadow=est['shadow_sigma_db']
                group['position']+=int(np.any(np.minimum(pos,2000-pos)<=.002))
                if cfg['ml_bounds_mode']=='generation_box':
                    lo=cfg['power_low_mw']; hi=cfg['power_high_mw']
                    group['power']+=int(np.any(np.minimum(power-lo,hi-power)<=(hi-lo)*1e-6))
                    lo=cfg['shadow_sigma_low_db']; hi=cfg['shadow_sigma_high_db']
                    group['sigma']+=int(min(shadow-lo,hi-shadow)<=(hi-lo)*1e-6)
            files+=1
    result=dict(status='verified',overlap_scene_settings=count,followup_scene_settings=files,
        maximum_relative_dgp_difference=maximum_relative_dgp_difference,
        checks='513-scene replay excluding time; independent DGP formulas; latent geometry/power pairing; controlled separation/ratio/coverage',
        boundary_tolerance='1e-6 times parameter interval; rates conditional on returned estimate; at least one component',
        witness_scope='post-hoc offline diagnostic: accepted objective exceeds feasible-truth objective by 1e-5*(1+abs(f_truth)); absence is not global certification',
        boundary_counts=[dict(phase=p,setting=s,method=m,**counts) for (p,s,m),counts in bound_counts.items()],
        verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in inputs})
    write_json(Path(report) if report is not None else base/'design_verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'boundary_counts','input_sha256'}},indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=ROOT/'results/followup_2026-09-13')
    ap.add_argument('--report',type=Path)
    args=ap.parse_args(); verify(args.base,args.report)
