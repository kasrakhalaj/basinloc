"""Review-only conditional bias diagnostic, not a replacement headline study."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.anchors import generate_anchors,generate_target
from src.candidates import generate_candidates,prescreen_rssi
from src.geometry import GeoConfig
from src.propagation import RssiParams,MeasurementConfig,rssi_mean
from src.solver import SolverConfig,solve_localization
from src.crlb import rssi_crlb

geo=GeoConfig(extent_e_m=5000,extent_n_m=5000)
cfg=SolverConfig(geo=geo,position_bounded=True)
rows=[];raw=[]
for sid in (0,177):
    seed=84200+17*sid
    a=generate_anchors(6,geo,seed=seed,min_separation_m=250)
    truth=generate_target(geo,seed=seed+1)
    candidates=generate_candidates(50,geo,seed=84200+100000+sid)
    noise=np.random.default_rng(9072026+sid).normal(size=(300,6))
    mean=rssi_mean(np.linalg.norm(a-truth,axis=1),-30,3)
    for sigma in (.1,.5,2.,6.):
        estimates=[];boundary=[];failed=0
        meas=MeasurementConfig(rssi=RssiParams(sigma_db=sigma))
        for i,eps in enumerate(noise):
            z=mean+sigma*eps
            cand=prescreen_rssi(z,a,meas.rssi,points=candidates,n_survivors=30,geo=geo)
            sol=[solve_localization(z,a,cfg,meas,x0=x) for x in cand.survivors[:3]]
            good=[r for r in sol if r.converged and np.isfinite(r.objective)]
            if not good:
                failed+=1;continue
            best=min(good,key=lambda r:r.objective)
            estimates.append(best.position);boundary.append(best.boundary_hit)
            raw.append(dict(scene=sid,sigma=sigma,trial=i,estimate=best.position.tolist(),truth=truth.tolist()))
        errors=np.asarray(estimates)-truth
        bias=errors.mean(axis=0);cov=np.cov(errors,rowvar=False,ddof=0)
        mse=float(np.mean(np.sum(errors*errors,axis=1)))
        bound=rssi_crlb(truth,a,sigma_db=sigma,beta=3)
        row=dict(scene=sid,sigma=sigma,n_success=len(errors),n_failed=failed,
            bias_vector_m=bias.tolist(),bias_norm_m=float(np.linalg.norm(bias)),
            covariance_trace_m2=float(np.trace(cov)),bias_squared_m2=float(bias@bias),
            mse_m2=mse,decomposition_residual=mse-float(np.trace(cov)+bias@bias),
            rmse_m=float(np.sqrt(mse)),crlb_m=bound.rmse_bound_m,
            rmse_over_crlb=float(np.sqrt(mse)/bound.rmse_bound_m),
            mean_error_sampling_scale_m=float(np.sqrt(np.trace(cov)/len(errors))),
            boundary_rate=float(np.mean(boundary)),
            errors_over_500m=int(np.sum(np.linalg.norm(errors,axis=1)>500)))
        rows.append(row);print(json.dumps(row),flush=True)
payload=dict(note='Two preselected diagnostic geometries, not representative paper evidence. Scene 177 intentionally selected from the known noiseless failures. Fixed LHS candidates; 300 new Gaussian noise realizations per geometry, paired across positive sigma values. Sample covariance uses ddof=0 for exact empirical MSE identity. Selection uses only measured RSS.',summary=rows,records=raw)
(Path(__file__).parent/'fixed_geometry_check.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
