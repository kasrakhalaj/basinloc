"""Frozen, paired coverage/fallback ablation with separate fresh confirmation."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.multisource import MultiSourceConfig, sample_scene_latents, scene_from_latents
from src.multisource_restarts import VARIANTS, restart_policy
from src.research import snapshot_sources, write_json, paired_rmse_bootstrap
from experiments.budgeted_multisource import policy, evaluate

METHODS = ("multistart", *VARIANTS)
SAMPLES = {"development": (100, 2026092701), "confirmation": (500, 2026102701),
           "smoke": (2, 2026112701)}
PROTOCOL = ROOT / "docs/COVERAGE_FALLBACK_PROTOCOL_2026-09-27.md"


def paired_rate(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(271)
    draws = [float(delta[rng.integers(0, len(delta), len(delta))].mean()) for _ in range(4000)]
    return dict(n_pairs=len(delta), difference=float(delta.mean()),
                ci_low=float(np.percentile(draws, 2.5)), ci_high=float(np.percentile(draws, 97.5)))


def summaries(rows):
    result = []
    for method in METHODS:
        rr = [r for r in rows if r["method"] == method]
        good = [r for r in rr if r["valid"]]
        e = np.array([r["rmse_m"] for r in good])
        fb = [r for r in good if r["fallback_used"]]
        result.append(dict(method=method, n=len(rr), returned=len(good),
            no_output_rate=1-len(good)/len(rr),
            conditional_rmse_m=float(np.sqrt(np.mean(e**2))) if len(e) else None,
            median_m=float(np.median(e)) if len(e) else None,
            p90_m=float(np.percentile(e, 90)) if len(e) else None,
            p99_m=float(np.percentile(e, 99)) if len(e) else None,
            max_error_m=float(e.max()) if len(e) else None,
            returned_over500=sum(r["large_error"] for r in rr),
            failed_or_over500_rate=float(np.mean([not r["valid"] or r["large_error"] for r in rr])),
            fallback_attempted=sum(r["fallback_used"] for r in rr), fallback_returned=len(fb),
            fallback_over500=sum(r["large_error"] for r in fb),
            fallback_conditional_rmse_m=float(np.sqrt(np.mean([r["rmse_m"]**2 for r in fb]))) if fb else None,
            risk_score_m=float(np.sqrt(np.mean([r["risk_score_m"]**2 for r in rr]))),
            mean_objective_evaluations=float(np.mean([r["evaluations"] for r in rr])),
            mean_runtime_s=float(np.mean([r["runtime_s"] for r in rr])),
            budget_stops=sum(r["budget_stop"] for r in rr)))
    indexed = {(r["scene_id"], r["method"]): r for r in rows}
    ids = sorted({r["scene_id"] for r in rows})
    effects = []
    for method in VARIANTS:
        pairs = [(indexed[i, method], indexed[i, "multistart"]) for i in ids]
        common = [(a,b) for a,b in pairs if a["valid"] and b["valid"]]
        effects.append(dict(comparison=method+" minus multistart", primary=method=="coverage_fallback",
            failed_or_over500=paired_rate([not a["valid"] or a["large_error"] for a,b in pairs],
                                         [not b["valid"] or b["large_error"] for a,b in pairs]),
            no_output=paired_rate([not a["valid"] for a,b in pairs], [not b["valid"] for a,b in pairs]),
            common_output_rmse=paired_rmse_bootstrap([a["rmse_m"] for a,b in common],
                [b["rmse_m"] for a,b in common], seed=271, n_boot=4000) if common else None,
            variant_only_output=sum(a["valid"] and not b["valid"] for a,b in pairs),
            baseline_only_output=sum(b["valid"] and not a["valid"] for a,b in pairs)))
    return result, effects


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, phase):
    count, seed = SAMPLES[phase]
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    cfg = MultiSourceConfig(candidate_selection="spatial_nms", candidate_min_separation_cells=0.)
    (out/"protocol.md").write_bytes(PROTOCOL.read_bytes())
    meta = dict(status="running", phase=phase, scenes=count, seed=seed, budget=5000,
                methods=METHODS, config=asdict(cfg), provenance=snapshot_sources(ROOT,out))
    write_json(out/"metadata.json",meta)
    rows=[]
    for sid in range(count):
        latents=sample_scene_latents(cfg.n_sensors,cfg.n_sources,np.random.default_rng(seed+17*sid))
        scene=scene_from_latents(cfg,latents)
        order=np.random.default_rng(seed+200000+sid).permutation(METHODS)
        paths={}
        for method in order:
            if method=="multistart":
                path=policy(scene.observed_rss_linear,scene.sensors,cfg,seed+100000+sid,5000,method)
            else:
                path=restart_policy(scene.observed_rss_linear,scene.sensors,cfg,seed+100000+sid,5000,method)
            paths[str(method)]=path
        rr=[]
        for method,path in paths.items():
            row=evaluate(path,scene.sources,cfg)[0]
            row.update(scene_id=sid, fallback_used=path.get("fallback_used",False))
            rr.append(row)
        rows.extend(rr)
        write_json(out/f"scene_{sid:05d}.json",dict(scene_id=sid,scene=asdict(scene),paths=paths,rows=rr))
        if (sid+1)%max(1,count//20)==0:
            print(f"{phase}: {sid+1}/{count} scenes",flush=True)
    summary,effects=summaries(rows)
    save_csv(out/"records.csv",rows)
    save_csv(out/"summary.csv",summary)
    write_json(out/"summary.json",summary)
    write_json(out/"paired.json",effects)
    meta["status"]="complete"
    write_json(out/"metadata.json",meta)
    verify(out)
    print(json.dumps(summary,indent=2),flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_start(positions, shape, bounds):
    # Weighted grid centers can exceed an edge by a few floating-point ulps.
    tolerance = 1e-6
    require(positions.shape == shape and np.isfinite(positions).all()
            and np.all(positions >= -tolerance)
            and np.all(positions <= np.asarray(bounds) + tolerance), "invalid start")


def verify(out):
    """Independent permutation error/moment checks; explicit gates and raw hashes."""
    meta=json.loads((out/"metadata.json").read_text())
    require(meta["status"]=="complete","study incomplete")
    cfg=meta["config"]
    for name,digest in meta["provenance"]["source_sha256"].items():
        require(sha256((out/"source_snapshot"/name).read_bytes()).hexdigest()==digest,"source hash mismatch: "+name)
    files=sorted(out.glob("scene_*.json"))
    require(len(files)==meta["scenes"],"scene count mismatch")
    rows=[]; seen=set(); max_objective_error=0.
    for file in files:
        raw=json.loads(file.read_text());sid=raw["scene_id"]
        require(sid not in seen,"duplicate scene");seen.add(sid)
        require(set(raw["paths"])==set(METHODS),"method set mismatch")
        scene=raw["scene"]; truth=np.array(scene["sources"]);sensors=np.array(scene["sensors"])
        expected=[]
        for method,path in raw["paths"].items():
            require(path["budget"]==5000 and path["evaluations"]==sum(t["evaluations"] for t in path["trace"])<=5000,"budget mismatch")
            require(path["attempted_solves"]==sum("start" in t for t in path["trace"])<=7,"attempt count mismatch")
            accepted=[]
            for t in path["trace"]:
                if "start" in t:
                    positions=np.array(t["start"]["positions"])
                    check_start(positions, truth.shape, [cfg["roi_width_m"],cfg["roi_height_m"]])
                if t["status"]!="ok":continue
                e=t["estimate"];p=np.array(e["positions"]); powers=np.array(e["powers_mw"])
                require(e["converged"] and e["n_objective_evals"]==t["evaluations"],"invalid accepted status")
                require(np.all(p>=-1e-6) and np.all(p<=np.array([cfg["roi_width_m"],cfg["roi_height_m"]])+1e-6),"position bounds")
                require(np.all(powers>=cfg["power_low_mw"]-1e-6) and np.all(powers<=cfg["power_high_mw"]+1e-6),"power bounds")
                require(cfg["shadow_sigma_low_db"]-1e-6<=e["shadow_sigma_db"]<=cfg["shadow_sigma_high_db"]+1e-6,"shadow bounds")
                d=np.maximum(np.linalg.norm(sensors[:,None]-p[None,:],axis=2),1.)
                a=powers*d**(-cfg["path_loss_exponent"]);v=(np.log(10)*e["shadow_sigma_db"]/10)**2
                mean=a.sum(axis=1)*np.exp(v/2);variance=np.sum(a*a,axis=1)*np.exp(v)*np.expm1(v)
                lv=np.maximum(np.log1p(variance/mean**2),1e-12);lm=np.log(mean)-lv/2
                objective=float(np.sum(np.log(lv)+(np.log(scene["observed_rss_linear"])-lm)**2/lv))
                max_objective_error=max(max_objective_error,abs(objective-e["objective"]))
                require(np.isclose(objective,e["objective"],rtol=1e-9,atol=1e-8),"objective mismatch")
                accepted.append(t)
            best=min(accepted,key=lambda t:t["estimate"]["objective"]) if accepted else None
            require(best==path["incumbent"],"incumbent lost or incorrectly selected")
            row=evaluate(path,truth,MultiSourceConfig(**cfg))[0]
            row.update(scene_id=sid,fallback_used=path.get("fallback_used",False))
            if best is not None:
                p=np.array(best["estimate"]["positions"])
                error=np.sqrt(min(np.mean(np.sum((truth-p[list(perm)])**2,axis=1)) for perm in itertools.permutations(range(len(truth)))))
                require(np.isclose(error,row["rmse_m"],rtol=1e-12,atol=1e-9),"assignment error")
            expected.append(row)
        require(expected==raw["rows"],"raw evaluation mismatch")
        rows.extend(expected)
    require(seen==set(range(meta["scenes"])),"scene IDs incomplete")
    with (out/"records.csv").open(newline="",encoding="utf-8") as f:csv_rows=list(csv.DictReader(f))
    require(len(csv_rows)==len(rows),"CSV length mismatch")
    for saved,row in zip(csv_rows,rows):
        require(saved=={k:"" if v is None else str(v) for k,v in row.items()},"CSV/raw mismatch")
    summary,effects=summaries(rows)
    require(json.loads((out/"summary.json").read_text())==summary,"summary mismatch")
    require(json.loads((out/"paired.json").read_text())==effects,"paired statistics mismatch")
    with (out/"summary.csv").open(newline="",encoding="utf-8") as f:csv_summary=list(csv.DictReader(f))
    require(csv_summary==[{k:"" if v is None else str(v) for k,v in r.items()} for r in summary],"summary CSV mismatch")
    inputs=files+[out/n for n in ("metadata.json","protocol.md","records.csv","summary.csv","summary.json","paired.json")]
    result=dict(status="verified",scenes=len(seen),method_records=len(rows),max_objective_discrepancy=max_objective_error,
        input_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in inputs},
        verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        checks="Source hashes; all raw inputs hashed; completed incumbent reconstruction; budgets; bounds; independent moment likelihood and permutation errors; raw/CSV agreement; summary and paired statistic recalculation")
    write_json(out/"verification.json",result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--phase",choices=SAMPLES,default="development")
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if args.verify:verify(args.out_dir)
    else:run(args.out_dir,args.phase)
