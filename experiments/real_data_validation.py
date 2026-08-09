"""Leakage-free LoRa localization and BLE-NLOS likelihood validation."""

from __future__ import annotations

import argparse, json, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from src.advanced_rssi import GaussianPrior, RssiLikelihoodConfig, fit_residual_mixture, solve_advanced_rssi
from src.calibration import calibrate_rssi
from src.datasets import load_lora_indoor, load_ujaloc_ble, spatial_farthest_split
from src.geometry_design import geometry_strata, rssi_geometry_metrics
from src.initializers import hu_transformed_ls_initializer
from src.paper_stats import cluster_bootstrap_ci, paired_cluster_effect_ci, paper_summary


LORA_ROOT = ROOT / "data/raw/lora_indoor/Empirical Evaluation of Min-Max and Trilateration"
BLE_ROOT = ROOT / "data/raw/ujaloc_ble_nlos"


def _ble_validation() -> dict:
    data = load_ujaloc_ble(BLE_ROOT)
    residual = data.rssi_dbm - np.median(data.rssi_dbm, axis=0)
    flat = residual.ravel()
    w, bias, s0, s1 = fit_residual_mixture(flat)
    single_sigma = float(np.sqrt(np.mean(flat**2)))
    ll_single = float(np.sum(-np.log(single_sigma)-.5*(flat/single_sigma)**2))
    logs = np.column_stack((np.log1p(-w)-np.log(s0)-.5*(flat/s0)**2,
                            np.log(w)-np.log(s1)-.5*((flat-bias)/s1)**2))
    ll_mix = float(np.sum(logsumexp(logs, axis=1)))
    n = len(flat)
    return {"n_positions": len(data.rssi_dbm), "n_beacons": data.rssi_dbm.shape[1],
            "metric_localization_run": False,
            "reason": "archive floor plan has no numeric metric coordinate table or scale",
            "single_sigma_db": single_sigma, "mixture_weight": w,
            "nlos_bias_db": bias, "los_sigma_db": s0, "nlos_sigma_db": s1,
            "bic_single": float(1*np.log(n)-2*ll_single),
            "bic_mixture": float(4*np.log(n)-2*ll_mix)}


def run(max_evaluation_positions: int | None = None, seed: int = 8400) -> dict:
    data = load_lora_indoor(LORA_ROOT)
    cal_idx, eval_idx = spatial_farthest_split(data.positions, .25, seed)
    if max_evaluation_positions is not None:
        eval_idx = eval_idx[:max_evaluation_positions]
    calibration = calibrate_rssi(data.rssi_dbm[cal_idx], data.positions[cal_idx], data.anchors)
    mixture = fit_residual_mixture(calibration.residuals_db.ravel())
    w, bias, s0, s1 = mixture
    global_sigma = float(np.nanstd(calibration.residuals_db, ddof=1))
    observed_lo, observed_hi = data.positions.min(axis=0), data.positions.max(axis=0)
    margin = np.maximum(.1*(observed_hi-observed_lo), 2.0)
    bounds = (observed_lo-margin, observed_hi+margin)
    configurations = {
        "iid_gaussian": RssiLikelihoodConfig(sigma_db=global_sigma),
        "anchor_heteroscedastic": RssiLikelihoodConfig(
            sigma_db=calibration.sigma_by_anchor_db,
            anchor_offsets_db=calibration.anchor_offsets_db),
        "correlated_gaussian": RssiLikelihoodConfig(
            sigma_db=calibration.sigma_by_anchor_db,
            anchor_offsets_db=calibration.anchor_offsets_db,
            covariance_db2=calibration.residual_covariance_db2),
        "mixture_map": RssiLikelihoodConfig(
            sigma_db=calibration.sigma_by_anchor_db,
            anchor_offsets_db=calibration.anchor_offsets_db,
            mixture_weight=w, nlos_bias_db=bias, nlos_sigma_db=s1,
            p0_prior=GaussianPrior(calibration.p0_dbm, max(calibration.p0_std_db, .5)),
            beta_prior=GaussianPrior(calibration.beta, max(calibration.beta_std, .05))),
    }
    geom = [rssi_geometry_metrics(data.positions[i], data.anchors, calibration.beta, global_sigma)
            for i in eval_idx]
    strata = geometry_strata(geom)
    lo, hi = bounds
    span = np.maximum(observed_hi-observed_lo, 1e-9)
    cells = ((data.positions[eval_idx]-observed_lo)/span*4).astype(int).clip(0,3)
    clusters = cells[:, 0]*4+cells[:, 1]
    records = []
    for row, index in enumerate(eval_idx):
        truth, z = data.positions[index], data.rssi_dbm[index]
        start = hu_transformed_ls_initializer(z, data.anchors, calibration.p0_dbm,
                                              calibration.beta, global_sigma)
        for name, cfg in configurations.items():
            joint = name == "mixture_map"
            result = solve_advanced_rssi(z, data.anchors, cfg, start,
                position_bounds=bounds,
                p0_fixed=None if joint else calibration.p0_dbm,
                beta_fixed=None if joint else calibration.beta,
                p0_bounds=(calibration.p0_dbm-8, calibration.p0_dbm+8),
                beta_bounds=(max(.5, calibration.beta-1), calibration.beta+1))
            delta = result.position-truth
            edge = bool(np.any(np.isclose(result.position, lo, atol=1e-4)) or
                        np.any(np.isclose(result.position, hi, atol=1e-4)))
            # Model-based fixed-nuisance 95% ellipse; explicitly approximate for MAP.
            d2 = np.maximum(np.sum((truth-data.anchors)**2, axis=1), 1e-12)
            jac = -(10*calibration.beta/np.log(10))*((truth-data.anchors)/d2[:,None])
            cov = (cfg.covariance_db2 if cfg.covariance_db2 is not None
                   else np.diag(np.broadcast_to(np.asarray(cfg.sigma_db,float),(len(z),))**2))
            fim = jac.T @ np.linalg.solve(cov, jac)
            covered = bool(delta @ fim @ delta <= 5.991)
            records.append({"index": int(index), "model": name, "stratum": strata[row],
                "spatial_cluster": int(clusters[row]), "error_m": float(np.linalg.norm(delta)),
                "converged": result.converged, "boundary_hit": edge, "covered_95": covered,
                "objective_evals": result.n_objective_evals, "runtime_s": result.runtime_s,
                "p0_dbm": result.p0_dbm, "beta": result.beta})
    summaries = {}
    for name in configurations:
        rows = [r for r in records if r["model"] == name]
        error = np.array([r["error_m"] for r in rows])
        summary = paper_summary(error, np.array([r["converged"] for r in rows]),
            np.array([r["boundary_hit"] for r in rows]), np.array([r["covered_95"] for r in rows]),
            np.array([r["objective_evals"] for r in rows]), np.array([r["runtime_s"] for r in rows]))
        by_stratum = {s: float(np.median([r["error_m"] for r in rows if r["stratum"]==s]))
                      for s in ("easy","medium","hard")}
        summaries[name] = {**asdict(summary), "mean_error_ci_cluster_bootstrap":
            cluster_bootstrap_ci(error, np.array([r["spatial_cluster"] for r in rows]), seed=seed),
            "median_error_by_geometry": by_stratum}
    baseline = np.array([r["error_m"] for r in records if r["model"]=="iid_gaussian"])
    effects = {}
    for name in configurations:
        current = np.array([r["error_m"] for r in records if r["model"]==name])
        estimate, ci = paired_cluster_effect_ci(current, baseline, clusters, seed=seed)
        effects[name] = {"mean_error_difference_vs_iid_m": estimate, "cluster_bootstrap_95_ci_m": ci}
    return {"meta": {"calibration_positions": len(cal_idx), "evaluation_positions": len(eval_idx),
                     "split": "physical-position farthest-point calibration; disjoint evaluation"},
            "calibration": {"p0_dbm": calibration.p0_dbm, "beta": calibration.beta,
                "p0_std_db": calibration.p0_std_db, "beta_std": calibration.beta_std,
                "anchor_offsets_db": calibration.anchor_offsets_db.tolist(),
                "sigma_by_anchor_db": calibration.sigma_by_anchor_db.tolist(),
                "residual_mixture": {"weight":w,"bias_db":bias,"los_sigma_db":s0,"nlos_sigma_db":s1}},
            "lora_summaries": summaries, "paired_effects": effects,
            "ble_validation": _ble_validation(), "records": records}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--quick",action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/real_data_results.json")
    args=parser.parse_args(); result=run(40 if args.quick else None)
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"calibration":result["calibration"],"lora":result["lora_summaries"],
                      "ble":result["ble_validation"]},indent=2))
