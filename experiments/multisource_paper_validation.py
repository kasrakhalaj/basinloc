"""Qualitative validation of the Chu et al. multi-source shadow-fading study.

Paper basis: Yueyan Chu et al., "RSS-based Multiple Sources Localization with Unknown
Log-normal Shadow Fading", arXiv:2110.10435 / IEEE TVT 2022.

This experiment intentionally asks whether BasinLoc reproduces the *directions* of the
paper's claims, not whether it reproduces every plotted number.  The principal known
implementation difference is sparse recovery: the paper uses BCS, while this repository
uses non-negative FISTA for its relaxed l1 Eq. (22).  K-means + weighted averaging,
Fenton-Wilkinson ML, and dictionary updating follow the paper's stated equations.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.multisource import (
    MultiSourceConfig,
    estimate_multisource,
    matched_position_errors,
    relative_rmse,
    simulate_scene,
)

PAPER_URL = "https://arxiv.org/abs/2110.10435"
BASE_SEED = 611_035
SWEEP_CODES = {
    "shadow_sigma_db": 1,
    "n_sensors": 2,
    "n_sources": 3,
    "sdu_iterations_sigma2": 42,
    "sdu_iterations_sigma4": 44,
    "sdu_iterations_sigma6": 46,
    "sdu_iterations_sigma8": 48,
}


def _seed(*parts: int) -> int:
    ss = np.random.SeedSequence([BASE_SEED, *(int(x) for x in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _one_trial(cfg: MultiSourceConfig, seed: int, sdu_iterations: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    scene = simulate_scene(cfg, rng)
    rough = estimate_multisource(scene.observed_rss_linear, scene.sensors, cfg, iterations=1, seed=seed, refine=False)
    srml = estimate_multisource(scene.observed_rss_linear, scene.sensors, cfg, iterations=1, seed=seed, refine=True)
    sdu = estimate_multisource(scene.observed_rss_linear, scene.sensors, cfg, iterations=sdu_iterations, seed=seed, refine=True)
    rows = {}
    for name, est in (("sparse_kmeans", rough), ("sr_ml", srml), ("sdu", sdu)):
        errors = matched_position_errors(scene.sources, est.positions)
        rows[name] = {
            "rrmse": relative_rmse(errors, cfg),
            "rmse_m": float(np.sqrt(np.mean(errors**2))),
            "max_error_m": float(np.max(errors)),
            "converged": bool(est.converged),
            "objective": float(est.objective),
            "estimated_sigma_db": float(est.shadow_sigma_db),
            "support_size": int(est.sparse_support_size),
        }
    return rows


def _run_setting(kind: str, value: float, cfg: MultiSourceConfig, trials: int, iterations: int = 7) -> list[dict]:
    records: list[dict] = []
    for t in range(trials):
        result = _one_trial(cfg, _seed(SWEEP_CODES[kind], int(round(value * 100)), t), iterations)
        for method, metrics in result.items():
            records.append({"sweep": kind, "value": value, "trial": t, "method": method, **metrics})
    return records


def _summary(records: list[dict]) -> list[dict]:
    keys = sorted({(r["sweep"], r["value"], r["method"]) for r in records})
    out = []
    for sweep, value, method in keys:
        rr = [r for r in records if r["sweep"] == sweep and r["value"] == value and r["method"] == method]
        vals = np.asarray([r["rrmse"] for r in rr], float)
        rmse = np.asarray([r["rmse_m"] for r in rr], float)
        out.append({
            "sweep": sweep,
            "value": value,
            "method": method,
            "n": len(rr),
            "mean_rrmse": float(np.mean(vals)),
            "median_rrmse": float(np.median(vals)),
            "mean_rmse_m": float(np.mean(rmse)),
            "p90_rmse_m": float(np.percentile(rmse, 90)),
            "convergence_rate": float(np.mean([r["converged"] for r in rr])),
        })
    return out


def _method_series(summary: list[dict], sweep: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    rows = sorted([r for r in summary if r["sweep"] == sweep and r["method"] == method], key=lambda x: x["value"])
    return np.asarray([r["value"] for r in rows], float), np.asarray([r["mean_rrmse"] for r in rows], float)


def _trend(summary: list[dict], sweep: str, expected: str) -> dict:
    x, y = _method_series(summary, sweep, "sdu")
    rho, p = spearmanr(x, y)
    ok = bool(rho > 0) if expected == "increase" else bool(rho < 0)
    return {"sweep": sweep, "expected": expected, "spearman_rho": float(rho), "p_value": float(p), "direction_matches_paper": ok}


def _sdu_vs_srml(summary: list[dict], sweep: str) -> dict:
    by = {(r["value"], r["method"]): r for r in summary if r["sweep"] == sweep}
    values = sorted({r["value"] for r in summary if r["sweep"] == sweep})
    improvements = [by[(v, "sr_ml")]["mean_rrmse"] - by[(v, "sdu")]["mean_rrmse"] for v in values]
    return {
        "sweep": sweep,
        "mean_rrmse_improvement_srml_minus_sdu": float(np.mean(improvements)),
        "sdu_better_on_fraction_of_settings": float(np.mean(np.asarray(improvements) > 0)),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def run(trials: int, *, quick: bool = False) -> dict:
    # Quick mode is a smoke/trend check, not a numerical paper reproduction.
    # Lower inner iteration caps keep it interactive while preserving the same model
    # and sweep structure.
    base = MultiSourceConfig(fista_max_iter=500, ml_max_iter=120) if quick else MultiSourceConfig()
    records: list[dict] = []
    started = time.perf_counter()

    # Fig. 4-type sweep: M=90, N=441, K=3, sigma=2..10 dB.
    for sigma in (2, 4, 6, 8, 10):
        print(f"shadow sigma={sigma} dB")
        records += _run_setting("shadow_sigma_db", sigma, replace(base, shadow_sigma_db=float(sigma)), trials)

    # Fig. 6-type sweep: sigma=4, K=3, N=441, M=60..140.
    for M in (60, 80, 100, 120, 140):
        print(f"sensors M={M}")
        records += _run_setting("n_sensors", M, replace(base, shadow_sigma_db=4.0, n_sensors=M), trials)

    # Fig. 8-type sweep: sigma=4, M=90, N=441, K=2..6.
    for K in (2, 3, 4, 5, 6):
        print(f"sources K={K}")
        records += _run_setting("n_sources", K, replace(base, shadow_sigma_db=4.0, n_sensors=90, n_sources=K), trials)

    # Fig. 9-type sweep: M=120, N=121, K=3; vary SDU iterations for the
    # four shadow-fading curves used by the paper. Keeping the curves separate in
    # the output avoids silently averaging away the sigma dependence.
    for sigma in (2, 4, 6, 8):
        iter_cfg = replace(base, shadow_sigma_db=float(sigma), n_sensors=120, n_sources=3, grid_points=121)
        sweep = f"sdu_iterations_sigma{sigma}"
        for I in (1, 3, 5, 7, 9):
            print(f"SDU iterations I={I}, sigma={sigma} dB")
            records += _run_setting(sweep, I, iter_cfg, trials, iterations=I)

    summary = _summary(records)
    checks = [
        _trend(summary, "shadow_sigma_db", "increase"),
        _trend(summary, "n_sensors", "decrease"),
        _trend(summary, "n_sources", "increase"),
        *[_trend(summary, f"sdu_iterations_sigma{sigma}", "decrease") for sigma in (2, 4, 6, 8)],
        _sdu_vs_srml(summary, "shadow_sigma_db"),
        _sdu_vs_srml(summary, "n_sensors"),
        _sdu_vs_srml(summary, "n_sources"),
    ]
    return {
        "meta": {
            "paper": "Chu et al., RSS-based Multiple Sources Localization with Unknown Log-normal Shadow Fading",
            "paper_url": PAPER_URL,
            "trials_per_setting": trials,
            "quick_mode": bool(quick),
            "paper_trials": 5000,
            "implementation_note": "Structural reproduction: paper BCS sparse recovery is replaced by non-negative FISTA for Eq. (22); weighted K-means centers, F-W ML, and SDU logic follow the paper.",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summary": summary,
        "paper_alignment_checks": checks,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "multisource_paper")
    args = ap.parse_args()
    trials = args.trials if args.trials is not None else (1 if args.quick else 30)
    result = run(trials, quick=args.quick)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "multisource_paper_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_csv(args.out_dir / "multisource_paper_summary.csv", result["summary"])
    _write_csv(args.out_dir / "multisource_paper_records.csv", result["records"])
    print(json.dumps({"meta": result["meta"], "summary": result["summary"], "paper_alignment_checks": result["paper_alignment_checks"]}, indent=2))
    print(f"Wrote paper-validation study to {args.out_dir}")


if __name__ == "__main__":
    main()
