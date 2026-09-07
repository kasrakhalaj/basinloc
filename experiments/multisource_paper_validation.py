"""Qualitative validation of the Chu et al. multi-source shadow-fading study.

Paper basis: Yueyan Chu et al., "RSS-based Multiple Sources Localization with Unknown
Log-normal Shadow Fading", arXiv:2110.10435 / IEEE TVT 2022.

This experiment intentionally asks whether BasinLoc reproduces the *directions* of the
paper's claims, not whether it reproduces every plotted number.  The paper adopts BCS;
this repository now defaults to an auditable Python reimplementation of the
Tipping--Faul sequential fast marginal-likelihood RVM family.  It is not claimed to be a
line-for-line port of the authors' MATLAB ``BCS_fast_rvm``.  Literal Eq. (23) failures
remain visible rather than being silently rescued.  K-means + weighted averaging,
Fenton-Wilkinson ML, and dictionary updating follow the paper's stated flow.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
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
    MultiSourceScene,
    SparseCandidateError,
    estimate_multisource,
    matched_position_errors,
    relative_rmse,
    sample_scene_latents,
    scene_from_latents,
)
from src.research import json_safe, provenance, snapshot_sources, write_json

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
FIG9_ITERATIONS = (1, 3, 5, 7, 9, 11, 13, 15)


def _seed(*parts: int) -> int:
    ss = np.random.SeedSequence([BASE_SEED, *(int(x) for x in parts)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _one_scene_trial(
    cfg: MultiSourceConfig,
    scene: MultiSourceScene,
    algorithm_seed: int,
    sdu_iterations: int = 7,
) -> dict:
    """Evaluate all methods on one fixed observed scene.

    The scene and algorithm seed are supplied separately so a paired sweep can keep
    the data fixed while changing only the intended experimental factor.
    """
    specs = (
        ("sparse_kmeans", 1, False),
        ("sr_ml", 1, True),
        ("sdu", sdu_iterations, True),
    )
    rows: dict[str, dict] = {}
    for name, iterations, refine in specs:
        try:
            est = estimate_multisource(
                scene.observed_rss_linear,
                scene.sensors,
                cfg,
                iterations=iterations,
                seed=algorithm_seed,
                refine=refine,
            )
        except SparseCandidateError as exc:
            strict_eq23 = exc.selection_mode == "paper_eq23"
            rows[name] = {
                "valid_run": False,
                "status": "sparse_threshold_failure" if strict_eq23 else "sparse_candidate_failure",
                "sparse_failure_reason": str(exc),
                "rrmse": float("nan"),
                "rmse_m": float("nan"),
                "max_error_m": float("nan"),
                "converged": False,
                "objective": float("nan"),
                "estimated_sigma_db": float("nan"),
                "support_size": int(exc.candidate_count),
                "sparse_candidate_count": int(exc.candidate_count),
                "sparse_nonzero_count": int(exc.nonzero_count),
                "sparse_threshold": float(exc.threshold),
                "sparse_solver": exc.solver or cfg.sparse_method,
                "candidate_selection": cfg.candidate_selection,
                "sparse_failed_iteration": exc.iteration,
                "ml_objective_history": [],
                "center_match_history": [],
            }
            continue

        errors = matched_position_errors(scene.sources, est.positions)
        rows[name] = {
            "valid_run": bool(est.converged),
            "status": "ok" if est.converged else "ml_failure",
            "sparse_failure_reason": "",
            "rrmse": relative_rmse(errors, cfg),
            "rmse_m": float(np.sqrt(np.mean(errors**2))),
            "max_error_m": float(np.max(errors)),
            "converged": bool(est.converged),
            "objective": float(est.objective),
            "estimated_sigma_db": float(est.shadow_sigma_db),
            "support_size": int(est.sparse_support_size),
            "sparse_candidate_count": int(est.sparse_support_size),
            "sparse_nonzero_count": int(est.sparse_nonzero_count),
            "sparse_threshold": float(est.sparse_threshold),
            "sparse_solver": cfg.sparse_method,
            "candidate_selection": cfg.candidate_selection,
            "sparse_failed_iteration": None,
            "ml_objective_history": [float(x) for x in est.ml_objective_history],
            "center_match_history": [list(map(int, p)) for p in est.center_match_history],
        }
    return rows


def _run_paired_sweep(
    kind: str,
    settings: list[tuple[float, MultiSourceConfig, int]],
    trials: int,
) -> list[dict]:
    """Run one-factor-at-a-time settings on shared latent scenes.

    For each trial, all values in a sweep are generated from the same latent sensor
    coordinates, source coordinates, powers, and N(0,1) shadow samples.  This gives
    nested sensor/source subsets and exact scene reuse for the SDU-iteration sweep.
    The K-means RNG seed is also shared across values in the same trial.
    """
    if not settings:
        return []
    max_sensors = max(cfg.n_sensors for _, cfg, _ in settings)
    max_sources = max(cfg.n_sources for _, cfg, _ in settings)
    records: list[dict] = []
    for t in range(trials):
        scene_seed = _seed(SWEEP_CODES[kind], 10_001, t)
        algorithm_seed = _seed(SWEEP_CODES[kind], 20_003, t)
        latents = sample_scene_latents(
            max_sensors, max_sources, np.random.default_rng(scene_seed)
        )
        for value, cfg, iterations in settings:
            scene = scene_from_latents(cfg, latents)
            result = _one_scene_trial(cfg, scene, algorithm_seed, iterations)
            for method, metrics in result.items():
                records.append({
                    "sweep": kind,
                    "value": value,
                    "trial": t,
                    "scene_seed": scene_seed,
                    "algorithm_seed": algorithm_seed,
                    "method": method,
                    **metrics,
                })
    return records


def _summary(records: list[dict]) -> list[dict]:
    keys = sorted({(r["sweep"], r["value"], r["method"]) for r in records})
    out = []
    for sweep, value, method in keys:
        rr = [r for r in records if r["sweep"] == sweep and r["value"] == value and r["method"] == method]
        valid = [r for r in rr if bool(r.get("valid_run", True))]
        vals = np.asarray([r["rrmse"] for r in valid], float)
        rmse = np.asarray([r["rmse_m"] for r in valid], float)
        n_total = len(rr)
        n_valid = len(valid)
        out.append({
            "sweep": sweep,
            "value": value,
            "method": method,
            "n_total": n_total,
            "n_valid": n_valid,
            "valid_run_rate": float(n_valid / n_total) if n_total else float("nan"),
            "sparse_threshold_failure_rate": float(
                np.mean([r.get("status") == "sparse_threshold_failure" for r in rr])
            ) if n_total else float("nan"),
            "sparse_candidate_failure_rate": float(
                np.mean([r.get("status") in {"sparse_threshold_failure", "sparse_candidate_failure"} for r in rr])
            ) if n_total else float("nan"),
            "mean_rrmse": float(np.mean(vals)) if n_valid else float("nan"),
            "ensemble_rrmse": float(np.sqrt(np.mean(vals**2))) if n_valid else float("nan"),
            "ensemble_rmse_m": float(np.sqrt(np.mean(rmse**2))) if n_valid else float("nan"),
            "ml_failure_rate": float(np.mean([r.get("status") == "ml_failure" for r in rr])),
            "error_population": "successful trials only; failures remain in rate denominator",
            "median_rrmse": float(np.median(vals)) if n_valid else float("nan"),
            "mean_rmse_m": float(np.mean(rmse)) if n_valid else float("nan"),
            "p90_rmse_m": float(np.percentile(rmse, 90)) if n_valid else float("nan"),
            "convergence_rate_on_valid": float(
                np.mean([r["converged"] for r in valid])
            ) if n_valid else float("nan"),
        })
    return out


def _method_series(summary: list[dict], sweep: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    rows = sorted([r for r in summary if r["sweep"] == sweep and r["method"] == method], key=lambda x: x["value"])
    return np.asarray([r["value"] for r in rows], float), np.asarray([r["ensemble_rrmse"] for r in rows], float)


def _trend(summary: list[dict], sweep: str, expected: str) -> dict:
    x, y = _method_series(summary, sweep, "sdu")
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) >= 2 and np.ptp(x[keep]) > 0 and np.ptp(y[keep]) > 0:
        rho, p = spearmanr(x[keep], y[keep])
        ok = bool(rho > 0) if expected == "increase" else bool(rho < 0)
    else:
        rho, p, ok = float("nan"), float("nan"), None
    return {
        "sweep": sweep,
        "expected": expected,
        "spearman_rho": float(rho),
        "p_value": None,
        "observed_direction_matches_expected": ok,
        "interpretation": "descriptive rank correlation of paired setting summaries, not an inferential test",
    }


def _sdu_vs_srml(records: list[dict], sweep: str) -> dict:
    rows = [r for r in records if r["sweep"] == sweep]
    by = {(r["value"], r["trial"], r["method"]): r for r in rows}
    values = sorted({r["value"] for r in rows})
    improvements = []
    n_pairs = 0
    for v in values:
        pairs = [(by[(v, t, "sr_ml")], by[(v, t, "sdu")])
                 for t in sorted({r["trial"] for r in rows})
                 if (v, t, "sr_ml") in by and (v, t, "sdu") in by]
        pairs = [(a, b) for a, b in pairs if a.get("valid_run", True) and b.get("valid_run", True)
                 and np.isfinite(a["rrmse"]) and np.isfinite(b["rrmse"])]
        n_pairs += len(pairs)
        if pairs:
            improvements.append(float(np.sqrt(np.mean([a["rrmse"]**2 for a, b in pairs]))
                                      - np.sqrt(np.mean([b["rrmse"]**2 for a, b in pairs]))))
    return {
        "sweep": sweep,
        "n_comparable_settings": len(improvements),
        "n_common_successful_pairs": n_pairs,
        "mean_ensemble_rrmse_improvement_srml_minus_sdu": float(np.mean(improvements)) if improvements else float("nan"),
        "population": "common successful trials within each setting; conditional comparison",
        "sdu_better_on_fraction_of_settings": float(np.mean(np.asarray(improvements) > 0)) if improvements else float("nan"),
    }


def _iteration_pairing_checks(records: list[dict]) -> list[dict]:
    """Verify iteration sweeps keep non-SDU baselines exactly paired."""
    out: list[dict] = []
    for sigma in (2, 4, 6, 8):
        sweep = f"sdu_iterations_sigma{sigma}"
        rr = [r for r in records if r["sweep"] == sweep]
        for method in ("sparse_kmeans", "sr_ml"):
            max_spread_rrmse = 0.0
            max_spread_rmse_m = 0.0
            status_invariant = True
            for trial in sorted({r["trial"] for r in rr}):
                vals = [r for r in rr if r["trial"] == trial and r["method"] == method]
                statuses = {r.get("status", "ok") for r in vals}
                status_invariant = status_invariant and len(statuses) <= 1
                rrmse = np.asarray([r["rrmse"] for r in vals if r.get("valid_run", True)], dtype=float)
                rmse_m = np.asarray([r["rmse_m"] for r in vals if r.get("valid_run", True)], dtype=float)
                if len(rrmse):
                    max_spread_rrmse = max(max_spread_rrmse, float(np.ptp(rrmse)))
                    max_spread_rmse_m = max(max_spread_rmse_m, float(np.ptp(rmse_m)))
            out.append({
                "sweep": sweep,
                "method": method,
                "max_within_trial_rrmse_spread_across_I": max_spread_rrmse,
                "max_within_trial_rmse_m_spread_across_I": max_spread_rmse_m,
                "paired_status_invariant": bool(status_invariant),
                "paired_baseline_invariant": bool(
                    status_invariant
                    and max_spread_rrmse <= 1e-15
                    and max_spread_rmse_m <= 1e-9
                ),
            })
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(json_safe(rows))


def run(
    trials: int,
    *,
    quick: bool = False,
    sparse_method: str = "bcs_fast_rvm",
    candidate_selection: str = "paper_eq23",
    ml_bounds_mode: str = "generation_box",
) -> dict:
    # Quick mode is a smoke/trend check, not a numerical paper reproduction.
    # Lower inner iteration caps keep it interactive while preserving the same model
    # and sweep structure.
    base = (
        MultiSourceConfig(
            sparse_method=sparse_method,
            candidate_selection=candidate_selection,
            ml_bounds_mode=ml_bounds_mode,
            bcs_max_iter=80,
            fista_max_iter=500,
            ml_max_iter=120,
        )
        if quick
        else MultiSourceConfig(
            sparse_method=sparse_method,
            candidate_selection=candidate_selection,
            ml_bounds_mode=ml_bounds_mode,
        )
    )
    records: list[dict] = []
    started = time.perf_counter()

    # Fig. 4-type sweep: M=90, N=441, K=3, sigma=2..10 dB.
    # All sigma values share geometry, powers, and the same standard-normal
    # shadow samples within a trial; only the sigma multiplier changes.
    shadow_settings = []
    for sigma in (2, 4, 6, 8, 10):
        print(f"shadow sigma={sigma} dB")
        shadow_settings.append((float(sigma), replace(base, shadow_sigma_db=float(sigma)), 7))
    records += _run_paired_sweep("shadow_sigma_db", shadow_settings, trials)

    # Fig. 6-type sweep: sigma=4, K=3, N=441, M=60..140.
    # Sensor sets are nested prefixes of one 140-sensor latent realization.
    sensor_settings = []
    for M in (60, 80, 100, 120, 140):
        print(f"sensors M={M}")
        sensor_settings.append((float(M), replace(base, shadow_sigma_db=4.0, n_sensors=M), 7))
    records += _run_paired_sweep("n_sensors", sensor_settings, trials)

    # Fig. 8-type sweep: sigma=4, M=90, N=441, K=2..6.
    # Source positions/powers are nested prefixes of one six-source realization.
    source_settings = []
    for K in (2, 3, 4, 5, 6):
        print(f"sources K={K}")
        source_settings.append((float(K), replace(base, shadow_sigma_db=4.0, n_sensors=90, n_sources=K), 7))
    records += _run_paired_sweep("n_sources", source_settings, trials)

    # Fig. 9-type sweep: M=120, N=121, K=3. For a fixed sigma/trial, every
    # iteration count uses the *exact same observed scene* and K-means seed.
    # Therefore sparse_kmeans and SR-ML must be identical across I by construction;
    # only the number of SDU dictionary-update iterations is allowed to change.
    for sigma in (2, 4, 6, 8):
        iter_cfg = replace(base, shadow_sigma_db=float(sigma), n_sensors=120, n_sources=3, grid_points=121)
        sweep = f"sdu_iterations_sigma{sigma}"
        iter_settings = []
        for I in FIG9_ITERATIONS:
            print(f"SDU iterations I={I}, sigma={sigma} dB")
            iter_settings.append((float(I), iter_cfg, I))
        records += _run_paired_sweep(sweep, iter_settings, trials)

    summary = _summary(records)
    checks = [
        _trend(summary, "shadow_sigma_db", "increase"),
        _trend(summary, "n_sensors", "decrease"),
        _trend(summary, "n_sources", "increase"),
        *[_trend(summary, f"sdu_iterations_sigma{sigma}", "decrease") for sigma in (2, 4, 6, 8)],
        _sdu_vs_srml(records, "shadow_sigma_db"),
        _sdu_vs_srml(records, "n_sensors"),
        _sdu_vs_srml(records, "n_sources"),
    ]
    return {
        "meta": {
            "provenance": provenance(ROOT),
            "base_config": asdict(base),
            "paper": "Chu et al., RSS-based Multiple Sources Localization with Unknown Log-normal Shadow Fading",
            "paper_url": PAPER_URL,
            "trials_per_setting": trials,
            "quick_mode": bool(quick),
            "sparse_method": sparse_method,
            "candidate_selection": candidate_selection,
            "ml_bounds_mode": ml_bounds_mode,
            "paper_trials": 5000,
            "implementation_note": (
                "Audited strict reproduction: reference-style BCS followed by literal Eq. (23) "
                "with MATLAB N-1 std and no fallback."
                if candidate_selection == "paper_eq23"
                else "Experimental reproduction variant: reference-style BCS followed by positive "
                "spatial-NMS candidate pooling before the same K-means / weighted-center / ML / SDU stages."
            ),
            "sparse_failure_policy": (
                "Eq. (23) failures are recorded as invalid runs and remain in the denominator; they are never silently rescued."
                if candidate_selection == "paper_eq23"
                else "Spatial-NMS never fabricates missing positive peaks; fewer than K peaks are recorded as invalid runs."
            ),
            "pairing_note": "One-factor-at-a-time paired sweeps: values within each trial share latent geometry/powers/shadow-normal samples; sensor/source sweeps use nested subsets; SDU-iteration sweeps reuse the exact observed scene and algorithm seed.",
            "ml_constraint_note": (
                "Paper Eq.12 prints only ROI constraints on source coordinates. generation_box "
                "also bounds P and sigma to the simulation-generation ranges [2000,4000] mW "
                "and [2,12] dB for historical numerical stability; positive_only removes those "
                "generation boxes while retaining the physical positivity domain."
            ),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summary": summary,
        "paper_alignment_checks": checks,
        "pairing_checks": _iteration_pairing_checks(records),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--sparse-method", choices=("bcs_fast_rvm", "bcs_em", "fista"), default="bcs_fast_rvm")
    ap.add_argument(
        "--candidate-selection",
        choices=("paper_eq23", "spatial_nms"),
        default="paper_eq23",
        help="strict published Eq.23 or explicit experimental spatial peak pooling",
    )
    ap.add_argument(
        "--ml-bounds-mode",
        choices=("generation_box", "positive_only"),
        default="generation_box",
        help="ML parameter-domain audit; default preserves historical reproduction behavior",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "multisource_paper")
    args = ap.parse_args()
    trials = args.trials if args.trials is not None else (1 if args.quick else 30)
    if trials <= 0:
        raise ValueError("trials must be positive")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("choose an empty output directory to preserve previous results")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_info = snapshot_sources(ROOT, args.out_dir)
    result = run(
        trials,
        quick=args.quick,
        sparse_method=args.sparse_method,
        candidate_selection=args.candidate_selection,
        ml_bounds_mode=args.ml_bounds_mode,
    )
    result["meta"]["provenance"] = source_info
    write_json(args.out_dir / "multisource_paper_validation.json", result)
    _write_csv(args.out_dir / "multisource_paper_summary.csv", result["summary"])
    _write_csv(args.out_dir / "multisource_paper_records.csv", result["records"])
    print(json.dumps(json_safe({
        "meta": result["meta"],
        "summary": result["summary"],
        "paper_alignment_checks": result["paper_alignment_checks"],
        "pairing_checks": result["pairing_checks"],
    }), indent=2, allow_nan=False))
    print(f"Wrote paper-validation study to {args.out_dir}")


if __name__ == "__main__":
    main()
