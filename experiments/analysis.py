"""Experiment harness behind docs/ANALYSIS.md.

Every number, table and claim in the analysis document is produced here, so the
document can be audited or regenerated without trusting prose::

    python experiments/analysis.py            # full run
    python experiments/analysis.py --quick    # reduced trial counts, for smoke-testing

Results are written to ``experiments/results.json``.

The experiments are organised as theory-vs-measurement pairs wherever a closed-form
prediction exists (mode-3 NLOS bias, mode-4 information loss, CRLB scaling laws), so a
disagreement between the two is visible rather than hidden behind a single summary
statistic.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anchors import anchor_geometry_summary, generate_anchors, generate_target
from src.candidates import evaluate_costs, generate_candidates, prescreen
from src.clustering import check_basin_consistency, cluster_candidates, polish
from src.crlb import (
    SingularFIMError,
    range_crlb,
    range_fim_augmented,
    range_fim_position,
    rssi_crlb,
    rssi_fim_position,
)
from src.geometry import DEFAULT_GEO, GeoConfig
from src.pipeline import run_pipeline
from src.propagation import (
    MeasurementConfig,
    RangeParams,
    RssiParams,
    simulate_range_measurements,
    simulate_rssi_measurements,
)
from src.solver import ALL_MODES, MODE_LABELS, SolverConfig, solve_localization

# -- Fixed reference scenario ---------------------------------------------------
GEO = DEFAULT_GEO
P_TRUE = np.array([1200.0, -3400.0])
ANCHOR_SEED = 123
N_ANCHORS = 10
SIGMA_DB, BETA, P0_DBM = 6.0, 3.0, -30.0
SIGMA_D = 30.0
JITTER_M = 300.0

# @@APPEND@@


def _cfgs(b_true: float = 0.0, sigma_db: float = SIGMA_DB, sigma_d: float = SIGMA_D):
    rssi = RssiParams(p0_dbm=P0_DBM, beta=BETA, sigma_db=sigma_db)
    rng_p = RangeParams(sigma_d_m=sigma_d, b_true_m=b_true)
    return rssi, rng_p, MeasurementConfig(rssi=rssi, range_=rng_p)


def _measure(mode, p_true, anchors, rssi, rng_p, rng):
    if mode in (1, 2):
        return simulate_rssi_measurements(p_true, anchors, rssi, rng)
    return simulate_range_measurements(p_true, anchors, rng_p, rng)


# =============================================================================
# Experiment 1 - Estimator efficiency: empirical RMSE vs the CRLB
# =============================================================================

def exp1_efficiency(n_trials: int) -> dict:
    """Monte Carlo RMSE against the analytic bound, all four modes.

    The CRLB is a *local* bound on *unbiased* estimators. Starts are jittered around
    truth so this measures estimator efficiency, not global convergence - those are
    separate questions and Experiment 4 handles the second one.

    Pairing: the RNG is seeded by *data type*, not by mode, so modes 1 and 2 see
    identical RSSI realizations and modes 3 and 4 see identical range realizations
    (the per-trial draw counts match, so the streams stay aligned). The
    constrained-vs-unconstrained contrast - the comparison this project exists to make -
    is therefore paired, and any difference between the two is attributable to the extra
    estimated parameter rather than to noise luck.
    """
    anchors = generate_anchors(N_ANCHORS, GEO, seed=ANCHOR_SEED)
    out = {}

    for b_true in (0.0, 40.0):
        rssi, rng_p, meas = _cfgs(b_true=b_true)
        for mode in ALL_MODES:
            cfg = SolverConfig(mode=mode, geo=GEO)
            rng = np.random.default_rng(20000 + (0 if mode in (1, 2) else 1))
            errs, dxy, nuis, n_conv = [], [], [], 0

            for _ in range(n_trials):
                z = _measure(mode, P_TRUE, anchors, rssi, rng_p, rng)
                x0 = P_TRUE + rng.normal(0.0, JITTER_M, 2)
                r = solve_localization(z, anchors, cfg, meas, x0=x0)
                if not r.converged:
                    continue
                n_conv += 1
                errs.append(float(np.linalg.norm(r.position - P_TRUE)))
                dxy.append(r.position - P_TRUE)
                if r.params:
                    nuis.append(r.params)

            errs = np.array(errs)
            dxy = np.array(dxy).reshape(-1, 2)
            if len(errs) < 2:
                # Nothing converged (or too little to compute a variance). Record the
                # failure explicitly rather than emitting NaNs that read like results.
                out[f"b{int(b_true)}_mode{mode}"] = dict(
                    mode=mode, label=MODE_LABELS[mode], b_true=b_true,
                    n_trials=n_trials, n_converged=n_conv, failed=True,
                )
                continue
            crlb = (
                rssi_crlb(P_TRUE, anchors, SIGMA_DB, BETA, joint_p0_beta=(mode == 2))
                if mode in (1, 2)
                else range_crlb(P_TRUE, anchors, SIGMA_D, joint_bias=(mode == 4))
            )
            rmse = float(np.sqrt(np.mean(errs**2)))
            bias = dxy.mean(axis=0)

            # Is the mean error significantly non-zero? Per-axis one-sample t-test.
            # This is what separates "biased estimator" from "unlucky noise draw":
            # a large bias with p ~ 0 is model misspecification, not sampling scatter.
            tt = [stats.ttest_1samp(dxy[:, k], 0.0) for k in (0, 1)]
            t_stats = [float(t[0]) for t in tt]
            p_vals = [float(t[1]) for t in tt]

            out[f"b{int(b_true)}_mode{mode}"] = dict(
                mode=mode, label=MODE_LABELS[mode], b_true=b_true,
                n_trials=n_trials, n_converged=n_conv,
                rmse_m=rmse,
                crlb_m=float(crlb.rmse_bound_m),
                efficiency=float(rmse / crlb.rmse_bound_m),
                bias_e=float(bias[0]), bias_n=float(bias[1]),
                bias_mag=float(np.linalg.norm(bias)),
                std_e=float(dxy[:, 0].std(ddof=1)), std_n=float(dxy[:, 1].std(ddof=1)),
                crlb_std_e=float(crlb.std_bounds_m[0]),
                crlb_std_n=float(crlb.std_bounds_m[1]),
                bias_t=t_stats, bias_p=p_vals,
                median_err=float(np.median(errs)),
                p95_err=float(np.percentile(errs, 95)),
                nuisance_mean={
                    k: float(np.mean([d[k] for d in nuis])) for k in (nuis[0] if nuis else {})
                },
                nuisance_std={
                    k: float(np.std([d[k] for d in nuis], ddof=1)) for k in (nuis[0] if nuis else {})
                },
                crlb_cond=float(crlb.condition_number),
            )
    return out


# =============================================================================
# Experiment 2 - The NLOS bias law: does mode 3's error match theory?
# =============================================================================

def exp2_nlos_law(n_trials: int) -> dict:
    """Sweep b_true and compare mode 3's bias against its closed-form prediction.

    Theory: with a common additive bias b on every range, the least-squares position
    must move so the residuals re-balance. Write p = p_true + dp and linearize
    d_i(p) ~ d_i(p_true) + H_i . dp, where H_i = (p - a_i)/d_i is the unit bearing from
    anchor i to the target. Ignoring noise the residual is r_i = b - H_i . dp, and
    minimizing sum r_i^2 gives the normal equations H^T H dp = b H^T 1, hence

        dp/db = (H^T H)^{-1} H^T 1

    so the predicted bias magnitude is ||dp/db|| * b, growing *linearly* in b. The
    direction H^T 1 is the sum of the unit vectors pointing from each anchor toward the
    target, which points away from the anchor cloud - i.e. the estimate is pushed
    outward, which is exactly how a position shift mimics a uniform range inflation.
    Mode 4, which estimates b explicitly, should show no such trend.
    """
    anchors = generate_anchors(N_ANCHORS, GEO, seed=ANCHOR_SEED)
    deltas = P_TRUE[None, :] - anchors
    d = np.linalg.norm(deltas, axis=1)
    H = deltas / d[:, None]                       # unit bearings, (N, 2)
    sensitivity = np.linalg.solve(H.T @ H, H.T @ np.ones(len(anchors)))
    predicted_slope = float(np.linalg.norm(sensitivity))

    rows = []
    for b_true in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        rssi, rng_p, meas = _cfgs(b_true=b_true)
        entry = {"b_true": b_true}
        for mode in (3, 4):
            cfg = SolverConfig(mode=mode, geo=GEO)
            # Same seed for both modes at a given b_true: modes 3 and 4 see identical
            # measurements and identical starting points, so the bias difference between
            # them is caused by the model, not by noise luck. Paired by construction.
            rng = np.random.default_rng(31000 + int(b_true))
            dxy, bhat = [], []
            for _ in range(n_trials):
                z = simulate_range_measurements(P_TRUE, anchors, rng_p, rng)
                r = solve_localization(
                    z, anchors, cfg, meas, x0=P_TRUE + rng.normal(0, JITTER_M, 2)
                )
                if r.converged:
                    dxy.append(r.position - P_TRUE)
                    if "b" in r.params:
                        bhat.append(r.params["b"])
            dxy = np.array(dxy).reshape(-1, 2)
            if len(dxy) < 2:
                entry[f"mode{mode}"] = dict(failed=True)
                continue
            bias = dxy.mean(axis=0)
            entry[f"mode{mode}"] = dict(
                bias_mag=float(np.linalg.norm(bias)),
                bias_e=float(bias[0]), bias_n=float(bias[1]),
                rmse=float(np.sqrt(np.mean(np.sum(dxy**2, axis=1)))),
                b_hat_mean=float(np.mean(bhat)) if bhat else None,
                b_hat_std=float(np.std(bhat, ddof=1)) if bhat else None,
            )
        entry["predicted_mode3_bias"] = predicted_slope * b_true
        entry["predicted_bias_vector"] = [float(v * b_true) for v in sensitivity]
        # Angle between predicted and measured bias direction. A matching magnitude
        # with a mismatched direction would be coincidence, not confirmation.
        m3 = entry.get("mode3", {})
        if b_true > 0 and not m3.get("failed") and m3.get("bias_mag", 0) > 1e-9:
            meas_v = np.array([m3["bias_e"], m3["bias_n"]])
            pred_v = sensitivity * b_true
            cos = float(
                meas_v @ pred_v / (np.linalg.norm(meas_v) * np.linalg.norm(pred_v))
            )
            entry["bias_direction_cos"] = cos
            entry["bias_direction_deg"] = float(
                np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))
            )
        rows.append(entry)

    # Fit the measured mode-3 bias against b_true to recover the empirical slope.
    ok = [r for r in rows if not r["mode3"].get("failed")]
    bs = np.array([r["b_true"] for r in ok])
    meas_bias = np.array([r["mode3"]["bias_mag"] for r in ok])
    slope, intercept, rval, pval, stderr = stats.linregress(bs, meas_bias)

    return dict(
        rows=rows,
        predicted_slope=predicted_slope,
        measured_slope=float(slope),
        intercept=float(intercept),
        r_squared=float(rval**2),
        slope_stderr=float(stderr),
        sensitivity_vector=[float(v) for v in sensitivity],
    )


# =============================================================================
# Experiment 3 - Information geometry: the price of a nuisance parameter
# =============================================================================

def exp3_information_price() -> dict:
    """Quantify the CRLB inflation from augmentation, and explain it via Schur.

    For theta = (p, nu), the position block of the full inverse is
    inv(F_pp - F_pn inv(F_nn) F_np). The subtracted term is the information the
    nuisance parameter consumes. This measures that term directly across many random
    geometries, and relates it to how well the nuisance direction is separated from
    the position directions.
    """
    range_rows, rssi_rows = [], []

    for seed in range(60):
        anchors = generate_anchors(N_ANCHORS, GEO, seed=1000 + seed)
        p = generate_target(GEO, seed=2000 + seed)
        try:
            # -- Range: nuisance = b, gradient is the constant 1 vector -----
            f_pos = range_fim_position(p, anchors, SIGMA_D)
            f_aug = range_fim_augmented(p, anchors, SIGMA_D)
            c_pos = range_crlb(p, anchors, SIGMA_D, joint_bias=False)
            c_aug = range_crlb(p, anchors, SIGMA_D, joint_bias=True)

            F_pp, F_pn, F_nn = f_aug[:2, :2], f_aug[:2, 2:], f_aug[2:, 2:]
            lost = F_pn @ np.linalg.solve(F_nn, F_pn.T)
            # The augmented FIM's position block must be *identical* to the
            # position-only FIM - augmentation adds rows/columns, it does not change
            # what is already there. All the loss comes from the Schur correction.
            block_match = float(np.max(np.abs(F_pp - f_pos)))

            deltas = p[None, :] - anchors
            d = np.linalg.norm(deltas, axis=1)
            H = deltas / d[:, None]
            ones = np.ones(len(anchors)) / np.sqrt(len(anchors))
            # cos of the angle between the nuisance direction and the position
            # column space: how confusable "everything got farther" is with "I moved".
            proj = H @ np.linalg.solve(H.T @ H, H.T @ ones)
            alignment = float(np.linalg.norm(proj))

            range_rows.append(dict(
                seed=seed,
                bound_pos=float(c_pos.rmse_bound_m),
                bound_aug=float(c_aug.rmse_bound_m),
                inflation=float(c_aug.rmse_bound_m / c_pos.rmse_bound_m),
                alignment=alignment,
                info_retained=float(np.trace(F_pp - lost) / np.trace(F_pp)),
                fim_block_match=float(block_match),
                gdop=float(anchor_geometry_summary(anchors, p)["gdop_proxy"]),
                cond_pos=float(c_pos.condition_number),
                cond_aug=float(c_aug.condition_number),
            ))

            # -- RSSI: nuisance = (P0, beta) --------------------------------
            cr_pos = rssi_crlb(p, anchors, SIGMA_DB, BETA, joint_p0_beta=False)
            cr_aug = rssi_crlb(p, anchors, SIGMA_DB, BETA, joint_p0_beta=True)
            rssi_rows.append(dict(
                seed=seed,
                bound_pos=float(cr_pos.rmse_bound_m),
                bound_aug=float(cr_aug.rmse_bound_m),
                inflation=float(cr_aug.rmse_bound_m / cr_pos.rmse_bound_m),
                cond_aug=float(cr_aug.condition_number),
                gdop=float(anchor_geometry_summary(anchors, p)["gdop_proxy"]),
            ))
        except SingularFIMError:
            continue

    def summarize(rows, key="inflation"):
        v = np.array([r[key] for r in rows])
        return dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                    min=float(v.min()), max=float(v.max()), std=float(v.std(ddof=1)))

    al = np.array([r["alignment"] for r in range_rows])
    infl = np.array([r["inflation"] for r in range_rows])
    rho_r, rho_p = stats.pearsonr(al, infl)

    return dict(
        range_rows=range_rows, rssi_rows=rssi_rows,
        range_inflation=summarize(range_rows),
        rssi_inflation=summarize(rssi_rows),
        alignment_vs_inflation_r=float(rho_r),
        alignment_vs_inflation_p=float(rho_p),
        max_fim_block_mismatch=float(max(r["fim_block_match"] for r in range_rows)),
        rssi_cond=summarize(rssi_rows, "cond_aug"),
    )


# =============================================================================
# Experiment 4 - Is the landscape actually multimodal? (the MLSL premise)
# =============================================================================

def exp4_landscape(n_starts: int) -> dict:
    """Does the objective have multiple basins? MLSL is only justified if it does.

    Two probes: (a) solve from many scattered starts and count distinct converged
    optima; (b) evaluate the objective on a grid and count strict local minima. If
    both say "one basin", the clustering machinery is insurance rather than necessity,
    and the honest thing is to say so.
    """
    anchors = generate_anchors(N_ANCHORS, GEO, seed=ANCHOR_SEED)
    out = {}

    for b_true in (0.0, 40.0):
        rssi, rng_p, meas = _cfgs(b_true=b_true)
        for mode in ALL_MODES:
            cfg = SolverConfig(mode=mode, geo=GEO)
            rng = np.random.default_rng(4100 + mode)
            z = _measure(mode, P_TRUE, anchors, rssi, rng_p, rng)

            # (a) multistart from scattered points across the whole box
            starts = generate_candidates(n_starts, GEO, seed=77)
            finals, objs, n_conv = [], [], 0
            for s in starts:
                r = solve_localization(z, anchors, cfg, meas, x0=s)
                if r.converged:
                    n_conv += 1
                    finals.append(r.position)
                    objs.append(r.objective)
            finals = np.array(finals)

            reps, rep_obj = [], []
            for pos, ob in zip(finals, objs):
                if not any(np.linalg.norm(pos - r) <= 1.0 for r in reps):
                    reps.append(pos)
                    rep_obj.append(ob)

            # (b) grid scan for strict local minima of the raw objective
            n_grid = 160
            gx = np.linspace(*GEO.bounds[:2], n_grid)
            gy = np.linspace(*GEO.bounds[2:], n_grid)
            GX, GY = np.meshgrid(gx, gy)
            pts = np.column_stack([GX.ravel(), GY.ravel()])
            costs = evaluate_costs(pts, z, anchors, cfg, meas).reshape(n_grid, n_grid)
            mins = (costs == ndimage.minimum_filter(costs, size=3, mode="nearest"))
            # Zero the border: "nearest" padding makes every edge cell compare against
            # a copy of itself, so edge cells trivially satisfy the minimum test. This
            # is a non-strict test (a flat plateau would register), but the objective
            # is a smooth sum of squares in floating point, so exact ties interior to
            # the domain are not a practical concern. Grid resolution is the real
            # limitation and is reported alongside the count.
            mins[0, :] = mins[-1, :] = mins[:, 0] = mins[:, -1] = False
            n_local = int(mins.sum())

            out[f"b{int(b_true)}_mode{mode}"] = dict(
                mode=mode, label=MODE_LABELS[mode], b_true=b_true,
                n_starts=n_starts, n_converged=n_conv,
                n_distinct_optima=len(reps),
                spread_m=float(np.max(np.linalg.norm(finals - finals[0], axis=1))) if len(finals) else None,
                best_obj=float(min(objs)) if objs else None,
                worst_obj=float(max(objs)) if objs else None,
                distinct_positions=[[float(x) for x in r] for r in reps[:6]],
                grid_local_minima=n_local,
                grid_resolution_m=float(gx[1] - gx[0]),
            )
    return out


# =============================================================================
# Experiment 5 - Does the pipeline's screening + clustering actually pay?
# =============================================================================

def exp5_pipeline_value(n_reps: int) -> dict:
    """Compare pipeline variants against brute-force multistart on equal footing.

    Cost is counted in IPOPT solves, which dominate runtime. The question is whether
    3 solves seeded by clustering match 30 solves seeded by nothing.
    """
    anchors = generate_anchors(N_ANCHORS, GEO, seed=ANCHOR_SEED)
    variants = {}

    for b_true in (0.0, 40.0):
        rssi, rng_p, meas = _cfgs(b_true=b_true)
        for mode in ALL_MODES:
            cfg = SolverConfig(mode=mode, geo=GEO)
            rows = {k: [] for k in ("pipeline", "no_polish", "brute30", "single_centroid", "random1")}
            times = {k: [] for k in rows}

            for rep in range(n_reps):
                rng = np.random.default_rng(5200 + rep)
                z = _measure(mode, P_TRUE, anchors, rssi, rng_p, rng)

                t0 = time.perf_counter()
                res = run_pipeline(z, anchors, cfg, meas, P_TRUE, seed=rep, run_basin_check=False)
                times["pipeline"].append(time.perf_counter() - t0)
                rows["pipeline"].append(res.best_error_m)

                t0 = time.perf_counter()
                res_np = run_pipeline(z, anchors, cfg, meas, P_TRUE, seed=rep,
                                      polish_centroids=False, run_basin_check=False)
                times["no_polish"].append(time.perf_counter() - t0)
                rows["no_polish"].append(res_np.best_error_m)

                # Brute force: solve from all 30 survivors.
                t0 = time.perf_counter()
                cand = prescreen(z, anchors, cfg, meas, seed=rep)
                sols = [solve_localization(z, anchors, cfg, meas, x0=p) for p in cand.survivors]
                ok = [s for s in sols if s.converged]
                best = min(ok, key=lambda s: s.objective) if ok else None
                times["brute30"].append(time.perf_counter() - t0)
                rows["brute30"].append(best.error_vs(P_TRUE) if best else np.nan)

                # One solve from the mean of all survivors.
                t0 = time.perf_counter()
                one = solve_localization(z, anchors, cfg, meas, x0=cand.survivors.mean(axis=0))
                times["single_centroid"].append(time.perf_counter() - t0)
                rows["single_centroid"].append(one.error_vs(P_TRUE) if one.converged else np.nan)

                # One solve from a single random point - the naive baseline.
                t0 = time.perf_counter()
                rnd = solve_localization(
                    z, anchors, cfg, meas, x0=GEO.sample_uniform(1, rng)[0]
                )
                times["random1"].append(time.perf_counter() - t0)
                rows["random1"].append(rnd.error_vs(P_TRUE) if rnd.converged else np.nan)

            variants[f"b{int(b_true)}_mode{mode}"] = {
                "mode": mode, "label": MODE_LABELS[mode], "b_true": b_true,
                "n_reps": n_reps,
                **{
                    k: dict(
                        median_err=float(np.nanmedian(v)),
                        mean_err=float(np.nanmean(v)),
                        p90_err=float(np.nanpercentile(v, 90)),
                        n_fail=int(np.sum(np.isnan(v))),
                        mean_time_s=float(np.mean(times[k])),
                    )
                    for k, v in rows.items()
                },
            }
    return variants


# =============================================================================
# Experiment 6 - The RSSI/range gap, and how bounds scale
# =============================================================================

def exp6_scaling() -> dict:
    """Test the predicted scaling laws for both bounds.

    Theory: linearizing the log-distance model gives an equivalent ranging std of
    sigma_equiv(d) = d * sigma * ln(10) / (10 * beta), i.e. RSSI's effective ranging
    error is *proportional to distance*, whereas true ranging error is not. Four
    consequences are tested here:
      (a) the RSSI bound grows linearly with box size; the range bound is scale-free;
      (b) both bounds fall as N^-0.5 with anchor count;
      (c) both bounds are exactly linear in their respective noise scale;
      (d) the RSSI position FIM is *identical* to a range FIM built with per-anchor
          sigma_equiv - the strongest form of the claim, checked to round-off.
    """
    def bounds_for(extent_m, n_anchors=N_ANCHORS, sigma_db=SIGMA_DB, sigma_d=SIGMA_D, seed=7):
        geo = GeoConfig(extent_e_m=extent_m, extent_n_m=extent_m)
        a = generate_anchors(n_anchors, geo, seed=seed)
        p = generate_target(geo, seed=seed + 1)
        return (
            float(rssi_crlb(p, a, sigma_db, BETA).rmse_bound_m),
            float(range_crlb(p, a, sigma_d).rmse_bound_m),
            float(np.mean(np.linalg.norm(a - p, axis=1))),
        )

    # (a) extent sweep, averaged over seeds to suppress geometry luck
    extents = [2_000, 5_000, 10_000, 20_000, 40_000]
    extent_rows = []
    for e in extents:
        rs, rg, dd = [], [], []
        for s in range(12):
            try:
                a, b, m = bounds_for(e, seed=100 + s)
                rs.append(a); rg.append(b); dd.append(m)
            except SingularFIMError:
                continue
        extent_rows.append(dict(extent_m=e, rssi=float(np.mean(rs)),
                                range=float(np.mean(rg)), mean_dist=float(np.mean(dd))))

    lr_rssi = stats.linregress([r["extent_m"] for r in extent_rows],
                               [r["rssi"] for r in extent_rows])
    lr_range = stats.linregress([r["extent_m"] for r in extent_rows],
                                [r["range"] for r in extent_rows])

    # (b) anchor-count sweep: expect bound ~ N^-0.5
    counts = [4, 6, 8, 10, 14, 20, 30]
    count_rows = []
    for n in counts:
        rs, rg = [], []
        for s in range(12):
            try:
                a, b, _ = bounds_for(20_000, n_anchors=n, seed=200 + s)
                rs.append(a); rg.append(b)
            except SingularFIMError:
                continue
        count_rows.append(dict(n=n, rssi=float(np.mean(rs)), range=float(np.mean(rg))))

    log_n = np.log([r["n"] for r in count_rows])
    exp_rssi = stats.linregress(log_n, np.log([r["rssi"] for r in count_rows]))
    exp_range = stats.linregress(log_n, np.log([r["range"] for r in count_rows]))

    # (c) noise-scale sweep: both bounds must be exactly proportional to their sigma,
    # since sigma enters the FIM only as an overall 1/sigma^2 factor.
    sigma_rows = []
    for f in (0.5, 1.0, 2.0, 4.0):
        r_db, r_m, _ = bounds_for(20_000, sigma_db=SIGMA_DB * f, sigma_d=SIGMA_D * f,
                                  seed=ANCHOR_SEED)
        sigma_rows.append(dict(factor=f, sigma_db=SIGMA_DB * f, sigma_d=SIGMA_D * f,
                               rssi=r_db, range=r_m))
    base = sigma_rows[1]
    sigma_linearity_max_dev = max(
        max(abs(r["rssi"] / (base["rssi"] * r["factor"]) - 1.0),
            abs(r["range"] / (base["range"] * r["factor"]) - 1.0))
        for r in sigma_rows
    )

    # (d) the sigma_equiv identity, checked directly
    geo = GeoConfig()
    a = generate_anchors(N_ANCHORS, geo, seed=ANCHOR_SEED)
    d = np.linalg.norm(a - P_TRUE, axis=1)
    sigma_equiv = d * SIGMA_DB * np.log(10.0) / (10.0 * BETA)
    # Direct check: an RSSI FIM must equal a range FIM whose per-anchor sigma is
    # sigma_equiv. Build the latter by hand and compare.
    deltas = P_TRUE[None, :] - a
    H = deltas / d[:, None]
    fim_equiv = (H / sigma_equiv[:, None]).T @ (H / sigma_equiv[:, None])
    fim_rssi = rssi_fim_position(P_TRUE, a, SIGMA_DB, BETA)
    rel_err = float(np.max(np.abs(fim_equiv - fim_rssi)) / np.max(np.abs(fim_rssi)))

    return dict(
        extent_rows=extent_rows,
        rssi_extent_slope=float(lr_rssi.slope), rssi_extent_r2=float(lr_rssi.rvalue**2),
        range_extent_slope=float(lr_range.slope), range_extent_r2=float(lr_range.rvalue**2),
        count_rows=count_rows,
        rssi_count_exponent=float(exp_rssi.slope), rssi_count_r2=float(exp_rssi.rvalue**2),
        range_count_exponent=float(exp_range.slope), range_count_r2=float(exp_range.rvalue**2),
        sigma_rows=sigma_rows,
        sigma_linearity_max_dev=float(sigma_linearity_max_dev),
        sigma_equiv_mean=float(np.mean(sigma_equiv)),
        sigma_equiv_frac_of_dist=float(SIGMA_DB * np.log(10.0) / (10.0 * BETA)),
        fim_identity_rel_err=rel_err,
        mean_anchor_dist=float(np.mean(d)),
    )


# =============================================================================
# Experiment 7 - Does the clustering proxy hold? (basin consistency)
# =============================================================================

def exp7_clustering(n_reps: int) -> dict:
    """How often does Euclidean K-means group points the landscape separates?

    This is the honest audit of the project's central simplification.
    """
    anchors = generate_anchors(N_ANCHORS, GEO, seed=ANCHOR_SEED)
    out = {}

    for b_true in (0.0, 40.0):
        rssi, rng_p, meas = _cfgs(b_true=b_true)
        for mode in ALL_MODES:
            cfg = SolverConfig(mode=mode, geo=GEO)
            n_clusters = n_incons = 0
            devs, sils, spreads = [], [], []

            for rep in range(n_reps):
                rng = np.random.default_rng(6300 + rep)
                z = _measure(mode, P_TRUE, anchors, rssi, rng_p, rng)
                cand = prescreen(z, anchors, cfg, meas, seed=rep)
                cl = cluster_candidates(cand.survivors, seed=rep)
                sols = polish(cl.centroids, z, anchors, cfg, meas)
                checks = check_basin_consistency(
                    cand.survivors, cl, sols, z, anchors, cfg, meas
                )
                if cl.silhouette is not None:
                    sils.append(cl.silhouette)
                for c in checks:
                    if c.n_probes == 0:
                        continue
                    n_clusters += 1
                    if not c.consistent:
                        n_incons += 1
                    if np.isfinite(c.max_deviation_m):
                        devs.append(c.max_deviation_m)
                pos = np.array([s.position for s in sols if s.converged])
                if len(pos) > 1:
                    spreads.append(float(np.max(np.linalg.norm(pos - pos[0], axis=1))))

            out[f"b{int(b_true)}_mode{mode}"] = dict(
                mode=mode, label=MODE_LABELS[mode], b_true=b_true,
                n_clusters_checked=n_clusters,
                n_inconsistent=n_incons,
                inconsistency_rate=float(n_incons / n_clusters) if n_clusters else None,
                median_deviation_m=float(np.median(devs)) if devs else None,
                p90_deviation_m=float(np.percentile(devs, 90)) if devs else None,
                max_deviation_m=float(np.max(devs)) if devs else None,
                mean_silhouette=float(np.mean(sils)) if sils else None,
                median_final_spread_m=float(np.median(spreads)) if spreads else None,
            )
    return out


# =============================================================================

def _denan(obj):
    """Recursively replace non-finite floats with None so the JSON stays valid."""
    if isinstance(obj, dict):
        return {k: _denan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_denan(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the basinloc analysis experiments.")
    ap.add_argument("--quick", action="store_true", help="reduced trial counts")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = ap.parse_args()

    q = args.quick
    t_start = time.perf_counter()
    results = {}

    steps = [
        ("exp1_efficiency", lambda: exp1_efficiency(60 if q else 500)),
        ("exp2_nlos_law", lambda: exp2_nlos_law(40 if q else 300)),
        ("exp3_information_price", exp3_information_price),
        ("exp4_landscape", lambda: exp4_landscape(20 if q else 80)),
        ("exp5_pipeline_value", lambda: exp5_pipeline_value(5 if q else 30)),
        ("exp6_scaling", exp6_scaling),
        ("exp7_clustering", lambda: exp7_clustering(5 if q else 30)),
    ]

    for name, fn in steps:
        t0 = time.perf_counter()
        print(f"[{name}] running...", flush=True)
        try:
            results[name] = fn()
            print(f"[{name}] done in {time.perf_counter() - t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - a long run must not lose 6 results to 1 failure
            # Record the failure in the output rather than aborting: a partial
            # results.json with an explicit error beats no file at all, and the
            # document must never silently omit an experiment that crashed.
            import traceback
            results[name] = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[{name}] FAILED: {type(exc).__name__}: {exc}", flush=True)

    results["meta"] = dict(
        quick=q,
        total_seconds=time.perf_counter() - t_start,
        p_true=[float(v) for v in P_TRUE],
        n_anchors=N_ANCHORS, anchor_seed=ANCHOR_SEED,
        sigma_db=SIGMA_DB, beta=BETA, p0_dbm=P0_DBM, sigma_d=SIGMA_D,
        extent_m=GEO.extent_e_m, jitter_m=JITTER_M,
        numpy=np.__version__, python=sys.version.split()[0],
    )

    failures = [k for k, v in results.items() if isinstance(v, dict) and "error" in v]
    results["meta"]["failed_experiments"] = failures

    # allow_nan=False turns a stray NaN into a loud error instead of emitting bare
    # `NaN`, which is not valid JSON and would silently break any consumer.
    try:
        payload = json.dumps(results, indent=1, allow_nan=False)
    except ValueError as exc:
        print(f"WARNING: non-finite value in results ({exc}); writing with nulls")
        payload = json.dumps(_denan(results), indent=1, allow_nan=False)

    Path(args.out).write_text(payload)
    print(f"\nWrote {args.out} ({Path(args.out).stat().st_size / 1024:.0f} KB) "
          f"in {results['meta']['total_seconds']:.0f}s")
    if failures:
        print(f"FAILED experiments: {', '.join(failures)}")


if __name__ == "__main__":
    main()
