"""Command-line demonstration of the full basinloc pipeline.

Runs one complete scenario end to end and prints the four-mode comparison table:

    python example.py
    python example.py --seed 42 --anchors 12 --b-true 40 --k auto

No Streamlit required. Everything printed here is also available in the app.

What the run does
-----------------
1. Generates ``n`` macro-cell anchors and an unknown target inside the configured box.
2. Simulates both RSSI and range measurements of that target.
3. For each of the four solver modes, runs the MLSL-style multistart pipeline:
   50 Latin-Hypercube candidates -> cheap objective prescreen to 30 -> K-means into
   k basins -> IPOPT polish from each centroid.
4. Prints per-mode accuracy against ground truth and against the CRLB.

Reading the output
------------------
The RSSI and range modes are not comparable on accuracy, and they are not meant to
be: at macro-cell scale the log-distance model carries far less positional
information than direct ranging (see the README). Compare mode 1 against 2, and mode 3
against 4 - those are the constrained-vs-unconstrained contrasts this project is
about. Mode 3 vs mode 4 under a non-zero ``--b-true`` is the headline result.
"""

from __future__ import annotations

import argparse
import os

# Reduce MKL/OpenMP thread conflicts in the conda env.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from src.anchors import DEFAULT_N_ANCHORS, anchor_geometry_summary, generate_anchors, generate_target
from src.clustering import DEFAULT_K
from src.geometry import DEFAULT_EXTENT_M, GeoConfig, TEHRAN_LAT, TEHRAN_LON
from src.metrics import comparison_table, format_comparison_table
from src.pipeline import run_all_modes
from src.propagation import (
    DEFAULT_B_TRUE_M,
    DEFAULT_BETA,
    DEFAULT_P0_DBM,
    DEFAULT_SIGMA_DB,
    DEFAULT_SIGMA_D_M,
    MeasurementConfig,
    RangeParams,
    RssiParams,
    simulate_range_measurements,
    simulate_rssi_measurements,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the basinloc localization pipeline and print a 4-mode comparison.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seed", type=int, default=7, help="master seed for reproducibility")
    p.add_argument("--anchors", type=int, default=DEFAULT_N_ANCHORS, help="number of base stations")
    p.add_argument("--extent", type=float, default=DEFAULT_EXTENT_M, help="box side length, metres")
    p.add_argument("--lat", type=float, default=TEHRAN_LAT, help="city reference latitude")
    p.add_argument("--lon", type=float, default=TEHRAN_LON, help="city reference longitude")
    p.add_argument("--city", type=str, default="Tehran", help="city name, for display only")

    p.add_argument("--sigma-db", type=float, default=DEFAULT_SIGMA_DB, help="RSSI shadowing std, dB")
    p.add_argument("--beta", type=float, default=DEFAULT_BETA, help="true path-loss exponent")
    p.add_argument("--p0", type=float, default=DEFAULT_P0_DBM, help="true reference power at 1 m, dBm")
    p.add_argument("--sigma-d", type=float, default=DEFAULT_SIGMA_D_M, help="ranging noise std, metres")
    p.add_argument(
        "--b-true", type=float, default=DEFAULT_B_TRUE_M,
        help="true NLOS excess path length applied to every anchor, metres",
    )

    p.add_argument(
        "--solver-beta", type=float, default=None,
        help="path-loss exponent the SOLVER assumes (default: the true --beta, so mode 1 "
             "is correctly specified). Set this different from --beta to deliberately "
             "misspecify the RSSI modes.",
    )
    p.add_argument(
        "--solver-p0", type=float, default=None,
        help="reference power the SOLVER assumes, dBm (default: the true --p0)",
    )

    p.add_argument(
        "--mc-trials", type=int, default=0,
        help="Monte Carlo noise redraws per mode for the ensemble efficiency benchmark. "
             "0 (default) skips it. The CRLB bounds an ENSEMBLE RMSE, so this - not the "
             "single-run error - is the number to quote as efficiency. 100+ is meaningful.",
    )
    p.add_argument("--k", default=str(DEFAULT_K), help="cluster count: 3, 4, or 'auto'")
    p.add_argument(
        "--no-polish", action="store_true",
        help="clustering-only ablation: skip IPOPT refinement of the centroids",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    k = "auto" if str(args.k).lower() == "auto" else int(args.k)

    geo = GeoConfig(
        name=args.city,
        ref_lat=args.lat,
        ref_lon=args.lon,
        extent_e_m=args.extent,
        extent_n_m=args.extent,
    )
    rssi = RssiParams(p0_dbm=args.p0, beta=args.beta, sigma_db=args.sigma_db)
    range_ = RangeParams(sigma_d_m=args.sigma_d, b_true_m=args.b_true)
    meas_cfg = MeasurementConfig(rssi=rssi, range_=range_)

    # -- Scenario -------------------------------------------------------------
    anchors = generate_anchors(args.anchors, geo, seed=args.seed)
    p_true = generate_target(geo, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    z_rssi = simulate_rssi_measurements(p_true, anchors, rssi, rng)
    z_range = simulate_range_measurements(p_true, anchors, range_, rng)

    summary = anchor_geometry_summary(anchors, p_true)
    lat, lon = geo.enu_to_geodetic(p_true)

    print(f"basinloc - {geo.name} ({geo.ref_lat:.4f} N, {geo.ref_lon:.4f} E)")
    print(f"  box            {geo.extent_e_m / 1000:.0f} x {geo.extent_n_m / 1000:.0f} km, seed {args.seed}")
    print(f"  anchors        {int(summary['n_anchors'])}  (GDOP proxy {summary['gdop_proxy']:.2f})")
    print(f"  true target    E={p_true[0]:+.1f} m, N={p_true[1]:+.1f} m  ->  {lat:.5f} N, {lon:.5f} E")
    print(f"  anchor range   {summary['min_dist_m']:.0f} - {summary['max_dist_m']:.0f} m "
          f"(mean {summary['mean_dist_m']:.0f} m)")
    solver_beta = args.beta if args.solver_beta is None else args.solver_beta
    solver_p0 = args.p0 if args.solver_p0 is None else args.solver_p0

    print(f"  channel        sigma={args.sigma_db} dB, beta={args.beta}, P0={args.p0} dBm")
    if (solver_beta, solver_p0) != (args.beta, args.p0):
        print(f"  solver assumes beta={solver_beta}, P0={solver_p0} dBm "
              f"(MISSPECIFIED on purpose - modes 1/3 are biased and their CRLB "
              f"does not bound them)")
    print(f"  ranging        sigma_d={args.sigma_d} m, b_true={args.b_true} m")
    print(f"  multistart     50 LHS candidates -> 30 survivors -> k={k}"
          f"{' (no polish)' if args.no_polish else ''}")
    print()

    # -- Run all four modes on a shared candidate set --------------------------
    results = run_all_modes(
        {1: z_rssi, 2: z_rssi, 3: z_range, 4: z_range},
        anchors,
        meas_cfg,
        p_true,
        geo=geo,
        seed=args.seed,
        k=k,
        polish_centroids=not args.no_polish,
        p0_nominal_dbm=solver_p0,
        beta_nominal=solver_beta,
        mc_trials=args.mc_trials,
    )

    print(format_comparison_table(comparison_table(results)))
    print()

    # -- Per-mode detail -------------------------------------------------------
    for res in results:
        best = res.best_solution
        print(f"[{res.cfg.mode}] {res.cfg.label}")
        print(f"     position   E={best.position[0]:+.1f} m, N={best.position[1]:+.1f} m "
              f"(error {res.best_error_m:.1f} m)")
        if best.params:
            detail = ", ".join(f"{n}={v:.3f}" for n, v in best.params.items())
            print(f"     estimated  {detail}")
        print(f"     CRLB       {res.crlb.rmse_bound_m:.1f} m over {res.crlb.param_names} "
              f"(cond {res.crlb.condition_number:.2e})")
        semi_major, semi_minor, angle = res.crlb.error_ellipse()
        print(f"     1-sigma    {semi_major:.1f} m x {semi_minor:.1f} m at {angle:+.1f} deg from East")
        if res.basin_check_ran:
            flags = ", ".join(f"c{c.cluster_id}:{c.status}" for c in res.basin_checks)
            print(f"     basins     {flags}")
        for note in res.notes:
            print(f"     note       {note}")
        print()

    # -- The headline contrast -------------------------------------------------
    by_mode = {r.cfg.mode: r for r in results}
    if args.b_true > 0.0:
        e3, e4 = by_mode[3].best_error_m, by_mode[4].best_error_m
        verdict = "corrects" if e4 < e3 else "does not correct"
        # The unpolished ablation arm has no estimated parameters to report - its
        # "solutions" are raw cluster centroids, not solves.
        b_hat = by_mode[4].best_solution.params.get("b")
        b_note = f" (b_hat={b_hat:.1f} m)" if b_hat is not None else " (no polish: b not estimated)"
        print(f"NLOS contrast: with b_true={args.b_true:.0f} m, mode 3 errs {e3:.1f} m and "
              f"mode 4 errs {e4:.1f} m - joint bias estimation {verdict} the offset"
              f"{b_note}.")
    else:
        print("NLOS contrast: b_true=0, so modes 3 and 4 should agree closely. "
              "Re-run with --b-true 40 to see mode 4 earn its extra parameter.")

    if args.no_polish:
        print("\nAblation note: --no-polish reports raw cluster centroids. The large "
              "errors above are the point - they show how much of the final accuracy "
              "comes from IPOPT refinement rather than from clustering alone.")


if __name__ == "__main__":
    main()
