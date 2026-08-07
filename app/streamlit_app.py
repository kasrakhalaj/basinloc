"""Streamlit + Folium front end for the basinloc pipeline.

Run with::

    streamlit run app/streamlit_app.py

Layout
------
**Sidebar** - the scenario: city reference point, box extent, anchor count, channel
and ranging parameters, the NLOS bias, and the multistart controls (cluster count,
centroid polishing). Nothing is hardcoded; changing the city is one pair of numbers.

**Map** - anchors, ground truth, the 50 raw candidates (faint) with the 30 survivors
highlighted, cluster centroids, the final estimates, and the CRLB 1-sigma ellipse
around the true position. Layers are toggleable so the clutter can be peeled back.

**Results** - all four solver modes run on the *same* candidate set, with a comparison
table and a Plotly bar chart of achieved error against the CRLB bound.

A note on the map view: it auto-fits the *anchor box*, not the CRLB ellipse. At
macro-cell scale the RSSI ellipse is kilometres wide and fitting to it would zoom the
map out until the anchor layout was unreadable.
"""

from __future__ import annotations

import sys
from pathlib import Path
import os

# Streamlit runs this file as a script, so the repo root is not on sys.path the way it
# is under pytest (which picks it up from conftest.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reduce MKL/OpenMP thread conflicts in the conda env.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from src.anchors import DEFAULT_N_ANCHORS, MIN_ANCHORS_2D, anchor_geometry_summary, generate_anchors, generate_target
from src.candidates import DEFAULT_N_CANDIDATES, DEFAULT_N_SURVIVORS
from src.clustering import AUTO_K_RANGE, DEFAULT_K
from src.crlb import SingularFIMError
from src.geometry import DEFAULT_EXTENT_M, GeoConfig, TEHRAN_LAT, TEHRAN_LON
from src.metrics import comparison_table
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
from src.solver import ALL_MODES, MODE_LABELS

#: Per-mode colours, reused by the map markers and the bar chart so the two read
#: together at a glance.
MODE_COLORS = {1: "#1f77b4", 2: "#17becf", 3: "#d62728", 4: "#ff7f0e"}

st.set_page_config(page_title="basinloc", page_icon="!", layout="wide")


# -- Sidebar: the scenario ---------------------------------------------------------

def sidebar_controls() -> dict:
    """Collect every scenario parameter. Returns a plain dict of settings."""
    st.sidebar.title("basinloc")
    st.sidebar.caption(
        "Clustering-based multistart (MLSL) localization with IPOPT, validated "
        "against the Cramer-Rao lower bound."
    )

    with st.sidebar.expander("City reference point", expanded=False):
        st.caption(
            "The local ENU frame's origin. Swapping cities is these two numbers - "
            "nothing downstream is hardcoded to Tehran."
        )
        city = st.text_input("City name", value="Tehran")
        lat = st.number_input("Reference latitude", value=TEHRAN_LAT, format="%.4f")
        lon = st.number_input("Reference longitude", value=TEHRAN_LON, format="%.4f")
        extent_km = st.slider(
            "Box extent (km)", min_value=2.0, max_value=40.0,
            value=DEFAULT_EXTENT_M / 1000.0, step=1.0,
            help="Side length of the square deployment area. The equirectangular "
                 "frame is accurate to ~1 m over 20 km; beyond ~30-40 km use UTM.",
        )

    with st.sidebar.expander("Anchors (macro-cell base stations)", expanded=True):
        n_anchors = st.slider(
            "Anchor count", min_value=MIN_ANCHORS_2D, max_value=20,
            value=DEFAULT_N_ANCHORS,
            help="3 is the minimum for a 2D fix. 8-12 is a realistic urban macro-cell "
                 "count within a 20 km box.",
        )
        seed = st.number_input("Random seed", value=7, step=1, min_value=0)

    with st.sidebar.expander("RSSI channel", expanded=True):
        p0 = st.slider("True P0 at 1 m (dBm)", -60.0, 0.0, DEFAULT_P0_DBM, 1.0)
        beta = st.slider("True path-loss exponent", 2.0, 5.0, DEFAULT_BETA, 0.1)
        sigma_db = st.slider(
            "Shadowing sigma (dB)", 1.0, 12.0, DEFAULT_SIGMA_DB, 0.5,
            help="Log-normal shadowing std. Note the equivalent ranging error is "
                 "d*sigma*ln10/(10*beta) - about 46% of the distance at 6 dB, beta=3.",
        )

    with st.sidebar.expander("Ranging channel", expanded=True):
        sigma_d = st.slider("Ranging sigma (m)", 1.0, 100.0, DEFAULT_SIGMA_D_M, 1.0)
        b_true = st.slider(
            "True NLOS excess path (m)", 0.0, 100.0, DEFAULT_B_TRUE_M, 5.0,
            help="A common additive bias on every anchor. Mode 3 assumes b=0 and must "
                 "absorb this as position error; mode 4 estimates it. Raise this to "
                 "see mode 4 earn its extra parameter.",
        )

    with st.sidebar.expander("Multistart (MLSL)", expanded=True):
        st.caption(f"{DEFAULT_N_CANDIDATES} LHS candidates -> {DEFAULT_N_SURVIVORS} survivors -> k basins")
        k_choice = st.radio(
            "Cluster count k", options=["3", "4", "auto"], index=0, horizontal=True,
            help=f"'auto' picks k from {AUTO_K_RANGE} by silhouette score.",
        )
        polish = st.checkbox(
            "Polish centroids with IPOPT", value=True,
            help="The committed design. Unchecking runs the clustering-only ablation: "
                 "final answers become the raw cluster means.",
        )
        basin_check = st.checkbox(
            "Run basin-of-attraction check", value=True,
            help="Re-solves from non-centroid cluster members to test whether "
                 "Euclidean K-means really grouped one basin. Diagnostic only - it "
                 "never discards a cluster.",
        )

    with st.sidebar.expander("Ensemble benchmark (Monte Carlo)", expanded=False):
        st.caption(
            "The CRLB bounds the RMSE over many noise draws, so a single run's error "
            "is not an efficiency. Enable this to redraw noise and get the honest number."
        )
        mc_trials = st.select_slider(
            "Noise redraws per mode", options=[0, 25, 50, 100, 200], value=0,
            help="0 skips the benchmark. Each redraw is one extra solve per mode, so "
                 "200 means 800 solves - expect it to take a while.",
        )

    return dict(
        city=city, lat=lat, lon=lon, extent_m=extent_km * 1000.0,
        n_anchors=n_anchors, seed=int(seed),
        p0=p0, beta=beta, sigma_db=sigma_db,
        sigma_d=sigma_d, b_true=b_true,
        k="auto" if k_choice == "auto" else int(k_choice),
        polish=polish, basin_check=basin_check,
        mc_trials=int(mc_trials),
    )


# -- Pipeline execution (cached) ----------------------------------------------------

@st.cache_data(show_spinner="Running IPOPT across all four modes...")
def run_scenario(settings: dict) -> dict:
    """Build the scenario, run all four modes, and return everything the UI draws.

    Cached on the settings dict so moving an unrelated slider does not re-run dozens
    of IPOPT solves. Returns plain arrays and dicts rather than the dataclasses, since
    Streamlit's cache is friendlier with simple types.
    """
    geo = GeoConfig(
        name=settings["city"], ref_lat=settings["lat"], ref_lon=settings["lon"],
        extent_e_m=settings["extent_m"], extent_n_m=settings["extent_m"],
    )
    rssi = RssiParams(p0_dbm=settings["p0"], beta=settings["beta"], sigma_db=settings["sigma_db"])
    range_ = RangeParams(sigma_d_m=settings["sigma_d"], b_true_m=settings["b_true"])
    meas_cfg = MeasurementConfig(rssi=rssi, range_=range_)

    seed = settings["seed"]
    anchors = generate_anchors(settings["n_anchors"], geo, seed=seed)
    p_true = generate_target(geo, seed=seed)

    rng = np.random.default_rng(seed)
    z_rssi = simulate_rssi_measurements(p_true, anchors, rssi, rng)
    z_range = simulate_range_measurements(p_true, anchors, range_, rng)

    results = run_all_modes(
        {1: z_rssi, 2: z_rssi, 3: z_range, 4: z_range},
        anchors, meas_cfg, p_true,
        geo=geo, seed=seed,
        k=settings["k"],
        polish_centroids=settings["polish"],
        run_basin_check=settings["basin_check"],
        # The solver must assume the same propagation parameters that generated the
        # data. Before this was threaded through, moving the beta/P0 sliders changed
        # the measurements but not the solver's assumed values or the CRLB - a silent
        # misspecification that was invisible in the app.
        p0_nominal_dbm=settings["p0"],
        beta_nominal=settings["beta"],
        mc_trials=settings["mc_trials"],
    )

    return dict(
        geo=geo, anchors=anchors, p_true=p_true, results=results,
        summary=anchor_geometry_summary(anchors, p_true),
        z_rssi=z_rssi, z_range=z_range,
    )


# -- Map -----------------------------------------------------------------------------

def build_map(scenario: dict, focus_mode: int) -> folium.Map:
    """Assemble the Folium map with one toggleable layer per element."""
    geo, anchors, p_true = scenario["geo"], scenario["anchors"], scenario["p_true"]
    results = {r.cfg.mode: r for r in scenario["results"]}
    focus = results[focus_mode]

    center = geo.enu_to_geodetic(np.zeros(2))
    fmap = folium.Map(location=[center[0], center[1]], zoom_start=11, tiles="cartodbpositron")

    # The deployment box, and the view it defines. Fitting to the box rather than to
    # any result keeps the anchor layout legible regardless of how wide the RSSI
    # uncertainty happens to be.
    sw, ne = geo.bounds_geodetic()
    folium.Rectangle(
        bounds=[sw, ne], color="#666666", weight=1, dash_array="5,5",
        fill=False, popup=f"Deployment box: {geo.extent_e_m / 1000:.0f} km square",
    ).add_to(folium.FeatureGroup(name="Deployment box", show=True).add_to(fmap))

    # -- Anchors -------------------------------------------------------------
    anchor_layer = folium.FeatureGroup(name=f"Anchors ({len(anchors)})", show=True)
    for i, a in enumerate(anchors):
        lat, lon = geo.enu_to_geodetic(a)
        d = float(np.linalg.norm(a - p_true))
        folium.Marker(
            [lat, lon],
            icon=folium.Icon(color="gray", icon="signal", prefix="fa"),
            tooltip=f"Anchor {i}: {d:.0f} m from target",
            popup=(f"<b>Anchor {i}</b><br>E={a[0]:+.0f} m, N={a[1]:+.0f} m<br>"
                   f"RSSI {scenario['z_rssi'][i]:.1f} dBm<br>"
                   f"range {scenario['z_range'][i]:.0f} m"),
        ).add_to(anchor_layer)
    anchor_layer.add_to(fmap)

    # -- Raw candidates and survivors ---------------------------------------
    raw_layer = folium.FeatureGroup(name=f"Raw candidates ({DEFAULT_N_CANDIDATES})", show=False)
    survivor_idx = set(focus.candidates.survivor_idx.tolist())
    for i, pt in enumerate(focus.candidates.points):
        if i in survivor_idx:
            continue
        lat, lon = geo.enu_to_geodetic(pt)
        folium.CircleMarker(
            [lat, lon], radius=2, color="#999999", weight=1, opacity=0.35,
            fill=True, fill_opacity=0.25,
            tooltip=f"Discarded candidate: cost {focus.candidates.costs[i]:.4g}",
        ).add_to(raw_layer)
    raw_layer.add_to(fmap)

    surv_layer = folium.FeatureGroup(name=f"Survivors ({len(focus.candidates.survivor_idx)})", show=True)
    labels = focus.clusters.labels
    palette = ["#8c564b", "#9467bd", "#2ca02c", "#e377c2"]
    for rank, (pt, cost) in enumerate(zip(focus.candidates.survivors, focus.candidates.survivor_costs)):
        lat, lon = geo.enu_to_geodetic(pt)
        cid = int(labels[rank])
        folium.CircleMarker(
            [lat, lon], radius=4, color=palette[cid % len(palette)], weight=1,
            fill=True, fill_opacity=0.7,
            tooltip=f"Survivor #{rank} (cluster {cid}): cost {cost:.4g}",
        ).add_to(surv_layer)
    surv_layer.add_to(fmap)

    # -- Cluster centroids ---------------------------------------------------
    cent_layer = folium.FeatureGroup(name=f"Cluster centroids ({focus.clusters.k})", show=True)
    for cid, c in enumerate(focus.clusters.centroids):
        lat, lon = geo.enu_to_geodetic(c)
        chk = focus.basin_checks[cid]
        folium.Marker(
            [lat, lon],
            icon=folium.Icon(color="purple", icon="crosshairs", prefix="fa"),
            tooltip=f"Centroid {cid} ({int(focus.clusters.sizes()[cid])} members)",
            popup=(f"<b>Cluster {cid}</b><br>{int(focus.clusters.sizes()[cid])} members<br>"
                   f"basin: {chk.status}<br>max probe deviation "
                   f"{chk.max_deviation_m:.2f} m"),
        ).add_to(cent_layer)
    cent_layer.add_to(fmap)

    # -- Final estimates, all modes -----------------------------------------
    for mode in ALL_MODES:
        res = results[mode]
        show = mode == focus_mode
        layer = folium.FeatureGroup(name=f"Estimate: {MODE_LABELS[mode]}", show=show)
        best = res.best_solution
        for sol in res.final_solutions:
            lat, lon = geo.enu_to_geodetic(sol.position)
            is_best = sol is best
            folium.CircleMarker(
                [lat, lon],
                radius=9 if is_best else 5,
                color=MODE_COLORS[mode], weight=3 if is_best else 1,
                fill=True, fill_opacity=0.9 if is_best else 0.4,
                tooltip=(f"{MODE_LABELS[mode]}{' (best)' if is_best else ''}: "
                         f"error {sol.error_vs(p_true):.1f} m"),
                popup=(f"<b>{MODE_LABELS[mode]}</b><br>"
                       f"E={sol.position[0]:+.1f}, N={sol.position[1]:+.1f} m<br>"
                       f"error {sol.error_vs(p_true):.1f} m<br>"
                       f"objective {sol.objective:.4g}<br>"
                       + "<br>".join(f"{n}={v:.3f}" for n, v in sol.params.items())),
            ).add_to(layer)
        # Connect the best estimate to the truth so the error is visible as a segment.
        if show:
            t = geo.enu_to_geodetic(p_true)
            b = geo.enu_to_geodetic(best.position)
            folium.PolyLine(
                [[t[0], t[1]], [b[0], b[1]]], color=MODE_COLORS[mode],
                weight=2, opacity=0.6, dash_array="4,6",
                tooltip=f"Error: {res.best_error_m:.1f} m",
            ).add_to(layer)
        layer.add_to(fmap)

    # -- CRLB ellipse --------------------------------------------------------
    ell_layer = folium.FeatureGroup(name="CRLB 1-sigma ellipse", show=True)
    _add_ellipse(ell_layer, geo, p_true, focus, MODE_COLORS[focus_mode])
    ell_layer.add_to(fmap)

    # -- Ground truth, added last so it draws on top -------------------------
    truth_layer = folium.FeatureGroup(name="True position", show=True)
    tlat, tlon = geo.enu_to_geodetic(p_true)
    folium.Marker(
        [tlat, tlon],
        icon=folium.Icon(color="green", icon="star", prefix="fa"),
        tooltip="True target position",
        popup=f"<b>Ground truth</b><br>E={p_true[0]:+.1f} m, N={p_true[1]:+.1f} m",
    ).add_to(truth_layer)
    truth_layer.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds([sw, ne])
    return fmap


def _add_ellipse(layer, geo, p_true, result, color: str) -> None:
    """Draw the CRLB 1-sigma ellipse as a polygon in geodetic coordinates."""
    semi_major, semi_minor, angle_deg = result.crlb.error_ellipse(n_std=1.0)
    theta = np.linspace(0.0, 2.0 * np.pi, 90)
    ang = np.deg2rad(angle_deg)

    # Parametric ellipse in ENU, rotated by the major-axis orientation.
    ex = semi_major * np.cos(theta)
    ey = semi_minor * np.sin(theta)
    east = p_true[0] + ex * np.cos(ang) - ey * np.sin(ang)
    north = p_true[1] + ex * np.sin(ang) + ey * np.cos(ang)

    coords = geo.enu_to_geodetic(np.column_stack([east, north]))
    folium.Polygon(
        locations=coords.tolist(), color=color, weight=2, dash_array="6,4",
        fill=True, fill_opacity=0.06,
        tooltip=(f"CRLB 1-sigma: {semi_major:.0f} m x {semi_minor:.0f} m "
                 f"(RMSE bound {result.crlb.rmse_bound_m:.0f} m)"),
    ).add_to(layer)


# -- Results panel ------------------------------------------------------------------

def results_panel(scenario: dict) -> None:
    """Comparison table across all four modes, plus the error-vs-CRLB bar chart."""
    results = scenario["results"]
    rows = comparison_table(results)
    df = pd.DataFrame(rows)

    st.subheader("All four modes")
    st.caption(
        "Every mode runs on the same candidate set, so differences are differences in "
        "mode - not in sampling luck. Compare mode 1 vs 2 and mode 3 vs 4; the RSSI "
        "and range families are not comparable on accuracy (see README)."
    )

    display = df[[
        "label", "best_error_m", "crlb_rmse_bound_m", "crlb_ratio",
        "mc_rmse_m", "mc_efficiency", "mc_n_trials",
        "rmse_m", "bias_magnitude_m", "best_objective",
        "n_distinct", "n_clusters", "all_basins_consistent", "n_converged",
    ]].copy()
    # Do not render an unverified basin flag as a pass - "no cluster failed" and "no
    # cluster was tested" are different claims.
    display["all_basins_consistent"] = [
        ("yes" if ok else "NO") if ran else "n/a"
        for ok, ran in zip(df["all_basins_consistent"], df["basin_check_ran"])
    ]
    display = display.rename(columns={
        "label": "Mode",
        "best_error_m": "Error (m)",
        "crlb_rmse_bound_m": "CRLB (m)",
        "crlb_ratio": "Error / CRLB",
        "mc_rmse_m": "MC RMSE (m)",
        "mc_efficiency": "Efficiency",
        "mc_n_trials": "MC trials",
        "rmse_m": "RMSE all (m)",
        "bias_magnitude_m": "Bias (m)",
        "best_objective": "Objective",
        "n_distinct": "Distinct optima",
        "n_clusters": "Clusters",
        "all_basins_consistent": "Basins OK",
        "n_converged": "Converged",
    })
    st.dataframe(
        display.style.format({
            "Error (m)": "{:.1f}", "CRLB (m)": "{:.1f}", "Error / CRLB": "{:.2f}",
            "MC RMSE (m)": "{:.1f}", "Efficiency": "{:.2f}",
            "RMSE all (m)": "{:.1f}", "Bias (m)": "{:.1f}", "Objective": "{:.4g}",
        }),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "**Error / CRLB** is a single noise draw against a bound on the *ensemble* "
        "RMSE, so values below 1 are ordinary luck, not a broken bound - and the "
        "pipeline's best-of-k selection makes it a biased statistic the CRLB does not "
        "bound at all. **Efficiency** (MC RMSE / CRLB) is the comparable number; enable "
        "the ensemble benchmark in the sidebar to populate it."
    )

    # -- Bar chart: achieved error against the bound ------------------------
    st.subheader("Achieved error vs. CRLB bound")
    fig = go.Figure()
    labels = [MODE_LABELS[m] for m in df["mode"]]
    fig.add_trace(go.Bar(
        name="Achieved error", x=labels, y=df["best_error_m"],
        marker_color=[MODE_COLORS[m] for m in df["mode"]],
        text=[f"{v:.0f} m" for v in df["best_error_m"]], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="CRLB bound", x=labels, y=df["crlb_rmse_bound_m"],
        marker_color="rgba(120,120,120,0.45)",
        text=[f"{v:.0f} m" for v in df["crlb_rmse_bound_m"]], textposition="outside",
    ))
    fig.update_layout(
        barmode="group", height=420,
        yaxis_title="Position error (m, log scale)",
        yaxis_type="log",  # RSSI and range bounds differ by ~2 orders of magnitude
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Log scale: at macro-cell scale the RSSI bound is kilometres and the range "
        "bound is tens of metres, so a linear axis would flatten the range modes to "
        "nothing. A bar near its grey partner is an efficient estimator."
    )

    # -- Per-mode detail ---------------------------------------------------
    st.subheader("Per-mode detail")
    tabs = st.tabs([MODE_LABELS[r.cfg.mode] for r in results])
    for tab, res in zip(tabs, results):
        with tab:
            _mode_detail(res)


def _mode_detail(res) -> None:
    """Nuisance estimates, basin diagnostics and caveats for one mode."""
    best = res.best_solution
    c1, c2, c3 = st.columns(3)
    c1.metric("Position error", f"{res.best_error_m:.1f} m")
    c2.metric("CRLB bound", f"{res.crlb.rmse_bound_m:.1f} m")
    c3.metric("Error / CRLB", f"{res.best_error_m / res.crlb.rmse_bound_m:.2f}")

    if best.params:
        st.write("**Jointly estimated nuisance parameters**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Parameter": name,
                    "Estimate": f"{value:.3f}",
                    "CRLB std": f"{res.crlb.nuisance_std(name):.3f}",
                }
                for name, value in best.params.items()
            ]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption(
            "Unconstrained mode: the nuisance parameters are held fixed at their "
            "nominal values, so the position-only CRLB applies."
        )

    st.write("**Basin-of-attraction diagnostic**")
    if res.basin_check_ran:
        st.dataframe(
            pd.DataFrame([
                {
                    "Cluster": c.cluster_id,
                    "Members": int(res.clusters.sizes()[c.cluster_id]),
                    "Probes": c.n_probes,
                    "Max deviation (m)": f"{c.max_deviation_m:.3f}",
                    "Status": c.status,
                }
                for c in res.basin_checks
            ]),
            width="stretch",
            hide_index=True,
        )
        if not res.all_basins_consistent:
            st.warning(
                "At least one cluster is inconsistent: spatially-adjacent survivors "
                "converged to different optima. This is the Euclidean-K-means proxy "
                "breaking down - reported, not suppressed. The result stands; the "
                "clustering simply grouped points the cost landscape separates."
            )
    else:
        st.caption("Not run for this configuration.")

    if res.clusters.silhouette_by_k:
        st.caption(
            "Silhouette scores: "
            + ", ".join(f"k={k}: {v:.3f}" for k, v in sorted(res.clusters.silhouette_by_k.items()))
            + f"  ->  chose k={res.clusters.k}"
        )

    for note in res.notes:
        st.info(note)


# -- Main --------------------------------------------------------------------------

def main() -> None:
    settings = sidebar_controls()

    st.title("basinloc - clustering-based multistart localization")
    st.caption(
        "Latin-Hypercube candidates -> objective prescreen -> K-means basins -> IPOPT "
        "polish, benchmarked against the Cramer-Rao lower bound. Method after Rinnooy "
        "Kan & Timmer (1987), *Stochastic Global Optimization Methods*."
    )

    try:
        scenario = run_scenario(settings)
    except SingularFIMError as exc:
        st.error(
            f"**Degenerate anchor geometry.** The Fisher information matrix could not "
            f"be inverted, so no CRLB exists for this layout.\n\n`{exc}`\n\n"
            "Try a different seed, or add anchors: this usually means they came out "
            "near-collinear, leaving position along that line unidentifiable."
        )
        return

    s = scenario["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Anchors", int(s["n_anchors"]))
    c2.metric("Mean anchor distance", f"{s['mean_dist_m']:.0f} m")
    c3.metric("GDOP proxy", f"{s['gdop_proxy']:.2f}",
              help="Condition number of the unit-bearing matrix. Large values mean "
                   "near-collinear geometry and a loose bound along one direction.")
    c4.metric("NLOS bias in data", f"{settings['b_true']:.0f} m")

    map_col, res_col = st.columns([1.15, 1.0])

    with map_col:
        st.subheader("Map")
        focus_label = st.selectbox(
            "Highlighted mode", options=[MODE_LABELS[m] for m in ALL_MODES], index=3,
            help="Which mode's candidates, centroids and CRLB ellipse to feature. "
                 "All four estimates stay available as map layers.",
        )
        focus_mode = next(m for m in ALL_MODES if MODE_LABELS[m] == focus_label)
        st_folium(
            build_map(scenario, focus_mode),
            height=620, use_container_width=True,
            returned_objects=[],  # no click interaction needed; avoids reruns
        )

    with res_col:
        results_panel(scenario)


if __name__ == "__main__":
    main()
