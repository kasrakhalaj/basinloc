# basinloc

Localize an unknown target `p = (x, y)` in a 2D local ENU plane from **RSSI** or
**distance** measurements taken at known, randomly-placed macro-cell base-station anchors.
IPOPT is the nonlinear local solver; the Cramér-Rao Lower Bound (CRLB) is the accuracy
benchmark; and the search for good starting points is a **clustering-based multistart** —
a simplified form of *Multi-Level Single Linkage* (MLSL), after
**Rinnooy Kan & Timmer (1987), "Stochastic Global Optimization Methods, Parts I & II"**.

The clustering pipeline is retained as a legacy global-start heuristic and visualization,
not claimed as the paper's primary contribution. Global-start studies compare it at equal
budget against top-3 profiled cost, a known-good/Hu-assisted start, random starts, reduction,
and differential evolution. The main research axis is now matched common bias versus
link-specific NLOS, with boundary-aware inference.

```
50 LHS candidates  ->  raw-objective prescreen to 30  ->  K-means into k basins
   ->  IPOPT polish once per basin  ->  k final estimates, scored against the CRLB
```

---

## What the four modes are

| Mode | Data | Variables | Nuisance | Bound on position |
|---|---|---|---|---|
| 1 | RSSI | `(x, y)` | `P0`, `beta` fixed at nominal | none (may leave the map) |
| 2 | RSSI | `(x, y, P0, beta)` | jointly estimated | city box; `P0 ± 15 dB`; `beta ∈ [2.5, 4.5]` |
| 3 | distance | `(x, y)` | `b = 0` fixed | none (may leave the map) |
| 4 | distance | `(x, y, b)` | `b` jointly estimated | city box; `b ∈ [0, b_max]` (default 50 m) |

Modes 1/3 are the plain unconstrained estimators; modes 2/4 jointly estimate a **bounded
nuisance parameter** alongside position. That is the point of the contrast: with NLOS
excess path length `b_true` in the data, mode 3 *must* be biased (its model fixes `b = 0`),
while mode 4 estimates and corrects the bias — the headline result of the project.

---

## Installation

Tested and frozen on **Python 3.13.14**, CyIpopt 1.7.0 and Ipopt 3.14.19.
For a reproducible Windows installation use the committed Conda environment:

```powershell
conda env create -f environment.yml
conda activate basinloc
```

CyIpopt is a Python wrapper around a separate Ipopt dependency. Its
[official installation guide](https://cyipopt.readthedocs.io/stable/install.html)
recommends Conda/conda-forge as the easiest Windows route; that installation supplies
binary CyIpopt and Ipopt dependencies together. A generic pip installation must not be
assumed to bundle Ipopt. `requirements.txt` pins the direct Python dependencies, while
`environment.yml` is the portable environment and `environment-win64.lock.txt` pins the
exact validated Windows binary builds.

---

## Running

### Research-grade real-data benchmark

`experiments/real_data_validation.py` performs a position-disjoint LoRa calibration
and evaluation, then checks the BLE-NLOS residual distribution. It reports clustered
confidence intervals, paired effects, tail errors, failures, boundary hits, interval
coverage, objective evaluations, and runtime. See `docs/REAL_DATA_VALIDATION.md`.

The advanced observation layer in `src/advanced_rssi.py` supports a two-component
Gaussian likelihood, Gaussian MAP priors for uncertain `P0,beta`, per-anchor offsets,
heteroscedastic noise, dense correlation, and left-censored missing links. These
effects are kept separate from the compact exact-Hessian core solver.

### Primary fixed-geometry Monte Carlo

```powershell
python experiments/fixed_geometry_monte_carlo.py
```

This runs 500 clean Mode 1/3 realizations against CRLB, reports Mode 2/4 boundary
regimes separately, and compares common-bias and link-specific NLOS models with paired
bootstrap effects. See `docs/FIXED_GEOMETRY_RESULTS.md` and the committed `artifacts/`.

### Tests

```
python -m pytest -q            # full suite: 148 collected tests
python -m pytest tests/test_solver_correctness.py -q   # the 4-mode zero-noise gate
```

The suite covers: CRLB correctness (closed-form, augmentation, degenerate geometry,
500-trial Monte Carlo vs. the bound), solver correctness (zero-noise exact recovery
`< 1e-3 m` in all four modes, nuisance recovery, gradient-vs-finite-difference, bounds),
and the full pipeline end to end (all four modes, the polish ablation, basin diagnostics,
metrics).

### Command line (no Streamlit)

```
python example.py                       # Tehran default, b_true=0
python example.py --b-true 40 --k auto  # NLOS contrast + silhouette k selection
```

Prints a four-mode comparison table, per-mode detail (position, nuisance estimates, CRLB
ellipse, basin flags), and the mode 3 vs. mode 4 NLOS verdict.

### Streamlit app

```
streamlit run app/streamlit_app.py
```

Sidebar builds the scenario (city reference point — **swapping cities is one pair of
numbers**, `lat`/`lon` — box extent, anchor count, channel and ranging parameters, `b_true`,
cluster count `k`, `polish_centroids`, seed). The map shows anchors, ground truth, the 50 raw
candidates, the 30 survivors coloured by cluster, centroids, the four estimates with error
vectors, and the CRLB 1-sigma ellipse. The results panel runs **all four modes on the same
candidate set** and shows a comparison table plus a log-scale error-vs-CRLB bar chart.

---

## Measurement models (exact)

Anchors `a_i = (x_i, y_i)`, `i = 1..N`; target `p = (x, y)`; true distance
`d_i(p) = ‖p − a_i‖₂`. All coordinates are local ENU metres.

**Distance:** `z_i = d_i(p) + b + n_i`, `n_i ~ N(0, σ_d²)`, with `b ≥ 0` a systematic range
bias modelling **NLOS excess path length** (always additive, hence non-negative). `b = 0`
recovers the unbiased model. The data is simulated with a configurable true bias `b_true`,
applied as a common offset to every anchor.

**RSSI (log-distance path loss):**
`RSSI_i = P0 − 10·β·log₁₀(d_i(p)/d0) + n_i`, `n_i ~ N(0, σ²)` in dB, with `d0 = 1 m`.

### The objective IPOPT minimizes

Weighted sum of squared residuals with the mode's parameters:

- Mode 1: `min_{x,y} Σᵢ [RSSI_i − (P0 − 10β log₁₀(d_i/d0))]² / σ²`
- Mode 2: same residuals, over `(x, y, P0, β)` with the bounds above
- Mode 3: `min_{x,y} Σᵢ (z_i − d_i)² / σ_d²`
- Mode 4: `min_{x,y,b} Σᵢ (z_i − (d_i + b))² / σ_d²`

Analytic gradients and exact Hessians are supplied to IPOPT. Decision variables are affinely scaled to
~[−1, 1] before solving — position curvature is ~10⁻⁷ at these scales, and the scaling is
what makes both strategies converge reliably from arbitrary multistart seeds (see `solver.py`).

### The CRLB

For an unbiased estimator, `cov(p̂) ≥ inv(FIM)`, so `√trace(inv(FIM))` is a floor on
achievable position RMSE.

**Unconstrained modes** (nuisance known): the position-only FIM.

RSSI, with `h_i(p) = P0 − 10β log₁₀(d_i/d0)`:

```
∂h_i/∂x = −(10β/ln10) · (x − x_i)/d_i²      ∂h_i/∂y = −(10β/ln10) · (y − y_i)/d_i²
FIM(p) = Σᵢ (1/σ²) · ∇h_i ∇h_iᵀ
```

Distance, with `h_i(p) = d_i(p)`:

```
∂h_i/∂x = (x − x_i)/d_i      ∂h_i/∂y = (y − y_i)/d_i
FIM(p) = Σᵢ (1/σ_d²) · ∇h_i ∇h_iᵀ
```

**Constrained modes** (nuisance jointly estimated): the **augmented FIM**. Estimating a
nuisance parameter spends Fisher information, so the correct position bound is *larger* than
the naive position-only one. Build the FIM over the full parameter vector, invert the
**full** matrix, then take the position sub-block of that inverse — inverting only the
position sub-block of the full FIM is a different, wrong quantity.

Mode 2 over `θ = (x, y, P0, β)`: `FIM_full = Σᵢ (1/σ²) ∇_θ h_i ∇_θ h_iᵀ` (4×4), with
`∂h_i/∂P0 = 1`, `∂h_i/∂β = −10 log₁₀(d_i/d0)`; `CRLB_pos = (FIM_full⁻¹)[0:2, 0:2]`.

Mode 4 over `θ = (x, y, b)`: 3×3 analogue with `∂h_i/∂b = 1`;
`CRLB_pos = (FIM_full⁻¹)[0:2, 0:2]`.

The Schur complement makes the relationship explicit:
`(FIM_full⁻¹)_pp = (F_pp − F_pn F_nn⁻¹ F_np)⁻¹` — the subtracted term is exactly the
information lost to the nuisance. `tests/test_crlb_correctness.py` asserts the augmented
covariance is elementwise `≥` the position-only one, so a wrong implementation cannot pass.

A near-singular FIM (too few anchors, near-collinear geometry) raises `SingularFIMError`
instead of returning a garbage bound.

---

## The multistart pipeline (MLSL)

The MLSL idea: cheaply *screen* many starting points, cluster the survivors into basins,
and run the expensive local solve only once per basin.

1. **Sample** — 50 starting points by **Latin Hypercube Sampling** over the box.
   LHS stratifies each axis into equal-probability intervals and draws one sample per
   interval, so the marginal coverage of both East and North is guaranteed uniform. Uniform
   random sampling at the same count leaves clumps and voids by chance — and a void is
   exactly what makes a multistart method miss a basin. The MLSL literature (Tu & Mayne's
   *repulsion algorithm*) describes adaptive sampling that places new points away from
   already-explored basins; that is a legitimate future extension, deliberately **not**
   implemented here (see `src/candidates.py`).
2. **Screen** — evaluate the objective at each candidate and keep the cheapest 30.
   Jointly estimated nuisance parameters are profiled conditionally by default: mode 4
   uses the clipped closed-form bias and mode 2 solves a bounded two-variable linear
   least-squares problem. Historical nominal-value screening remains an explicit ablation.
3. **Cluster** — K-means on the 30 survivors' raw `(x, y)` positions, `k = 3` by default
   (4 allowed), or `"auto"` choosing between 3 and 4 by silhouette score. Centroids are the
   means of their members.
4. **Verify** — *basin-of-attraction consistency check*: for each cluster, re-solve IPOPT
   from 1–2 non-centroid members and compare where they land against the centroid's solve
   (within 1 m). Agreement is evidence the cluster is one genuine basin. **This is a
   diagnostic, never a gate** — an inconsistent cluster is reported (the results table shows
   `INCONSISTENT`), not suppressed, because it is evidence the clustering proxy broke down
   for that run and belongs in the report.
5. **Polish** — re-run IPOPT from each centroid, so the final answers are real converged
   stationary points, not raw cluster means. `polish_centroids=True` is the committed
   default; `polish_centroids=False` is the clustering-only ablation for the report.
6. **Bound** — the CRLB at the true position (augmented for modes 2 and 4) is the benchmark
   the final error is judged against.

**Distinct-solution counting** (Boender et al. 1982, in lightweight form): after polishing,
converged positions within a small tolerance collapse to one "distinct optimum". If multiple
independently-seeded clusters land on the same point, that is corroborating evidence the
optimum is genuine. A full statistical confidence bound is out of scope; the count is the
diagnostic the report uses.

### Where this is a simplified proxy for formal MLSL

Formal MLSL decides *whether a sample needs its own local search* with a probabilistic
**critical-distance ("reduction") rule**: a point is skipped if another sample with a lower
function value lies within a radius that shrinks as sampling proceeds (derived from the
measure of the domain and the number of samples drawn). This project substitutes
**K-means on raw Euclidean distance**, which is simpler but not a reliable basin model.
It is retained as a benchmark rather than presented as the global-search contribution.
Spatial proximity does not imply a shared basin:
a ridge in the objective can separate two points a few hundred metres apart into different
local minima. The basin-consistency check exists precisely to surface where that proxy
breaks down. This simplification is a deliberate, understood scope choice, and the
distinction matters for the report.

---

## Geometry and scale assumptions

- Local **ENU tangent plane** about a configurable city reference point; equirectangular
  ENU↔lat/lon conversion (`lat = ref_lat + N/R`, `lon = ref_lon + E/(R·cos ref_lat)`).
  Accurate to ~1 m over the default 20 km box; degrades beyond ~30–40 km, where UTM would be
  the right tool, and near the poles.
- Default box **20 km × 20 km**, default **10 anchors** (min 3 for 2D identifiability,
  8–12 recommended — consistent with urban macro-cell site spacing of 1–3 km).
- Default macro-cell channel: `σ = 6 dB` shadowing, `β = 3.0`, `P0 = −30 dBm`, `d0 = 1 m`;
  default ranging `σ_d = 30 m`, `b_true` up to ~50 m, `b_max = 50 m`.
- **Everything is configurable.** Swapping cities is changing `lat`/`lon` in one place
  (`src/geometry.py` defaults, the app sidebar, or the CLI flags); nothing downstream is
  hardcoded to Tehran.

### A physics result worth knowing before reading the numbers

At macro-cell scale the RSSI and range modes are **not comparable on accuracy**. Differentiating
the log-distance model gives an equivalent ranging standard deviation

```
d · σ · ln10 / (10·β)   ≈ 0.46 · d   at σ = 6 dB, β = 3
```

— about **46 % of the distance**, so the RSSI CRLB is kilometres wide (and grows linearly
with the box), while the range CRLB is tens of metres and scale-free. The four-mode
comparison is therefore dominated by the RSSI/range split, not the constrained/unconstrained
one. This is physics, not a bug — the app's bar chart uses a log scale for exactly this
reason. Compare mode 1 vs 2 and mode 3 vs 4; do not compare modes across the two families.

---

## Project structure

```
src/
  geometry.py      ENU<->lat/lon, configurable city box, sampling
  anchors.py       random anchor/target generation, geometry summary
  propagation.py   RSSI + distance models, measurement simulation
  crlb.py          FIM + CRLB (position-only and augmented)
  solver.py        IPOPT wrapper, 4 modes, exact derivatives, robust loss, scaling
  candidates.py    LHS generation, objective prescreen, top-30 filter
  clustering.py    NumPy K-means benchmark, basin-consistency diagnostic, polish
  profiling.py     closed-form nuisance profiling for candidate screening
  global_search.py cost-aware multistart selection
  pipeline.py      wires candidates -> prescreen -> cluster -> polish -> CRLB
  metrics.py       RMSE, bias, CRLB efficiency, distinct-solution count, comparison table
experiments/
  factorial_design.py   paired nuisance/bounds study
  global_start_study.py    historical pilot initializer comparison
  global_start_study_v2.py robust random-geometry start-policy study
  robust_nlos_study.py  link-specific NLOS robustness study
tests/                   derivative, CRLB, estimator, and pipeline validation
app/streamlit_app.py         the interactive map + comparison app
example.py                   full CLI run, no Streamlit
```

## Research documentation

- [`docs/LITERATURE.md`](docs/LITERATURE.md): verified evidence map, comparable methods,
  public datasets, and the recommended paper experiment matrix.
- [`docs/PAPER_ANALYSIS_V2.md`](docs/PAPER_ANALYSIS_V2.md): interpretation of the current
  pilot results and limits on the claims they support.
- [`docs/DERIVATIONS.md`](docs/DERIVATIONS.md): objective, derivatives, FIM, and bounds.
- [`docs/GLOBAL_START_STUDY_V2.md`](docs/GLOBAL_START_STUDY_V2.md): preregistered random-geometry start-policy design and reporting rules.
- [`docs/references.bib`](docs/references.bib): working bibliography.
