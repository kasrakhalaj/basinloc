# BasinLoc — synthetic RSS localization experiments

This repository studies initialization, independent restarts and sparse dictionary
updating for **multisource aggregate-RSS localization**. Its evidence is synthetic;
it does not establish field performance or introduce a new local optimizer.
The main pipeline uses SLSQP with a Fenton–Wilkinson approximate likelihood.
A separate single-source IPOPT pipeline is retained as supporting research.

**Paper:** [maintained LaTeX source](paper/start_method_comparison.tex) ·
[current PDF](output/pdf/multisource_reliability_current.pdf).
The manuscript reports the frozen September 14 comparison. The September 27
[coverage/fallback study](docs/COVERAGE_FALLBACK_RESULTS_2026-09-27.md) is a separate,
opt-in extension, not silently incorporated into those historical comparisons.

## Quick start (Windows / Conda)

```powershell
conda env create -f environment.yml
conda activate basinloc
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
python -m pytest -q
python experiments/coverage_fallback_study.py --phase smoke --out-dir results/quick_multisource
```

The smoke run verifies two scenes; it is not publication evidence. Use a new output
directory each time. See **Install** below for the exact locked environment and
the study-specific commands below for full experiments.

## Frozen manuscript study

Question: does dictionary updating improve localization beyond independent
restarting, and what limits both approaches? The previous single-source draft is
`paper/previous_audit_2026-09-07.tex`; it is historical supporting material.

The ordered follow-up plan and frozen experiments are documented in
`docs/MULTISOURCE_REFINEMENT_PLAN.md`, `docs/MECHANISM_PROTOCOL_2026-09-13.md`
and `docs/IDENTIFIABILITY_CHECK_2026-09-13.md`. The latter fixes a secondary
data-informed diagnostic before fresh confirmation. No new optimizer is introduced.

The full follow-up is complete: 3,900 new scene/settings, plus reanalysis of the
original 1,000-scene validation. A fresh 1,000-scene replication finds 19.97 m lower
conditional RMSE for pool restarting than SDU best (paired 95% CI 4.23--37.23 m),
with identical 7.8% no-output rates. This is an equal-allocation result, not equal
actual work or universal superiority. Poor sensor coverage can produce an estimate
on every scene while 95--97% exceed 500 m error.

The previous reviewed PDF is `output/pdf/multisource_reliability_2026-09-13.pdf`.
Read `audits/2026-09-13/followup/FINDINGS.md` for interpretation and limitations;
the adjacent archives contain executed sources, raw scenes, and verification.

```powershell
python experiments/multisource_mechanisms.py --input results/refinements_2026-09-07/validation_b5000 --out results/new_diagnosis
python experiments/multisource_followup.py --phase budget --out results/new_budget
python experiments/multisource_followup.py --phase approximation --out results/new_approximation
python experiments/multisource_followup.py --phase controlled --out results/new_controlled
python experiments/multisource_followup.py --phase confirmation --out results/new_confirmation
python experiments/verify_budgeted_multisource.py results/new_confirmation
```

Run in the activated `basinloc` environment, with OMP/MKL/OpenBLAS/NumExpr native
threads each set to one. All directories must be new/empty. `--smoke` uses two
scenes and different seeds; it is a verification check, not publication data.

These are **two research pipelines**, not two modes of the same solver. Only Mode 1
exists in the single-source IPOPT solver. Historical nuisance/range Modes 2--4
were removed and remain recoverable from Git history.

## Mode 1 — single-source known-channel RSS start selection

Question: after objective-aware prescreening, does spatial K-means diversity improve a
three-start IPOPT budget?

Methods:

- **`top3`** — 50 LHS candidates -> RSS objective prescreen -> best 3 -> 3 IPOPT solves.
- **`prescreen_kmeans3`** — same 50 candidates and best-30 prescreen -> K=3 -> lowest-cost
  sampled member of each cluster -> 3 IPOPT solves.
- **`prescreen_kmeans_mean3`** — same clusters -> the **plain arithmetic mean of the
  points in each cluster** -> 3 IPOPT solves. This is the literal “cluster, then start
  from the mean” interpretation.
- **`hu_two_step`** — Hu et al. (IEEE TSP 2025) transformed LS + one Gauss--Newton step;
  no IPOPT.

Important: `prescreen_kmeans_mean3` was previously named the centroid diagnostic.
For ordinary Euclidean K-means, **centroid = arithmetic mean**, so these are not two
separate algorithms. The new name makes the intended operation explicit.

The corrected main runner is `experiments/large_scale_sampling_study.py`; it also
includes Top-1, best-of-N, raw Hu, ROI-projected Hu, and Hu-initialized IPOPT.
See `docs/CORRECTED_PROTOCOL.md` for current reporting and reproduction rules.
`docs/START_METHOD_STUDY.md` describes the older unbounded harness.

## Multisource pipeline — unknown-shadow paper validation

This pipeline follows the structure of Chu et al., “RSS-based Multiple Sources
Localization with Unknown Log-normal Shadow Fading”:

1. simulate multiple co-channel sources whose linear RSS contributions add;
2. sparse recovery on a localization grid;
3. K-means the active grid points;
4. form each rough source position by the paper's **sparse-power-weighted cluster
   average**;
5. refine a Fenton-Wilkinson approximate ML objective;
6. optionally update the localization dictionary and repeat (SDU).

This is a **structural reproduction**, not an exact numerical reproduction. The paper
adopts Bayesian Compressive Sensing (BCS); the default sparse front end now follows the
public Ji/Xue/Carin `BCS_fast_rvm.m` reference semantics (fixed noise variance during
basis selection, Tipping--Faul add/re-estimate/delete updates, signed active weights).
Eq. (23) uses MATLAB's default sample standard deviation (`N-1`). Literal Eq. (23)
failures are recorded rather than rescued. Parameter sweeps use paired latent scenes so
the intended factor changes without silently replacing the entire random geometry.
The strict Eq. (23) path remains the default.  An explicit research-only
`--candidate-selection spatial_nms` mode is available to test positive spatial peak
pooling without pretending that modification is part of the published algorithm.

See `docs/MULTISOURCE_PAPER_MODE.md` and the detailed
`docs/MULTISOURCE_BCS_THRESHOLD_AUDIT.md`.

The scientific threshold derivation and limits of the proposed alternatives are
in `docs/MULTISOURCE_SCIENTIFIC_RESOLUTION.md`. The later journal version has a
different title: *RSS-Based Multiple Co-Channel Sources Localization With Unknown
Shadow Fading and Transmitted Power* (DOI: 10.1109/TVT.2022.3201447). Our equation
mapping refers to the public preprint, not verified authors' end-to-end code.

## Code layout

`src/multisource.py` is the compatibility import surface. Implementation stages are:

- `multisource_model.py`: configuration, result types, scenes and matching metrics.
- `multisource_sparse.py`: BCS/FISTA backends and explicit dispatch.
- `multisource_candidates.py`: candidate selection, clustering and center matching.
- `multisource_likelihood.py`: Fenton–Wilkinson likelihood and capped SLSQP solves.
- `multisource_sdu.py`: dictionary replacement and the historical SDU pipeline.
- `multisource_restarts.py`: separate opt-in coverage/fallback policies.

The split changes organization, not algorithms. Candidate policies remain explicit
choices rather than a plugin registry. Test doubles should patch the owning module,
while existing callers can keep importing from `src.multisource`.

## Install

Recommended on Windows:

```powershell
conda env create -f environment.yml
conda activate basinloc
```

Activate the environment before running experiments; invoking its `python.exe`
by absolute path alone may omit Windows native-library search paths and crash
SciPy/SLSQP. A native-library smoke check is:
`python -c "from scipy.optimize import minimize; print(minimize(lambda x: (x*x).sum(), [1.,2.], method='SLSQP').success)"`.

For exact Windows binary reconstruction, use `environment-win64.lock.txt`, then
install `requirements-lock.txt`. CyIpopt needs the Ipopt native dependency; the
recommended environment supplies it through Conda. A pip-only installation is
not a promise that Windows wheels include Ipopt. Plotting is a pinned dependency.

```powershell
conda create --name basinloc-repro --file environment-win64.lock.txt
conda activate basinloc-repro
python -m pip install -r requirements-lock.txt
python -m pip check
python -m pytest -q
```

## Run

Tests:

```powershell
python -m pytest -q
```

Corrected Mode 1 quick/full (choose a new output directory for each run):

```powershell
python experiments/large_scale_sampling_study.py --quick --workers 1 --out-dir results/check
python experiments/large_scale_sampling_study.py --scenes 1000 --workers 4 --out-dir results/publication_n50
python experiments/large_scale_sampling_study.py --scenes 1000 --candidates 10 --survivors 10 --workers 4 --out-dir results/publication_n10
python experiments/fixed_geometry_diagnostics.py --trials 300 --out-dir results/fixed_unbounded
```

The fixed-geometry diagnostic is unbounded by default; use `--bounded` and a
separate output directory for an ROI-constrained comparison. It reports bias,
covariance trace and the empirical MSE decomposition, with no truth-based starts.

Older unbounded Mode 1 harness (retained for compatibility):

```powershell
python experiments/start_method_comparison.py --quick
python experiments/start_method_comparison.py
```

Optional Mode-1 geometry diagnostics / large replication:

```powershell
python experiments/analyze_geometry_effects.py
python experiments/geometry_focused_study.py
```

Multisource sparse-front-end diagnostic first:

```powershell
python experiments/diagnose_multisource_sparse.py
```

Multisource paper-inspired validation (after understanding the sparse diagnostic):

```powershell
python experiments/multisource_paper_validation.py --quick
python experiments/multisource_paper_validation.py --quick --candidate-selection spatial_nms
python experiments/multisource_paper_validation.py --trials 100
```

Fresh paired comparison of strict threshold, positive top-2K and spatial NMS,
with separately reported first/last/best-likelihood returns:

```powershell
python experiments/multisource_resolution.py --scenes 1000 --workers 4 --out-dir results/resolution_new
```

The full-run protocol is `docs/FULL_RUN_PROTOCOL_2026-09-07.md`; exact commands,
independent verification, and interpretation are under `audits/2026-09-07/full/`.
Do not assume a spatial heuristic or extra refinement improves localization
merely because it reduces the fitted objective. These are tested hypotheses.

## Budgeted refinement study

### Experimental coverage and candidate-failure fallback

`src/multisource_restarts.py` adds opt-in variants without changing the historical
estimators. `coverage_only` replaces three pool restarts with full-region
Latin-hypercube starts; `fallback_only` uses full-region starts when sparse
initialization fails; `coverage_fallback` combines both. Every variant retains
the best completed accepted likelihood after later failed or interrupted solves.
No starts or output-selection decisions use true source locations.

To use the experimental estimator directly on observations:

```python
from src.multisource import MultiSourceConfig
from src.multisource_restarts import restart_policy

cfg = MultiSourceConfig(candidate_selection="spatial_nms",
                        candidate_min_separation_cells=0.)
path = restart_policy(observed_rss_linear, sensor_positions, cfg,
                      seed=123, budget=5000, variant="coverage_fallback")
estimate = path["incumbent"]["estimate"] if path["incumbent"] else None
# path["fallback_used"] and path["trace"] expose recovery and solver outcomes.
```

The fixed four-way paired experiment is documented in
`docs/COVERAGE_FALLBACK_PROTOCOL_2026-09-27.md`. It uses 100 development scenes
and 500 separate confirmation scenes, with the existing 5,000-evaluation and
seven-attempt limits. Run in the activated environment with native threads set
to one, and use new output directories:

```powershell
python experiments/coverage_fallback_study.py --phase development --out-dir results/coverage_new/development
python experiments/coverage_fallback_study.py --phase confirmation --out-dir results/coverage_new/confirmation
python experiments/coverage_fallback_study.py --verify --out-dir results/coverage_new/confirmation
```

`--phase smoke` runs two distinct verification scenes. The runner verifies raw
records, independent assignment errors and likelihood moments, incumbent
selection, evaluation budgets, summaries, paired statistics and input hashes.
Greater output availability alone does not establish improved localization;
the primary outcome includes both missing outputs and errors exceeding 500 m.

### Historical dictionary-update comparison

`docs/REFINEMENT_PROTOCOL.md` defines independent sparse-pool restarts versus
dictionary updating at a common ML-evaluation allocation. The underlying
likelihood and solver tolerances are unchanged; objective-call accounting and
an optional hard cap are explicit. Sparse-stage costs remain separate, so an
equal ML cap must not be described as equal total computational cost.

```powershell
python experiments/budgeted_multisource.py --out-dir results/refinement_dev --scenes 100 --budget 5000
python experiments/budgeted_multisource.py --out-dir results/refinement_validation --phase validation --scenes 1000 --budget 5000
python experiments/verify_budgeted_multisource.py results/refinement_validation
```

Validation settings are locked; use a separate development or exploratory phase
for changes. All runs refuse nonempty output directories and preserve protocol
bytes, source snapshots, observations, starts, and interrupted/accepted traces.
`docs/REFINEMENT_LITERATURE.md` records the source-version and novelty limitations.

Generated result files are written under `results/` and ignored by Git until a final
snapshot is deliberately selected.

## Audit correction status

See `audits/2026-09-07/corrections/CORRECTIONS.md` for changes, new verification
results and remaining scientific limitations. Earlier numerical outputs are
historical: do not combine their figures with claims about the corrected code.
The corrected runners preserve exact source snapshots even when the checkout is
dirty. No release commit is created automatically from unrelated user changes.

`paper/start_method_comparison.tex` is the sole maintained manuscript.
The legacy `Paper1/` directory and its compatibility wrapper are retired; compile
from `paper/`. Recoverable historical assets and source snapshots are indexed in
[archives/README.md](archives/README.md).
Generate its current tables with
`python paper/generate_followup.py --verification-dir audits/2026-10-02` after restoring
the studies at the paths listed in the follow-up execution notes, then
compile from `paper/`. `paper/generate_results.py` belongs to the historical
single-source draft and does not build the current tables. Current reviewed PDFs
live under `output/pdf/`.

The October re-verification reports check all raw input hashes and recompute paired
intervals. To verify another run, use `experiments/verify_budgeted_multisource.py`
with `--report` to keep a new report separate from frozen evidence. Legacy reports
that omit raw hashes must be regenerated before packaging or rebuilding tables.

## Mode-1 core model

For anchor `a_i`, source position `p`, and distance `d_i = ||p-a_i||`:

```text
z_i = P0 - 10 beta log10(d_i / d0) + eps_i,
eps_i ~ N(0, sigma^2).
```

`P0` and `beta` are known. The active IPOPT solver therefore has only two decision
variables, `(x,y)`, with analytic gradient and exact Hessian.

## Scope boundary

No active old “Mode 2 = unknown P0/beta”, range-only mode, or range-bias mode exists
on this branch. Those experiments are preserved in earlier commits if they are ever
needed again. Multisource experiments are a separate pipeline, not a replacement
meaning for the old Mode 2 constant.
