# BasinLoc — focused RSS localization research

This branch has **two active research modes**. The historical nuisance/range Modes
2--4 were removed from the active solver; they remain recoverable from Git history.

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

## Mode 2 — multi-source unknown-shadow paper validation

This mode follows the structure of Chu et al., “RSS-based Multiple Sources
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

Mode 2 sparse-front-end diagnostic first:

```powershell
python experiments/diagnose_multisource_sparse.py
```

Mode 2 paper-inspired validation (only after the sparse diagnostic is understood):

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

Generated result files are written under `results/` and ignored by Git until a final
snapshot is deliberately selected.

## Audit correction status

See `audits/2026-09-07/corrections/CORRECTIONS.md` for changes, new verification
results and remaining scientific limitations. Earlier numerical outputs are
historical: do not combine their figures with claims about the corrected code.
The corrected runners preserve exact source snapshots even when the checkout is
dirty. No release commit is created automatically from unrelated user changes.

`paper/start_method_comparison.tex` is the sole maintained manuscript.
`Paper1/main.tex` includes it; the old unrelated PDF was archived recoverably.
Generate its validation table with `paper/generate_results.py --run-dir PATH`,
then compile from `paper/`. Current reviewed PDFs live under `output/pdf/`.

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
needed again. The new Mode 2 is the separate multi-source paper-validation problem.
