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

See `docs/START_METHOD_STUDY.md`.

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

## Install

Recommended on Windows:

```powershell
conda env create -f environment.yml
conda activate basinloc
```

## Run

Tests:

```powershell
python -m pytest -q
```

Mode 1 quick/full:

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

Generated result files are written under `results/` and ignored by Git until a final
snapshot is deliberately selected.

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
