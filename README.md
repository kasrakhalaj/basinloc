# BasinLoc — focused start-selection study

This branch is a deliberately small, defensible version of BasinLoc. Historical
Monte Carlo, real-data, NLOS, V2/V3/V4 and application code remain available in Git
history; they are intentionally removed here so the active research question fits in
one screen.

## Question

For RSS localization with known channel parameters:

> **Does K-means start diversity improve on objective prescreening under the same
> three-IPOPT-solve budget, and how do both compare with a published two-step RSS
> estimator?**

The focused comparison has three core methods plus one centroid diagnostic:

- **Prescreen Top-3** — 50 LHS candidates -> objective score -> best 3 -> IPOPT.
- **Prescreen + K-means (best member)** — same 50 -> keep best 30 -> K-means into 3 ->
  best sampled member per cluster -> 3 IPOPT solves.
- **Prescreen + K-means (centroids)** — same prescreen/clusters -> the 3 geometric
  centroids themselves -> 3 IPOPT solves; diagnostic of the literal centroid rule.
- **Hu two-step** — bias-corrected transformed LS + one Gauss--Newton step, following
  Hu et al. (IEEE TSP 2025); no IPOPT.

See `docs/START_METHOD_STUDY.md` for the exact protocol and interpretation guardrails.

## Install

Recommended on Windows:

```powershell
conda env create -f environment.yml
conda activate basinloc
```

## Run

First run the smoke test:

```powershell
python -m pytest -q
python experiments/start_method_comparison.py --quick
```

Then the full comparison:

```powershell
python experiments/start_method_comparison.py
```

After the run, an optional anchor-geometry diagnostic can be generated without rerunning localization:

```powershell
python experiments/analyze_geometry_effects.py
```

For the fresh-geometry follow-up (100 new geometries x 100 stochastic trials, clustering rows only):

```powershell
python experiments/geometry_focused_study.py
```

This follow-up uses a new seed, so all 100 geometries are fresh relative to both the headline study and the earlier 20-geometry pilot. Each trial redraws both RSS noise and the 50-point LHS candidate cloud, giving 10,000 datasets total. Outputs go to `results/geometry_focus_100x100/` so the 20x100 pilot is not overwritten.

Generated files go to `results/` (ignored by Git until a final snapshot is selected):

- `start_method_summary.csv`
- `start_method_paired.csv`
- `start_method_records.csv`
- `start_method_comparison.json`
- `start_method_report.tex`
- `geometry_diagnostics.csv`, `geometry_associations.csv`, `geometry_group_contrasts.csv`, and `geometry_effects.json` after the optional geometry diagnostic

## Core model

For anchor `a_i`, source position `p`, and distance `d_i = ||p-a_i||`:

```text
z_i = P0 - 10 beta log10(d_i / d0) + eps_i,
eps_i ~ N(0, sigma^2).
```

The three multistart rows polish the same Gaussian least-squares objective with
IPOPT. The solver retains analytical derivatives and exact Hessians. CRLB code and its
correctness tests are retained as core validation, but CRLB is not another headline
experimental axis on this branch.

## Scope boundary

Not part of this branch's headline claim: range modes, unknown nuisance estimation,
NLOS robustness, real-data calibration, Streamlit, ML/DL, or hyperparameter searches.
Those experiments are preserved in earlier commits/branches and can be restored if the
research question changes.
