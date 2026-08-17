# Mode 1 presentation runbook

This branch adds a presentation-specific experiment without changing Mode 2.

## Problem setup

- 5 km x 5 km Tehran-centred ROI.
- 6 random anchors in every independent scene.
- Target is random and kept away from the ROI boundary.
- Known RSS channel: `P0=-30 dBm`, `beta=3`.
- Paired noise sweep: `sigma = 2, 4, 6, 8 dB`.
- 50 Latin-hypercube candidates -> best 30 survivors -> 3 IPOPT local solves.
- IPOPT position is bounded to the known 5 km x 5 km ROI.
- Position-only RSS CRLB is evaluated for every scene/noise setting and reported beside empirical error.

## Four headline initialization policies

1. `top3`: three lowest-cost prescreened candidates.
2. `prescreen_kmeans3`: lowest-cost member from each of three K-means clusters.
3. `prescreen_kmeans_mean3`: arithmetic mean of each of three clusters.
4. `geometry_neighborhood3`: best prescreened point plus/minus a displacement along the weakest local Fisher-information direction induced by the anchor geometry.

The fourth method is an experimental project method, not a literature baseline. It does not use the true target.

## Why the anchors are random

Every scene gets a fresh random 6-anchor layout and a fresh target. All methods see the **same** anchors, target, measurement and candidate cloud within that scene. This is necessary for a fair paired comparison. A fixed base seed makes the experiment reproducible; use `--fresh-seed` when you want a completely new random batch, and the actual seed is stored in the JSON output.

## Run now

First run tests:

```powershell
python -m pytest -q
```

Then smoke-test the complete presentation pipeline:

```powershell
python experiments/mode1_presentation.py `
  --quick `
  --out-dir results/mode1_presentation_quick
```

For the presentation result, use 100 independent random scenes:

```powershell
python experiments/mode1_presentation.py `
  --scenes 100 `
  --out-dir results/mode1_presentation_full
```

For another independent but still reproducible random batch:

```powershell
python experiments/mode1_presentation.py `
  --scenes 100 `
  --fresh-seed `
  --out-dir results/mode1_presentation_fresh
```

Optional external Hu two-step baseline:

```powershell
python experiments/mode1_presentation.py `
  --scenes 100 `
  --include-hu `
  --out-dir results/mode1_presentation_with_hu
```

## Files to use in the presentation

- `mode1_summary.csv`: main table by noise level and initialization method.
- `mode1_rmse_vs_noise.png`: RMSE curves plus CRLB.
- `mode1_presentation_summary.md`: ready-to-read headline table and scientific guardrails.
- `mode1_paired.csv`: paired objective win/tie/loss versus Top-3.
- `mode1_records.csv`: per-scene detailed results, including CRLB and error/CRLB.
- `mode1_anchor_layouts.csv`: actual random anchor coordinates for every scene.
- `mode1_scenes.csv`: target and anchor-geometry diagnostics for every scene.
- `mode1_presentation.json`: complete machine-readable result with seeds and metadata.

## Presentation-safe interpretation

The primary question is **initialization quality under equal IPOPT budget**, not a claim of global optimality. `best_known` is empirical. CRLB is a theoretical local benchmark and should be shown next to empirical RMSE. The anchor layouts are random across scenes, while all methods are paired on the same scene.
