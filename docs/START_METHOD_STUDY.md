# Focused RSS start-method study

This document describes the older unbounded harness. For new bounded sampling
experiments, use `docs/CORRECTED_PROTOCOL.md` and the corrected large-scale runner.
The presentation harness's legacy `hu_two_step` key includes ROI projection;
the corrected runner distinguishes raw and projected Hu explicitly.

## Research question

> Under the same RSS measurement model and the same three-local-solve budget, does
> K-means add useful start diversity beyond simply choosing the three lowest-cost
> prescreened candidates? How do both compare with the low-complexity two-step
> estimator of Hu et al. (2025)?

This branch intentionally narrows BasinLoc to **Mode 1 only** for the headline study:
RSSI localization with known `P0` and path-loss exponent `beta`. That matches the
known-channel assumptions of the Hu et al. estimator and removes nuisance-parameter
confounds from the clustering question.

## Three core methods plus one arithmetic-mean diagnostic

### 1. `top3` — prescreening only

1. Draw 50 2-D starts by Latin hypercube sampling.
2. Evaluate the same Gaussian RSS objective used by IPOPT once at each point.
3. Keep the 30 lowest-cost candidates.
4. Run IPOPT from the best three candidates.
5. Keep the converged solution with lowest objective.

### 2. `prescreen_kmeans3` — prescreening plus spatial diversity

Steps 1--3 are **identical** to `top3`. Then:

4. K-means cluster the 30 survivors in `(x,y)` into three clusters.
5. Select the lowest-cost *sampled member* of each cluster (not the centroid).
6. Run IPOPT from those three starts and keep the best converged solution.

This is the clean clustering ablation: same candidate cloud, same prescreen, same
three local solves. The only changed component is start diversity.

### 3. `prescreen_kmeans_mean3` — literal arithmetic-mean diagnostic

Steps 1--4 are identical to `prescreen_kmeans3`, but the three geometric K-means
arithmetic means themselves initialize IPOPT instead of selecting sampled low-cost members.
This row directly tests the common/explicit interpretation "cluster, then optimize from
the arithmetic means." It is treated as a diagnostic rather than a separate tuned method.

### 4. `hu_two_step` — literature baseline

The known-noise estimator of Hu et al. is implemented as a standalone estimator:

1. Bias-correct the log-normal transformation and solve the transformed linear
   least-squares problem for a consistent position estimate.
2. Run **one Gauss--Newton update** on the equivalent log-distance least-squares
   objective.

It uses no IPOPT. Therefore it is not described as an equal-compute multistart method;
its runtime and evaluation counts are reported separately. The paper's consistency and
asymptotic-efficiency guarantees are asymptotic in the number of measurements/sensors,
so with 10 anchors this experiment treats Hu's method as a finite-sample literature
baseline rather than assuming the asymptotic theorem must be numerically exact.

Reference: S. Hu, G. Zeng, W. Xue, H. Fang, J. Wu, and B. Mu,
"RSS-Based Localization: Ensuring Consistency and Asymptotic Efficiency,"
*IEEE Transactions on Signal Processing*, vol. 73, pp. 5257--5272, 2025,
DOI: `10.1109/TSP.2025.3641941`.

## Independent reference and empirical best-known objective

Every geometry/noise dataset gets an **independent 200-point candidate cloud**. A
high-budget set of 30 objective-good and spatially diverse starts is polished by IPOPT.
Its lowest converged objective is recorded as `independent_reference_objective`.

After the four tested methods are evaluated, `best_known_objective` is defined as the
minimum objective actually observed across the independent reference and all tested
methods. This avoids mislabeling a tested solution that beats the reference as merely
"zero regret" against an outdated reference value. It is still an empirical
best-known value, not a proof of global optimality.

## Primary outputs

`experiments/start_method_comparison.py` writes four machine-readable files plus one
LaTeX report:

- `results/start_method_summary.csv` — accuracy and best-known recovery;
- `results/start_method_paired.csv` — paired comparison against `top3`;
- `results/start_method_records.csv` — one row per dataset/method;
- `results/start_method_comparison.json` — complete reproducibility record;
- `results/start_method_report.tex` — three publication-style tables.

The three report tables are deliberately simple; both K-means variants appear as separate rows:

1. **Accuracy:** best-known hit rate, median/RMSE/P90 position error, objective regret.
2. **Paired ablation:** win/tie/loss and deltas relative to `top3`.
3. **Cost:** screening evaluations, IPOPT solves/evaluations, wall time.

## Anchor-geometry diagnostic

After the headline run, use the existing result file to check whether the rare
K-means wins/losses are concentrated in particular anchor layouts:

```powershell
python experiments/analyze_geometry_effects.py
```

This **does not rerun localization**. It regenerates each recorded anchor/target
geometry from the experiment seed and writes:

- `results/geometry_diagnostics.csv` — one row per geometry with anchor-target
  distances, mean anchor separation, bearing balance, maximum bearing gap,
  `gdop_proxy`, Mode-1 RSS CRLB, and per-geometry K-means win/tie/loss counts;
- `results/geometry_associations.csv` — exploratory Spearman rank associations
  between geometry metrics and rare non-tie/loss rates, including a Benjamini--Hochberg
  FDR-adjusted q-value across the exploratory association table;
- `results/geometry_group_contrasts.csv` — descriptive all-tie versus any-non-tie
  geometry summaries;
- `results/geometry_effects.json` — complete diagnostic record.

The association analysis is explicitly exploratory. With only 18 geometries and
sparse non-ties it can motivate a later geometry-aware policy, but it is not evidence
that anchor geometry *causes* clustering to win or lose.

## Fresh-geometry focused follow-up

To probe the exploratory anchor-geometry signal without expanding the headline claim,
run a separate focused replication:

```powershell
python experiments/geometry_focused_study.py
```

It uses **100 fresh geometries x 100 stochastic trials** (10,000 datasets total) and only the three equal-budget
multistart rows: `top3`, `prescreen_kmeans3`, and `prescreen_kmeans_mean3`. The
seed is deliberately different from both the 18-geometry headline study and the earlier
20-geometry pilot, so all 100 anchor/target layouts are fresh. The prespecified diagnostic of interest is
the association between `max_dist_m` (target-to-farthest-anchor distance) and the
K-means non-tie rate versus Top-3. Each trial redraws both RSS noise and the 50-point LHS candidate cloud, so the measured non-tie rate averages over the full randomized start-selection mechanism rather than noise alone. The 100 trials make each geometry-specific non-tie rate stable, while the independent geometry sample size is now 100. This is the large replication used to decide whether the earlier geometry association is reproducible.

Outputs are written under `results/geometry_focus_100x100/` so the earlier 20x100 pilot outputs are preserved.

## Run order

Quick smoke test:

```powershell
python experiments/start_method_comparison.py --quick
```

Full study:

```powershell
python experiments/start_method_comparison.py
```

The full default is 18 geometries x 20 noise realizations.

## Interpretation rule

The study is successful even if K-means does **not** beat prescreening. The scientific
question is whether diversity adds measurable value after objective-aware screening.
The arithmetic-mean diagnostic additionally tests whether using the literal cluster centers changes
that conclusion. A tie or loss is a valid negative ablation, not a failed project.
