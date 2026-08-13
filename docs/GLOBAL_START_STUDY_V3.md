# Global-start study V3: budget, basin and cost-aware design

## Why V3 exists

The V2 quick run produced a useful negative result: three random starts reached the
best-known objective on every quick dataset, even though the independent high-budget
probe observed multiple optima on many datasets. That means the old question —
"does K-means beat three random starts?" — is too coarse. If the best basin is large,
three random starts can make every reasonable policy look identical.

V3 asks a sharper question:

> **When the local-solve budget is genuinely limited, and especially when the
> independent reference probe observes multiple basins, does structured start
> selection increase best-objective discovery enough to justify its screening cost?**

The core RSSI measurement model, objective, analytic gradient/Hessian and IPOPT solver
are unchanged. V3 changes only the experimental design and reporting.

## 1. Nested local-solve budget sweep

Every strategy selects three starts once. Results for budgets 1, 2 and 3 are then the
nested prefixes of exactly that same ordered start list:

- budget 1: use start 1;
- budget 2: use starts 1–2;
- budget 3: use starts 1–3.

This avoids spending six solves for a 1+2+3 sweep and makes the comparison paired.
Because the set of tried starts only grows, the best objective found by one strategy
must never become worse as budget increases. V3 writes a monotonicity audit and raises
an error if this invariant is violated.

For K-means, cluster IDs are not meaningful. Therefore V3 orders the three clusters by
the lowest screening cost of a member in each cluster before forming the budget
prefixes. Budget 1 is thus the most promising cluster, not arbitrary cluster label 0.

## 2. Strategy families

The same seven families are retained:

- `random` — no objective screening;
- `top_profiled_cost` — globally lowest screened costs;
- `kmeans_centroid` — historical spatial-centroid baseline;
- `kmeans_best_member` — **primary clustering policy**, one low-cost sampled member per
  cluster;
- `reduction` — cost-aware MLSL-style reduction;
- `hu_plus_top` — Hu transformed-LS start followed by top screened starts;
- `differential_evolution` — profiled-objective DE start search.

The centroid is deliberately kept as a baseline, not promoted as the main clustering
method. A spatial centroid minimizes K-means inertia, not localization objective.

## 3. Two different meanings of “hard”

V2 used `easy / medium / hard` for geometry strata. Those labels are based on
Fisher-information/CRLB, conditioning and convex-hull diagnostics. They describe how
informative the measurement geometry is; they **do not** directly measure how hard the
nonlinear objective is for IPOPT.

V3 therefore calls them **information strata**.

Optimization difficulty is measured separately from the independent high-budget
reference probe. For every dataset and mode V3 records:

- number of distinct observed optima;
- fraction of converged reference starts that reach the best observed objective;
- objective gap to the second distinct observed optimum;
- maximum spatial spread of converged reference solutions.

The descriptive basin regimes are:

- `single_observed` — only one optimum observed by the probe;
- `multi_best_common` — multiple optima observed and at least half of converged
  reference starts reach the best objective;
- `multi_best_rare` — multiple optima observed and fewer than half reach the best
  objective.

These labels are empirical diagnostics, **not proofs** of the true number or volume of
basins.

## 4. Where initialization should be judged

V3 reports results overall, but the important subsets are:

- `basin_multi` — reference observed more than one optimum;
- `basin_multi_best_rare` — best observed basin was relatively difficult for the
  high-budget probe to hit;
- `info_hard_basin_multi` — poor information geometry *and* observed multimodality.

If a policy cannot beat random even on these subsets at budget 1 or 2, there is little
scientific basis for claiming that the policy improves global initialization.

## 5. Computational-cost accounting

A start policy is not useful merely because it reduces IPOPT iterations after spending
many extra objective evaluations to choose the start.

For each strategy/budget V3 separately records:

- selection objective evaluations;
- conditional nuisance-profile calls during selection;
- selection wall time;
- nuisance-profile calls needed to lift selected mode-2 positions to `(x,y,P0,beta)`;
- local IPOPT objective and gradient evaluations;
- IPOPT iterations;
- local-solver wall time;
- `total_counted_objective_evals = selection + local`;
- `total_strategy_wall_s = selection + local solver`.

For Mode 2, a profiled screening evaluation is more expensive than a plain objective
call because it solves the small conditional `(P0,beta)` problem. That cost is therefore
also reported explicitly as `profiling_calls` rather than hidden inside one generic
count.

`random` intentionally has no screening-objective cost. This makes it a strong and
honest baseline.

## 6. Optional K-means hyperparameter grid

After the budget study shows whether start selection contains a useful signal, V3 can
run a full grid for the primary `kmeans_best_member` policy at a fixed three-solve
budget:

- candidate count: `30, 50, 80`;
- survivor fraction: `0.4, 0.6, 0.8`;
- K: `3, 4, 5`.

That is 27 configurations. Within one dataset and candidate-count setting, the same
screened cloud is reused across survivor fractions and K values so those axes are not
needlessly confounded by a new candidate draw each time.

The paired hyperparameter baseline is `(50 candidates, 0.6 survivor fraction, K=3)`.
The hyper grid is optional because it adds many local solves and should not be run
before the main quick study passes its correctness audits.

## 7. ML/DL is prepared, not prematurely trained

V3 writes an `_ml_features.csv` table for a possible later policy-selection model.
Feature columns are available **before** local solving:

- anchor-only spacing/spread/anisotropy statistics;
- RSS measurement summary statistics;
- candidate-cost quantiles and top-cost gap;
- K-means silhouette and cluster-size diagnostics.

Ground-truth-dependent CRLB/FIM strata and high-budget reference diagnostics are kept
only as audit labels and are not allowed as model inputs. This prevents target/reference
leakage.

The table also stores the best budget-1 strategy family/families as an outcome label.
Do not train a learned policy until V3 demonstrates a repeatable hand-designed
policy-selection signal on held-out geometries.

## 8. Commands

First run the main smoke study **without** the hyperparameter grid:

```powershell
python experiments/global_start_study_v3.py --quick
```

The quick main design uses 6 geometries × 3 noise realizations × 2 RSSI modes. It still
runs only three local solves per strategy and derives budgets 1/2/3 from prefixes, so
the main solve count stays comparable to V2.

If the quick report and budget monotonicity audit look sane, run the quick hyper grid:

```powershell
python experiments/global_start_study_v3.py --quick --hyper-sweep
```

Full main study:

```powershell
python experiments/global_start_study_v3.py
```

Full main + full 27-cell hyperparameter grid:

```powershell
python experiments/global_start_study_v3.py --hyper-sweep
```

Default full solve counts are approximately:

- main study: **36,720 local solves**;
- optional hyper grid: **58,320 additional local solves**;
- both together: **95,040 local solves**.

So do **not** jump directly to the full hyper run.

## 9. Outputs

For `experiments/global_start_v3_results.json`, V3 also writes:

- `_records.csv` — one row per dataset / strategy / budget;
- `_summary.csv` — overall and subset summaries;
- `_paired_vs_random.csv` — paired comparisons against random for the most relevant
  basin subsets;
- `_dataset_diagnostics.csv` — information-vs-basin diagnostics;
- `_budget_audit.csv` — nested-budget monotonicity correctness check;
- `_hyper_records.csv` and `_hyper_summary.csv` — optional K-means grid;
- `_ml_features.csv` — leakage-conscious pre-solver features for later ML work;
- `_report.md` — presentation-ready summary and guardrails.

## 10. Claims V3 can and cannot support

Safe claims after a sufficiently large run:

- whether a structured policy improves best-objective discovery over random at budgets
  1, 2 or 3;
- whether that improvement is concentrated on observed multi-basin datasets;
- how much objective-screening/profiling cost is paid for the improvement;
- whether the objective-aware K-means representative is better than the historical
  centroid;
- sensitivity of `kmeans_best_member` to candidate count, survivor fraction and K.

Not safe:

- that the empirical reference is a mathematically proven global optimum;
- that FIM/CRLB `hard` means optimization-hard;
- that a lower objective always means smaller ground-truth localization error;
- that ML/DL is useful before a stable learnable policy-selection signal exists.
