# Global-start study V2: preregistered design

## Research question

The study asks whether structured initialization improves the **best local optimum found by IPOPT** under a fixed local-solve budget on noisy RSSI localization problems.

The primary comparison is not localization error alone. A global/start-selection method does not know the ground-truth target; it only sees the objective. Therefore the primary endpoint is:

\[
\text{objective regret}=J_{\text{strategy}}-J_{\text{best-known}}\ge 0.
\]

Localization error is retained as a secondary outcome.

## Why V2 was needed

The first global-start script was useful as a pilot but was not strong enough for a research claim:

1. one 50-point candidate cloud was reused across all noise trials of a geometry;
2. the best-known reference came only from the 30 survivors of that same cloud;
3. K-means used the spatial centroid, which minimizes spatial inertia rather than the localization objective;
4. profiled mode-2 screening selected positions using conditionally optimal `P0,beta`, but IPOPT was then initialized at nominal nuisance values;
5. the Differential Evolution comparator used a fixed-`P0,beta` RSS objective even in mode 2;
6. the old noiseless tests contained wording that incorrectly implied one optimum was required for clustering to be meaningful. In fact, start selection is useful precisely when noisy problems can expose multiple basins.

V2 fixes these design issues without changing the core localization objective or IPOPT solver.

## Experimental unit

One dataset is one tuple:

- randomized anchor geometry;
- randomized target location;
- one independent RSS noise realization;
- one fresh LHS candidate cloud.

The candidate cloud is regenerated for every dataset and shared across modes 1 and 2 for paired comparison.

## Geometry robustness

Random target/anchor pairs are scored using RSS Fisher-information and convex-hull diagnostics. The complete set is divided into equal-count `easy`, `medium`, and `hard` strata using the existing `geometry_strata` rule.

The full default design uses 18 geometries (6 per stratum) and 20 noise realizations per geometry. With two RSSI modes, seven three-start strategies, and a 30-solve reference, this schedules **36,720 local solves**. Geometry, rather than individual noise trial, is the resampling unit for bootstrap confidence intervals.

## Start policies

Every policy gets exactly three local IPOPT solves.

- `random3`: three random candidates; no screening-objective evaluations are required.
- `top3_profiled_cost`: the three lowest-cost samples from the 50-point screen.
- `kmeans_centroid3`: historical K-means; one spatial centroid per cluster.
- `kmeans_best_member3`: same K-means partition, but the lowest-cost sampled member of each cluster is used instead of the centroid.
- `reduction3`: finite cost-aware reduction rule; if it naturally returns fewer than three starts, the budget is topped up by the best remaining screened points.
- `hu_plus_top2`: transformed-LS Hu initializer plus the two best screened positions.
- `differential_evolution3`: Differential Evolution with a 50-evaluation selection budget, using the active mode's profiled objective.

The local-solve budget is equal. Selection-stage objective evaluations are reported explicitly rather than hidden; `random3` is intentionally cheaper.

## Nuisance initialization control

For mode 2, every selected position is converted to a full `(x,y,P0,beta)` start by profiling `P0,beta` at that position before IPOPT.

This is essential. Otherwise a start-policy comparison would mix two questions:

1. which **position** start is better;
2. whether the nuisance variables happened to start near useful values.

V2 isolates the first question.

## K-means centroid vs best cluster member

The historical centroid is

\[
c_j=\frac{1}{|C_j|}\sum_{p\in C_j}p.
\]

It is optimal only for squared spatial distance. It need not have low localization cost.

V2 also tests

\[
p_j^*=\arg\min_{p\in C_j}J_{\text{profiled}}(p),
\]

which retains one representative per spatial cluster while choosing an actually promising sampled member.

## Best-known reference

The reference is intentionally stronger and independent of the 50-point strategy cloud:

- 200 fresh LHS candidates by default;
- 80 survivors;
- 30 local solves selected from a union of low-cost, reduction-style, and cluster-diverse reference starts;
- all strategy solutions are also allowed to improve the final best-known objective.

This makes objective regret non-negative while avoiding the false claim that the reference is a mathematically proven global optimum.

## Diagnostics

For every dataset and strategy, V2 records:

- best-known success;
- objective regret;
- position error;
- converged local solves;
- IPOPT iterations;
- local objective and gradient evaluations;
- local solver runtime;
- selection objective-evaluation budget;
- nuisance-profiling call count;
- K-means silhouette and cluster sizes;
- reduction radius and number of sampled local minima;
- number of distinct optima observed by the high-budget reference probe.

The last diagnostic is especially important: if a dataset exposes only one observed optimum, all reasonable start policies should tie. Start-selection value should be evaluated mainly on the datasets where multiple optima are actually observed.

## Statistical reporting

Summaries are reported overall and separately for easy/medium/hard geometry strata.

Success-rate and median-regret confidence intervals use a **geometry-level bootstrap**, so repeated noise realizations within one geometry are not incorrectly treated as fully independent geometry evidence.

Each structured strategy is also compared *paired* with `random3` on exactly the same dataset. The report includes win/tie/loss rates and a geometry-bootstrap confidence interval for the mean objective-regret difference.

## Commands

Smoke run:

```bash
python experiments/global_start_study_v2.py --quick
```

Full default run:

```bash
python experiments/global_start_study_v2.py
```

Custom run:

```bash
python experiments/global_start_study_v2.py \
  --n-geometries 30 \
  --n-trials 30 \
  --bootstrap-reps 2000 \
  --output experiments/global_start_v2_results.json
```

`n_geometries` must be a multiple of three so the difficulty strata have equal size.

## Generated outputs

For `global_start_v2_results.json`, the script also writes:

- `global_start_v2_results_records.csv` — one row per dataset/strategy;
- `global_start_v2_results_summary.csv` — aggregate and stratum-level summaries;
- `global_start_v2_results_paired_vs_random.csv` — paired comparisons;
- `global_start_v2_results_dataset_diagnostics.csv` — observed single-/multi-optimum diagnostics;
- `global_start_v2_results_report.md` — presentation-ready result table and interpretation guardrails.

## What would justify ML/DL next?

Do not train a model to choose starts until V2 establishes that start selection contains a learnable signal. A sensible next stage exists if the structured policies materially beat random on hard/multibasin datasets but no single hand-designed policy dominates everywhere. Then geometry metrics, candidate-cost statistics, cluster diagnostics, noise level, and solver-history features can define a supervised policy-selection problem.

If all policies tie because IPOPT almost always reaches one optimum, adding deep learning would add complexity without solving a demonstrated problem.
