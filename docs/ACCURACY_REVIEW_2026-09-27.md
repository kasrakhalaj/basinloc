# BasinLoc localization accuracy review — 27 September 2026

## Scope and verification

This review addresses inaccurate localization in the current multisource study. It does not claim to audit every historical Mode-1 experiment. No estimator, frozen result, or maintained manuscript was modified.

- Ran the current suite in the activated Conda environment: **111 tests passed**.
- Reconstructed errors for single, pool multistart, and SDU incumbent across all 1,000 saved confirmation scenes. Selected accepted estimates directly from traces and enumerated all six source assignments independently of the production assignment routine.
- Maximum discrepancy from saved scene errors: **1.14e-13 m**. Recomputed selected likelihoods agree exactly with stored likelihoods using the current objective implementation. This checks consistency, not independently the correctness of that likelihood model.
- Current `src/multisource.py`, `experiments/budgeted_multisource.py`, and `experiments/multisource_followup.py` match their recorded confirmation source hashes.
- Performed five new local-refinement probes starting at true positions, powers, and shadow scale, deliberately selecting the five worst returned pool-restart scenes. These are offline diagnostics, not usable estimators or new validation performance.

Evidence: `results/followup_2026-09-13/confirmation/`; saved candidate diagnostics in the adjacent `confirmation_diagnosis/diagnosis.json`; current diagnostic script and detailed output in `tmp/accuracy_review_2026_09_27.py` and `.json`. The illustration is `output/accuracy_review_2026-09-27.png`.

## Current performance

Each scene error is the RMS of the three optimally matched source distances. Ensemble RMSE is the RMS across returned scene errors. No-output cases are reported separately, not assigned zero error.

| Policy | Returned / 1,000 | Conditional RMSE | Median returned scene error | Returned scenes over 500 m |
|---|---:|---:|---:|---:|
| One refinement | 922 | 253.15 m | 69.87 m | 76 |
| Pool restarts | 922 | 154.34 m | 60.83 m | 22 |
| SDU best likelihood so far | 922 | 174.31 m | 61.72 m | 29 |

The saved last-SDU summary separately reports 891 outputs, 230.99 m conditional RMSE, and 60 outputs over 500 m. Its conditional population differs, so its aggregate RMSE must not be treated as a paired comparison against 922 outputs.

Pool restarting has 78 missing outputs plus 22 returned errors over 500 m: **100/1,000 scenes fail that reliability criterion**. Its median of 60.83 m and conditional 99th percentile of 797.04 m reveal a substantial upper tail. The conditional mean/RMS alone does not describe reliability.

## Findings

### 1. Initial candidates can omit an entire source region

The primary configuration uses `candidate_selection='spatial_nms'` but sets `candidate_min_separation_cells=0`. Thus spatial suppression is disabled; the initial pool is effectively the strongest positive coefficients, capped at six for three sources. New multistart locations are sampled from this same pool (`experiments/budgeted_multisource.py:52`). Restarting does not introduce candidate regions missing from the original pool, although subsequent local optimization is continuous and can leave it.

Using the existing 150 m candidate-coverage diagnostic among 922 returned scenes:

| Initial coverage | Scenes | Conditional RMSE | Errors over 500 m |
|---|---:|---:|---:|
| Every true source has a candidate within 150 m | 507 | 90.05 m | 2 |
| At least one source has no candidate within 150 m | 415 | 207.41 m | 20 |

This is an exploratory association, not a causal effect or an online detector: true source locations are used to label coverage. Nevertheless, 20 of the 22 catastrophic returned cases fall in the second group.

### 2. Several catastrophic cases have substantially better accessible local solutions

| Scene | Saved pool-restart error | Error after true-parameter initialization |
|---|---:|---:|
| 645 | 1,138.72 m | 48.00 m |
| 672 | 1,034.00 m | 44.94 m |
| 77 | 1,031.27 m | 49.38 m |
| 358 | 971.30 m | 94.01 m |
| 789 | 953.57 m | 18.55 m |

All five diagnostic solves converge and achieve lower fitted objectives. For example, scene 645 improves from objective 103.61 to 35.76. This establishes that the stored estimates in these cases are not the best available solutions of the fitted objective. It does not show how to find those better solutions without truth, nor establish global optimality of the diagnostic solutions.

Across all returned restart scenes, the feasible true parameter vector itself has a lower objective than the returned point in 30/922 cases. This proves those 30 outputs are not global minima. The other 892 outputs are not thereby certified global.

### 3. Better likelihood is not the same as better location

In scene 7, SDU moves from a 99.09 m first-estimate error to a 256.76 m best-likelihood-estimate error, while the objective improves from -11.17 to -15.85. In scene 26, the error moves from 114.06 to 239.10 m while the objective improves from 26.20 to 15.23.

The objective fits noisy aggregate RSS under a Fenton-Wilkinson approximation and jointly estimates position, power, and shadow scale. The objective does not directly minimize unknown position error. These examples demonstrate the mismatch between the two goals; they do not isolate approximation bias from noise, parameter ambiguity, or other effects.

`refine_ml_slsqp` accepts solver success plus feasibility and finite likelihood (`src/multisource.py:1153`). That is an optimization-status check, not a localization-accuracy certificate.

### 4. Initial failure prevents all restarts; later SDU failure can discard usable outputs

All 78 no-output scenes for each incumbent policy fail during candidate initialization. There are no recorded ML-failure or budget-stop events in the primary confirmation summary. Increasing SLSQP iterations would not address these particular missing outputs because refinement never starts.

The budgeted policy breaks immediately on sparse candidate failure (`experiments/budgeted_multisource.py:44`). SDU subsequently encounters candidate failure on 31 additional scenes. Its incumbent survives, whereas the declared last-output policy loses the output. The main `estimate_multisource` API also returns its last refinement, or raises on a later candidate failure, rather than keeping an incumbent (`src/multisource.py:1187`). These are different output policies, not interchangeable entry points.

The default strict `paper_eq23` path is a further distinction. The older frozen 1,000-scene resolution study reports 996 initial failures for that path. Its full-vector `max(weights)-std(weights)` threshold can retain fewer than three candidates even for an ideal three-source sparse vector. The default reproduction mode must not be mistaken for the primary experimental six-candidate policy.

### 5. Poor sensor coverage is a separate, severe reliability problem

The saved controlled study restricts sensors to a lower-left 500 m square within the 2,000 m region. In those four cells, pool restarting returns every estimate but has 798–863 m conditional RMSE, with 95–97% of scene errors exceeding 500 m. The four wide-coverage cells have 71–294 m conditional RMSE and 2–12% missing-or-over-500 m outcomes.

For equal-power, 700 m source-separation cells specifically, saved RMSE is 70.96 m with wide coverage versus 835.04 m with corner coverage. These are controlled-study findings, distinct from the random-geometry primary study and from the five initialization probes above. A more aggressive optimizer alone is not demonstrated to solve coverage-limited cases.

### 6. Bounds and model conventions complicate interpretation

718/922 returned pool-restart estimates touch a power bound using a 0.01 mW tolerance. The permitted 2,000–4,000 mW range supplies simulation-generation information. This establishes bound sensitivity as an issue to investigate; it does not prove removing bounds improves accuracy.

The one-metre distance floor in `src/multisource.py:1030` creates a nonsmooth surface. The earlier correctness review flags scene 789 near that surface. Its precise contribution to localization error is not isolated here.

## Recommended order of work

1. Establish one clearly named accuracy-oriented entry point, separate from literal reproduction. Preserve best accepted likelihood outputs after later failures and expose candidate failures explicitly. Keep original policies available for research comparisons.
2. Test additional initialization coverage on a development sample: a declared mixture of sparse-pool starts and starts outside that pool. Keep total evaluation allocation and actual work reporting explicit. Do not tune using the five truth-start results or select by truth at runtime.
3. Test a declared fallback when initial candidate extraction supplies fewer than K candidates. A fallback is a new estimator variant, not an invisible repair to the reproduced algorithm.
4. Report no-output rate, median, upper quantiles, and failure-or-large-error jointly. Assess practical tolerances with the intended application; 500 m is a study threshold, not universal usability.
5. Investigate observation/model and coverage limitations separately from optimizer changes. More measurements, different geometry, or externally known nuisance parameters require separately specified experiments.
6. Evaluate any selected change on fresh untouched scenes. Preserve the current frozen artifacts and disclose changes in candidate extraction, starts, bounds, and output selection.

The present evidence supports prioritizing initialization coverage and explicit reliability handling. It does not justify promising uniformly accurate localization, changing the physics silently, or claiming that more dictionary updates must improve source positions.
