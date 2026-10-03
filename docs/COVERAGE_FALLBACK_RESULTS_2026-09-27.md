# Coverage and candidate-failure fallback: results, 2026-09-27

The combined experimental variant returned 500/500 estimates versus
462/500 for the unchanged pool-restart baseline. Missing estimates or
position errors above 500 m occurred in 1.4% versus
10.0% of scenes. The prespecified paired difference
was -8.60 percentage points (95% paired bootstrap CI
[-11.40, -6.00]).

On the same 462 scenes where both returned an estimate, RMSE was
128.25 m versus 159.39 m;
difference -31.14 m (95% CI [-58.61, -5.23]).
These results concern the tested simulation distribution, not measured network data.

## What was implemented

- `coverage_only`: retain the initial sparse cluster start; replace restart slots
  2, 4 and 6 (zero-based) with joint Latin-hypercube starts across the full ROI.
- `fallback_only`: retain the original schedule when sparse initialization succeeds;
  attempt seven global starts when candidate construction fails.
- `coverage_fallback`: combine both modifications. The fallback is explicitly logged.
- Every variant returns its lowest-objective completed accepted solve. Rejected or
  budget-interrupted solves cannot erase that incumbent. Best likelihood does not
  guarantee the most accurate position, since the true location is unavailable.

The variants remain opt-in in `src/multisource_restarts.py`; historical estimators,
defaults and frozen results were not changed. Each policy has the same maximum
5,000 objective calls and seven solve attempts, using the same objective and solver.
Actual compute can differ and is reported below. No truth-informed starts or
per-scene truth-based output selection are used.

## Fresh confirmation: 500 paired scenes

| Method | Returned | No output or >500 m | Output RMSE (m) | Median (m) | p99 (m) | Mean objective calls | Mean runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multistart` | 462/500 | 50/500 (10.0%) | 159.39 | 64.84 | 673.25 | 2447.6 | 0.211 |
| `coverage_only` | 462/500 | 44/500 (8.8%) | 128.25 | 63.33 | 621.29 | 2546.3 | 0.219 |
| `fallback_only` | 500/500 | 13/500 (2.6%) | 159.77 | 64.71 | 714.25 | 2703.6 | 0.233 |
| `coverage_fallback` | 500/500 | 7/500 (1.4%) | 131.34 | 63.40 | 640.01 | 2802.3 | 0.241 |

Output RMSE and quantiles exclude missing estimates. Their denominators differ;
use the common-output comparison for paired accuracy, and the primary missing-or-
over-500 m outcome for all-scene reliability. RMSE is the square root of the mean
squared matched scene error, not the average of scene errors.

| Variant minus original | Missing or >500 m difference, percentage points (95% CI) | Common-output RMSE difference, m (95% CI) |
|---|---:|---:|
| `coverage_only` | -1.20 [-2.60, 0.20] | -31.14 [-58.61, -5.23] |
| `fallback_only` | -7.40 [-9.80, -5.20] | 0.00 [0.00, 0.00] |
| `coverage_fallback` | -8.60 [-11.40, -6.00] | -31.14 [-58.61, -5.23] |

All intervals use 4,000 paired scene resamples. Only the combined variant's
missing-or-over-500 m difference is the prespecified primary outcome; other
intervals are pointwise secondary descriptions without multiplicity adjustment.

## What still fails

The combined variant recovered 38/38
candidate-failure cases. Of these recovered estimates, 1
exceeded 500 m error; fallback-subset RMSE was
164.32 m. Producing an estimate therefore does
not imply it is reliable. Across all its returned estimates, the largest error
was 1047.66 m.

The combined variant removed 46 baseline bad outcomes and
introduced 3 bad outcomes under the prespecified threshold.
Among common-output scenes, error improved by more than 1 m in
28 and worsened by more than 1 m in
15. This is a descriptive breakdown, not another tuned
selection rule. Full-region starts broaden the search but only sample a small
number of joint source configurations; they do not guarantee basin coverage.

The synthetic generator, noise model, source count and fitting bounds are still
those of the primary experiment. Conclusions need separate tests under sensor
coverage gaps, changed propagation, other source counts and measured data.
Any further estimator tuning needs another fresh confirmation set.

## Development: 100 separate scenes

| Method | Returned | No output or >500 m | Output RMSE (m) | Median (m) | p99 (m) | Mean objective calls | Mean runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multistart` | 94/100 | 8/100 (8.0%) | 168.29 | 66.07 | 639.03 | 2528.9 | 0.221 |
| `coverage_only` | 94/100 | 7/100 (7.0%) | 112.42 | 65.86 | 465.63 | 2574.7 | 0.229 |
| `fallback_only` | 100/100 | 2/100 (2.0%) | 170.55 | 66.07 | 604.29 | 2725.1 | 0.239 |
| `coverage_fallback` | 100/100 | 1/100 (1.0%) | 119.77 | 65.86 | 472.93 | 2770.8 | 0.245 |

Development and confirmation seeds and all estimator settings were fixed in
`docs/COVERAGE_FALLBACK_PROTOCOL_2026-09-27.md` before inspecting these outcomes.
No estimator or protocol changes were made after development. The development
verifier initially rejected a baseline weighted center of 2000.0000000000002 m
at a 2000 m boundary. Only its bounds check was corrected to allow 1e-6 m
roundoff, with a regression test rejecting actual violations. Existing raw
development outputs and their original source snapshot were retained; verification
records separately identify the corrected verifier. Confirmation used that
corrected verifier from the outset.

## Validation and reproducibility

All 120 tests passed, including the nine new cases covering fallback, start
coverage, unchanged baseline behavior on successful initialization, incumbent
preservation, bounds roundoff and rejection of corrupted saved results.
Both complete studies passed verification: objective-call ceilings, accepted
bounds/status, incumbent reconstruction, independent likelihood moments and
exhaustive source-assignment errors, raw/CSV agreement, summary and paired
statistics recalculation, and source hashes. Every scene and report input is hashed.

The audit directory `audits/2026-09-27/coverage_fallback/` contains readable
summaries, metadata, protocol and verification records, plus complete ZIP archives
of both studies including raw observations, all starts, statuses, estimates and
executed source snapshots. `manifest.json` records artifact SHA-256 digests.
`paired_outcome_details.json` preserves the descriptive count breakdown above.
The two-panel figure is `output/coverage_fallback_2026-09-27.png`.

To verify an existing run in the activated environment:

```powershell
python experiments/coverage_fallback_study.py --verify --out-dir results/coverage_fallback_2026-09-27/confirmation
```

To reproduce, use the development and confirmation commands in README with
new empty output directories. Fix native numerical library thread counts to one.
Timing is local wall time and should not be generalized to other hardware.
