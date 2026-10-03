# Frozen reliability follow-up, 2026-10-03

Recorded before inspecting the selected cases or running the new experiments.
Maintenance checkpoint: `45b5e9f`. No solver, objective, parameter bounds,
candidate selector, or restart-policy changes are permitted in this study.

## 1. Exploratory diagnosis of the existing confirmation sample

Input: `results/coverage_fallback_2026-09-27/confirmation`, 500 scenes.
Verify its recorded raw-data and source hashes before using it. Select every
`coverage_fallback` outcome with no accepted output or matched-source RMS error
greater than 500 m, plus 28 uniformly sampled other scenes (seed 33003000).
These are selected diagnostic cases, NOT a new confirmation sample. Their
aggregate error is not an estimate of population performance.

For each selected case retain the original estimate and report geometry,
candidate support, parameter-bound hits (within 1e-6 of the corresponding
parameter range), and distance to the 1 m floor. Report the scaled full
Fenton-Wilkinson surrogate information spectrum at the truth. This is a local,
scale-dependent diagnostic, not an inequality-constrained CRLB.

Run 32 additional full-ROI Latin-hypercube starts, with at most 20,000 additional
likelihood calls per case, seed 33004000 + scene ID. Reset powers and sigma to
their fitted-bound midpoints. Select only by lowest accepted objective,
including the original incumbent. Separately evaluate the objective at truth
and refine from the true position, power, and sigma with a 5,000-call cap.
This oracle initialization is diagnostic only and NEVER part of the estimator.
All failed and interrupted solves count toward their own budget.

A lower objective means a decrease exceeding 1e-5*(1+abs(original objective));
an error improvement means at least 1 m. Report the actual paired values.
Lower objective plus lower location error is evidence of search recoverability;
lower objective without better location error is evidence that objective and
accuracy can disagree. No improvement found is not proof of a global optimum
or an information limit. The larger search budget is not an equal-cost method
comparison. The data are exact sums of lognormals, while fitting uses a
Fenton-Wilkinson approximation, so oracle-start behavior does not by itself
separate finite-sample effects from likelihood approximation error.

## 2. Fresh, paired sensor-coverage stress test

300 new independent latent scenes, seed 33010000; scene i uses seed+17*i.
Primary configuration unchanged: 2,000 m square, 90 sensors, 3 sources,
alpha=2.5, generating sigma=4 dB, source powers uniform in [2000,4000] mW;
fitted power bounds [2000,4000] mW and sigma bounds [2,12] dB.

Each latent scene generates two conditions: sensors across the full 2,000 m
square, and the same unit-square sensor coordinates scaled into the lower-left
500 m square. Sources, powers, and link-shadowing draws are identical across
the pair. Recompute exact sum-of-lognormal observations at each geometry.
This isolates sensor coverage; do not substitute the historical wider-power-
bound stress configuration.

Compare only unchanged `multistart` and `coverage_fallback`, with 7 attempted
local solves and at most 5,000 likelihood calls each. Policy seed is
seed+100000+i in both geometries. Randomize the four condition/method runs
within each scene using seed+300000+i. Use one numerical-library thread and
serial execution for timing. An equal cap is not equal actual computation;
report evaluations and elapsed time separately.

Primary outcome: paired difference (extension minus baseline) in probability
of no accepted output OR returned error >500 m in the corner condition.
Secondary: full-coverage difference and corner-minus-full difference in those
paired effects; returned count; conditional RMS, median, p90, p99, maximum;
common-output paired RMS difference; any parameter-bound-hit rate among
returned estimates; evaluations, runtime, and budget stops. Error is the RMS
over the optimal one-to-one source matching, not the worst individual source.

Use 4,000 percentile bootstrap replicates, seed 3304, resampling entire latent
scene pairs/quadruplets, not individual method outcomes or source coordinates.
Intervals are Monte Carlo uncertainty for this synthetic scene distribution,
not field-generalization intervals. Zero observed events do not establish zero
risk. The 500 m cutoff is inherited, not chosen after seeing this experiment.
Smoke test: 2 scenes, disjoint seed 33020000; exclude from the full study.

## Verification and interpretation

Before full runs, test the harness and commit its source plus this protocol.
Retain raw observations, all starts and outcomes, independent objective and
permutation-error checks, source/environment provenance, protocol hash, and
recomputed summaries/intervals. Replay geometry and measurement generation.
Run verifier under `python -O`; use explicit exceptions, not assert gates.
Complete and verify diagnosis before conducting the full coverage run.

Publish adverse findings too. No tuning on either sample, no universal-accuracy
claim, no superiority claim over external literature methods, and no measured-
data claim. The study diagnoses reliability limits; it does not promise to
remove them. Broader nuisance bounds, unknown alpha/source count, external
methods, and measured RSS remain separate future work.
