# Coverage and candidate-failure fallback experiment, version 1

Fixed before examining any new development or confirmation outcomes.
This is an experimental variant comparison, not an alteration to Chu reproduction
or to the previously frozen BasinLoc results. No universal improvement is assumed.

## Four paired policies

All use the primary multisource configuration: 2,000 m square ROI, 90 uniformly
distributed sensors, 3 sources, 441 initial grid points, alpha 2.5, shadow 4 dB,
generation-box nuisance bounds, positive top-6 pool (NMS radius zero), the existing
SLSQP objective/tolerances and midpoint power/shadow initialization.

1. `multistart`: the unchanged historical pool-restart policy.
2. `coverage_only`: cluster start, pool, global, pool, global, pool, global.
   Initial candidate failure still returns no estimate.
3. `fallback_only`: exactly the baseline schedule on successful initialization;
   if sparse candidate construction fails, use seven global starts instead.
4. `coverage_fallback`: the coverage schedule plus the same global fallback.

Global starts are Latin-hypercube samples in the joint 2K-dimensional position
box, reshaped into K source locations. They do not use truth, power estimates,
candidate-error labels, or the previously diagnosed worst scenes. All policies
return their lowest-objective completed accepted estimate, retained after later
solver failure or budget exhaustion. Budget-interrupted iterates are not accepted.

Each standalone policy has at most 5,000 objective evaluations (including finite
differences and final verification) and seven local-solver attempts. No extra
objective prescreening. Preprocessing time is recorded separately; equal allocation
does not mean equal realized evaluations or total runtime. Pool draws are consumed
at every noninitial step even if coverage replaces that draw, preserving paired
pool-start identities. Global-coverage and fallback streams use seed offsets
800000 and 900000; historical pool RNG offset is 700000.

## Samples fixed in advance

- Development: 100 scenes, base seed 2026092701.
- Confirmation: 500 fresh scenes, base seed 2026102701.
- Smoke: 2 scenes, base seed 2026112701; excluded from inference.

For scene i: geometry seed = base + 17*i; policy seed = base + 100000 + i;
method-order seed = base + 200000 + i. These ranges do not overlap each other
or the earlier frozen experiments. Identical latent geometry and noise are shared
across methods in each scene. Method execution order is randomized, with native
math threads capped at one. No changes will be made after seeing development
results without explicitly versioning this protocol before fresh confirmation.

## Outcomes and interpretation

Primary: coverage_fallback minus multistart in the paired probability of
no output OR matched scene RMS position error greater than 500 m.
Report a 95% paired percentile-bootstrap interval (4,000 resamples, seed 271).

Secondary: all other variants versus baseline; no-output difference; output
recovery count; median, 90th/99th percentiles, maximum, conditional RMSE;
RMSE differences on common-output scenes only; fallback-subset accuracy;
mean actual objective calls and wall time. Separate a declared ROI-diagonal
missing-output decision score from observed localization error. Secondary
intervals are pointwise, not multiplicity-adjusted claims. A narrow threshold
advantage is not evidence of universal superiority.

Save protocol bytes, configs, exact executed source snapshots/hashes, raw scenes,
all starts and statuses, incumbents, errors, summary and paired outcomes. Refuse
nonempty output folders. Verify raw/CSV agreement, assignment errors, objective
values, incumbent preservation, budgets, source hashes and raw input digests.

No automatic replacement of the historical default. Report negative or mixed
results, and retain all four policies. Do not use confirmation truth to tune an
estimator, discard scenes, or select per-scene outputs.
