# Refinement protocol v1: allocated ML budget, explicit front-end cost

Frozen before new development/validation outputs are examined. Research question:
does dictionary updating improve reliability beyond independent restarts from
the same positive sparse candidate pool? This is not a new-solver study.

## Fixed methods

All methods use positive top-2K (existing NMS selector with radius zero), the
same observations, original grid, midpoint nuisance initialization, and first
weighted-K-means start. No ground-truth position initializes any optimizer.

- SR-ML: one completed refinement, an inexpensive reference.
- Pool multistart: first weighted-K-means start plus six independent uniform
  K-subsets without replacement within each draw from the same positive pool.
  Powers/sigma reset to their original midpoint for each independent solve.
  Select the best accepted likelihood, never the best ground-truth error.
- SDU last: up to seven original dictionary-update/refinement iterations.
- SDU incumbent: same SDU trajectory, best accepted likelihood so far.

Primary allocation: at most **5000 ML objective evaluations per method**, including
finite-difference probes, unsuccessful solves and final objective verification.
Every new solve receives only the remaining allocation. Budget-interrupted
probes are not accepted solutions. An existing accepted incumbent survives.
Seven attempts is an additional common cap. Early termination need not consume
the allocation: this is equal allocated ML budget, not equal actual work.
SR-ML intentionally uses only one refinement and is not an equal-work comparator.

Sparse recovery is not an ML objective evaluation. Its invocation count, elapsed
time and total wall time are reported separately. Do not claim equal total cost
from equal ML evaluation caps. Time each standalone path including its own
preprocessing; do not charge free BCS reuse across competing methods. Last and
incumbent are summaries of one SDU path and do not triple-count actual work.
Primary runs are serial, with native threads capped at one and method order
randomized per scene. Runtime includes OS interference, not a hardware invariant.

## Samples and claims

- Development: seed 4700911, 100 scenes, budgets 2000 and 5000; debugging only.
- Validation: seed 5700911, 1000 scenes, fixed primary budget 5000.
- Primary comparison: SDU incumbent minus pool multistart, common-successful
  paired RMSE plus unconditional failure difference and exact paired discordance.
- Secondary comparisons: SDU last vs multistart, incumbent vs last, incumbent vs
  SR-ML. Report all; pointwise intervals are not simultaneous inference.
- 1000 trials give roughly 1 percentage-point Monte Carlo standard error near
  a 10% failure rate. This does not guarantee adequate RMSE-tail precision.
- Separate exploratory one-factor sweeps: 100 paired scenes per setting,
  seed 6700911, sigma 2/4/8 dB, sensors 60/90/140, sources 2/3/6, grid 121/441,
  and positive-only vs generation-box nuisance bounds. Never pool settings as
  independent geometries or tune methods using these results.

Record candidate failure, rejected ML solve and budget stopping separately.
Large-error events use a predeclared 500 m matched scene RMSE threshold. A
best-known objective miss uses only empirical accepted solutions across methods,
not a global-optimality claim. Missing-output ROI-diagonal penalties are separate
decision scores, never observed localization RMSE. All prior examined data are
development evidence. Save raw observations, starts, traces, seeds, protocol
bytes, package versions and exact source snapshots; refuse nonempty output paths.

No new measured-data or universal superiority claim follows from this phase.
