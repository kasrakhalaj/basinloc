# Corrected research protocol

## What the code estimates

Mode 1 estimates only x and y. P0 and beta are known model constants, not box
constraints. The squared objective is Gaussian weighted least squares; the
optional Huber objective is a different estimator. Position bounds are optional
in the solver and enabled in the paired sampling study. Analytic gradient and
exact Hessian formulas remain in place. The optional Huber objective is not
twice differentiable at its transition, so do not describe it as globally smooth.

Mode 2 is the separate multiple-source experiment, not the old unknown-P0/beta
single-source model. It assumes the source count and path-loss exponent are known.
There is no current real LoRa/BLE-data validation.

## One maintained main study

Use `experiments/large_scale_sampling_study.py` for new bounded sampling comparisons.
The older unbounded and presentation harnesses are retained as compatibility
experiments, not competing sources of publication tables. Their conditional
summary populations are explicitly labeled. The new runner uses the existing
geometry-start function and small shared reporting/provenance utilities rather
than a new experiment framework.

Within each scene the observations are shared by all methods. Noise levels scale
the same standard-normal vector. Candidate pools are fixed across noise levels;
LHS and uniform have distinct recorded seeds. The same pool is used by methods
within a sampler. The study uses one candidate pool per sampler/scene; separate
pool-replication uncertainty is not estimated.

## Acceptance and failures

IPOPT relaxation of physical box bounds is disabled. Acceptance requires an
accepted solver status, finite final position/objective, and feasible raw output
within the declared numerical tolerance. A final objective evaluation is counted.
Boundary hit is separate from failure and uses a 5 mm tolerance in the 5 km ROI.

The main paired runner chooses the lowest-objective accepted result. If none is
accepted, it returns the best finite feasible final iterate; if no such iterate
exists, it returns the first start. These fallbacks remain failures and cannot
count as objective hits. Unexpected exceptions abort a run rather than becoming
fabricated numerical successes. Hu failure falls back to the origin and is
flagged; raw and ROI-projected versions have separate labels.

## Metrics and bounds

- Policy RMSE includes the explicit fallback; success-conditional RMSE is separate.
- Median, P90, P99, maximum, error above 1000 m, solver failure and boundary rates
  accompany RMSE. Retain denominator counts when quoting any conditional metric.
- Best-known means the lowest accepted feasible objective among tested methods,
  not a certified global solution. Agreement uses 1e-5 times (1 + absolute
  best-known objective). A failed estimate is never an objective tie or hit.
- Paired confidence intervals resample whole scenes at each noise level. They
  preserve paired errors and target the RMSE difference. They do not prove
  equivalence, and small samples can miss rare failures altogether.
- The classical CRLB bounds covariance under regular local-unbiased assumptions.
  It is not generally a floor for a biased or bounded estimator's RMSE.
- At zero noise the ratio is undefined. Geometry directions use unit-noise
  information; a zero-noise covariance limit first checks local identifiability.
- An observed active-set equality benchmark is not a formal inequality-bound
  result. Pinning-rate RMS interpolation remains only a heuristic.

Fixed-geometry diagnostics use the same truth and anchors for hundreds of noise
realizations. Their sample covariance uses divisor N, so empirical MSE equals
trace(covariance) + squared sample bias exactly. This is not a significance test
for bias. The default geometries are preselected IDs 0, 1 and 2, not selected by
observed errors. The first validation ran only geometry 0 and must be described so.

## Work accounting

The runner sums actual solve counts. Each standalone clustering policy is timed
independently; means no longer receive free clustering from the member policy.
Best-of-N does not cluster optimized endpoints and does not charge unused
prescreening. Method objective counts include screening and final verification.
Worker wall times are labeled as parallel-run measurements, not isolated serial
speedups. Hardware and load still affect runtime.

## Multi-source guardrails

The strict Eq. 23 threshold remains literal. Its failures are a reproduction
finding, not silently repaired by switching to spatial NMS. Invalid weighted
centers are structured failures too. NMS is a named modified method.

The Fenton-Wilkinson objective uses a finite sentinel for invalid probes; the
sentinel cannot qualify as a converged likelihood. Failed ML stops SDU. Retained
last-iterate SDU is not asserted to be monotone. Generation-box constraints on
powers and sigma are implementation choices, distinct from printed coordinate
constraints; positive-only is an explicitly separate ablation.

Position assignment minimizes squared distances for the RMSE metric. The main
ensemble RRMSE takes the square root *after* averaging squared trial RRMSEs.
`mean_rrmse` remains a labeled mean of per-scene RRMSE values for compatibility;
it is not the ensemble paper metric. SDU/SR-ML comparisons use common successful
trials per setting and report how many remain. Descriptive trend ranks no longer
carry an inferential p-value based on dependent setting averages.

## Reproducibility and publication status

New main runs refuse nonempty output folders. A source snapshot includes untracked
experiment code, hashes, Git state, test source and environment files. Installed
versions are recorded; the explicit Conda lock pins binary builds and the pip
lock pins the project dependency closure. Recreating that environment on a second
machine is still a release check, not something a requirements file proves.

The 100-scene validation runs and fixed-geometry check are diagnostics, not the
full corrected 1000-scene publication study. Old raw outputs and drafts remain
historical. The manuscript uses generated current validation tables and identifies
their input hashes. No theorem or field-deployment claim should be inferred.
