# Full-run scientific findings

## Bottom line

The project now supports a defensible **simulation audit and ablation study**,
not a demonstrated universally better localization algorithm. The strongest
result is a mathematical explanation of why the literal sparse threshold can
discard true sources even after perfect recovery, followed by transparent tests
of alternatives. The data do not support making K-means or spatial NMS the main
performance contribution. Retaining a likelihood incumbent is useful here, but
is not a novel optimization principle or an equal-cost superiority result.

## What was run

| Experiment | Scope | Actual work / records |
|---|---|---|
| Mode 1, N=50 | 1000 scenes, six noise levels, 15 methods | 762,000 IPOPT solves; 90,000 method records |
| Mode 1, N=10 | Same scene/noise design, smaller start pool | 282,000 IPOPT solves; 90,000 method records |
| Fixed geometry | IDs 0/1/2, 300 realizations, four noise levels, both domains | 381,600 IPOPT solves |
| Fresh multi-source | 1000 paired scenes; three candidate policies; seven-step traces | 12,700 actual ML refinements; 9000 derived method records |
| Positive-only sensitivity | First 100 fresh scenes; same policies | 1318 actual ML refinements |
| Existing non-quick sweeps | 47 settings x 30 trials x three methods; strict and NMS | 4230 method records per version |
| Ideal threshold | K=2/3/6, N=121/441 | 300,000 unique power vectors, paired into 600,000 vector/grid checks |

The single-source total is **1,425,600 IPOPT solves**. Reusing a trajectory to
report first, last and incumbent outputs does not count as three executions.
The sweeps are the repository's complete default matrix, **not** the published
5000 trials per setting. The old Mode-1 seeds were reused: this is a corrected
computational replication, not an independent confirmation. Only the new primary
multi-source sample uses the fresh predeclared seed 2650907.

## Mode 1: K-means superiority is not demonstrated

Paired LHS member-selection minus LHS Top-3 RMSE at N=50:

| RSS sigma (dB) | Difference (m) | Paired pointwise 95% interval (m) |
|---|---:|---:|
| 0 | +3.05 | [-33.32, +38.39] |
| 2 | +2.27 | [-0.45, +6.27] |
| 4 | +17.78 | [-10.51, +56.05] |
| 6 | +12.68 | [-1.19, +32.96] |
| 8 | +18.93 | [-1.01, +46.96] |
| 10 | +1.24 | [-17.78, +20.00] |

Positive means worse position RMSE for members. All six intervals include zero.
All six corresponding N=10 intervals also include zero, with mixed signs.
This does not prove equivalence. It does mean that the present results do not
justify a general member-selection advantage. Keep Top-3 as the simple baseline;
retain members and arithmetic means as ablations, not presumed basin detectors.

Optimization and statistical performance are different. At 4 dB, members win
the fitted-objective comparison on ten scenes and lose on one, but their RMSE is
17.78 m worse. Fitting noisy observations better need not move an estimate closer
to the unobserved true position. Similarly, best-of-50 is an optimization
reference, not an oracle minimum-error estimator or a global certificate.

### Why the noiseless RMSE is not zero

For N=50, LHS Top-3 has seven errors above 1 m in 1000 noiseless scenes.
These are accepted local solutions, not reported solver failures. Those rare
errors produce 48.63 m RMSE; the maximum is 908.61 m. Because fewer than 1% of
scenes are affected, P99 is still effectively zero. Therefore **P99 alone also
misses this failure mode**. Inspect maxima and empirical best-known hit rates.
Members likewise have seven such errors; means have ten. Best-of-50 and
Hu-initialized IPOPT have none above 1 m in this particular noiseless sample.

At 10 dB, raw Hu has 132.4 km RMSE and a 2850.9 km maximum, while the ROI-projected
version has 1961.9 m RMSE and Hu-initialized IPOPT has 1648.8 m RMSE. This exposes
high-noise/six-anchor instability of the raw estimator, not a failure status.
Projection changes the estimator; it must not be silently merged with raw Hu.
The literature's asymptotic claim is not established for these six anchors.

## Bias, covariance and the regular CRLB

For unbounded best-of-50 at 0.1 dB:

| Geometry | Bias norm (m) | tr(Cov), m² | MSE, m² | RMSE / regular CRLB |
|---|---:|---:|---:|---:|
| 0 | 0.7073 | 356.4675 | 356.9678 | 1.03066 |
| 1 | 1.5009 | 164.6610 | 166.9138 | 0.97214 |
| 2 | 0.0744 | 132.6787 | 132.6843 | 1.01254 |

The empirical identity is MSE = tr(Cov) + squared bias, using divisor 300.
The bias norm is a sample estimate, not automatically evidence of nonzero
population bias. The accompanying diagnostic CSV includes coordinatewise bias
intervals and noise-realization bootstrap intervals for the ratio.
At 0.1 dB, the ratio intervals are [0.966,1.096], [0.907,1.038] and
[0.956,1.071]: all include one. One coordinatewise bias interval excludes zero
nominally; these multiple pointwise diagnostics are not a simultaneous bias test.

At 6 dB, unbounded best-of-50 ratios are 0.562, 1.498 and 1.645 for geometries
0, 1 and 2. Thus the small-noise results are consistent with local regular
behavior, **but finite-noise ratios do not approach one monotonically from above**.
Geometry 0 is an explicit counterexample to that stronger story. Bias, nonlinear
mapping, geometry and solution selection all matter. Even without ROI bounds,
this estimator need not satisfy the unbiased/local-unbiased conditions of the
classical covariance bound. A ratio below one is not by itself a CRLB violation.

Bounded results are kept separate. For example, geometry 2 at 6 dB has a 6.67%
boundary-hit rate for best-of-50; its RMSE is 1000.71 m rather than the unbounded
1122.49 m. This is a changed estimator, not evidence of super-efficiency. No
formal inequality-constrained CRLB is claimed, and no inferred active set is
presented as a proved boundary law.

## Multi-source: the threshold limitation is analytical

For K exact positive coefficients p_k padded with N-K zeros,

```text
std² = [sum(p_k²) - sum(p_k)²/N] / (N-1).
All sources survive max(p)-std iff max(p)-min(p) <= std.
```

With [3800,3000,2200] mW and N=441, only the 3800 mW source survives.
This counterexample requires no noise or BCS error. At fixed K and powers,
adding enough zeros shrinks the standard deviation toward zero, pushing the
threshold toward the largest power. Positive normalization cannot fix it.
See `docs/MULTISOURCE_SCIENTIFIC_RESOLUTION.md` for the derivation, its assumptions
and the distinction between the public preprint and unavailable author code.

For ideal K=3 coefficients uniformly drawn from [2000,4000] mW, full support
survives in 13.899% of vectors at N=121 and 4.315% at N=441. These are
support-retention probabilities, not predicted noisy localization failure rates.

## Fresh comparison: do not hide the negative NMS result

| Policy / return | Valid / 1000 | Failure | Conditional RMSE (m) |
|---|---:|---:|---:|
| Literal threshold / first | 4 | 99.6% | 292.3 |
| Literal threshold / last | 0 | 100% | Undefined |
| Positive top-2K / first | 936 | 6.4% | 236.2 |
| Positive top-2K / last | 905 | 9.5% | 221.6 |
| Positive top-2K / incumbent | 936 | 6.4% | 167.8 |
| Spatial NMS / first | 925 | 7.5% | 234.1 |
| Spatial NMS / last | 890 | 11.0% | 221.3 |
| Spatial NMS / incumbent | 925 | 7.5% | 176.1 |

Conditional rows have different successful populations. The primary paired
comparison uses the **same 925 successful scenes**: NMS minus top-2K is +2.45 m,
95% interval [-9.67,+14.05] m. NMS accuracy superiority is not demonstrated.
Eleven scenes succeed only with top-2K and none only with NMS; exact paired
discordance p=0.000977. All eleven are candidate-selection failures. Their true
minimum source separations exceed 100 m: imperfect recovered peaks can be
suppressed even when the actual sources are farther apart than the NMS radius.

The separately declared ROI-diagonal-imputed loss score also disfavors NMS:
+55.50 m, interval [25.95,89.96] m. This is **not actual RMSE** for missing
outputs, but an explicit penalty-based decision score. Failure rates and
conditional error remain the main interpretable quantities.

## Incumbents help here, but are neither new nor free

For NMS, the incumbent versus first-refinement paired effect is -57.96 m,
95% interval [-76.85,-41.49] m, on 925 common successful scenes. The incumbent
versus last is -73.58 m, interval [-93.83,-54.92] m, on 890 scenes.
Thirty-five incumbents remain available after a later failure. A material
likelihood increase occurs in 317 trajectories. These findings support retaining
accepted incumbents and distinguishing optimization stability from accuracy.

However, first versus incumbent uses one versus up to seven refinements. The
incumbent is chosen by likelihood, never by ground-truth error, and it can still
increase a particular scene's position error. Its objective monotonicity is
elementary bookkeeping, not a novel statistical guarantee. These contrasts are
secondary; a new independent equal-cost comparison is needed before a strong
method-superiority claim. The current implementation exposes the option in the
experiment rather than silently changing the strict reproduction algorithm.

## Sensitivity and complete parameter sweeps

The positive-only nuisance-domain check uses the first 100 fresh scenes. NMS
first/last/incumbent failure rates are 3%/8%/3%, with conditional RMSE
186.3/196.6/172.2 m. Do not compare these directly to the 1000-scene totals as
if bounds were the only difference; use the paired first-100 records. Generation
ranges used as optimization bounds are extra information and must be disclosed.
On the correctly paired first-100 subset, positive-only minus generation-box
NMS SR-ML RMSE is +14.80 m, pointwise interval [1.59,27.31] m, on 97 common
successes. Failure is 3% versus 2%. Incumbent and last-return intervals include
zero. These exploratory contrasts quantify the bounds sensitivity; they do not
justify selecting bounds after observing test error. See `bounds_sensitivity.json`.

In the complete 30-trial sweep matrix, the strict path has 4171 threshold
failures among 4230 method-setting records; NMS has 259 candidate failures.
These records are paired and include repeated baselines, not 4230 independent
geometries. NMS descriptive trends generally follow the intended noise/sensor/
source directions, but last-iterate SDU improves over SR-ML in only 2/5 shadowing,
3/5 sensor-count and 3/5 source-count settings. This is not uniform superiority.
Undefined strict-path trends are missing evidence, not evidence of the opposite
trend. Baseline invariance across iteration-count sweeps was verified.

## What is corrected, and what remains uncertain

- The exact-Hessian IPOPT core was left unchanged during this scientific run.
- New trajectory reporting distinguishes first, last, incumbent and incomplete paths.
- Tests cover the threshold formula, counterexample, ideal separated support,
  objective-only incumbent selection, numerical agreement with the existing SDU
  implementation, missing-value exports, and undefined trend handling. The complete
  suite has 99 passes.
- Windows SLSQP's native-library launch failure was resolved by activating the
  Conda library path; no numerical formula was changed to make the crash disappear.
- Legacy JSON serialization now emits null for missing values. Already-produced
  originals are preserved with explicitly normalized strict companions.
- A trend with no finite data or constant values is now marked unknown, not
  falsely classified as a trend that contradicts the expectation.
- Exact source snapshots and pinned environments identify the runs despite the
  dirty checkout. They are not a clean release commit or an independent environment
  reconstruction. No unrelated user work was committed or discarded.

There is no field-data validation, no author-code exact reproduction, no global
optimality certificate and no proof of novelty against all prior work. Those
limitations cannot be fixed by adding more features or making the plots nicer.
The next research step is a narrow claim and independent confirmation, not
presenting this as a flawless or publication-ready localization system.

## Files to use

- `verification.json`: independent counts, hashes and numerical reconstructions.
- `fixed_geometry_diagnostics.csv`: all 48 fixed-geometry/method/noise/domain rows.
- `EXECUTION.md`: commands, sample sizes, exclusions and export notes.
- `results/full_2026-09-07/`: complete raw records, trajectories and source snapshots.
- `paper/start_method_comparison.tex`: updated manuscript and generated tables.
- `output/pdf/start_method_comparison.pdf`: visually checked manuscript PDF.

Do not combine these outputs with the earlier historical figures without labeling
their different generating code and protocol.
