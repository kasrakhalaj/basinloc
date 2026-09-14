# Mechanism and budget protocol v1 - 13 September 2026

Written before inspecting new mechanism, budget or surrogate experiment outputs.
The existing 1000-scene validation is exploratory input to this phase; its
predeclared result remains a valid result for its original question.

## Fixed estimator policies

Reuse the existing single SR-ML, seven-attempt independent sparse-pool multistart,
SDU last and SDU incumbent policies without changing solver mathematics or
tolerances. Positive top-2K initialization; midpoint powers and shadow sigma;
no truth supplied to policies. Count every ML objective call, including probes
and verification. Count sparse recovery and total runtime separately. Serial
execution with native threads set to one, randomized path/condition order.

## Exploratory diagnosis of saved validation

Measure minimum source separation, true power ratio, sensor-hull containment,
nearest-sensor distance, scaled full surrogate-FIM conditioning and positive
sparse support. Rerun only sparse recovery to save recovered locations/weights
and compare source-to-candidate coverage; do not replace saved estimates.
Truth-dependent quantities are diagnostics, never estimator inputs. Compare
successful and failed scenes and fixed empirical quartile groups. Associations
are not independent causal effects; no significance-driven feature selection.

## New paired experiments

- Budget curve: 100 fresh scenes, seed 7130901; caps 500, 1500, 3000, 6000.
  Retain seven-attempt cap. Identical latent geometry/powers/noise and start RNG
  across budgets. Report actual cost and budget exhaustion; a plateau may reflect
  the attempt cap. No claim of equal actual work or all-budget superiority.
- Approximation: 200 fresh paired scenes, seed 7130902; sigma 2 and 8 dB;
  two data-generating processes: per-link lognormal sum and its moment-matched
  lognormal surrogate. Same sensors, sources, powers and standard-normal latent
  draws. The surrogate scalar normal is the sum of K link normals divided by
  sqrt(K), hence marginally standard normal and independent across sensors.
  Dependence between paired datasets is intentional. Both use exactly the same
  fitted F-W objective and budget 6000. Compare method effects within each DGP
  and paired DGP differences. This probes approximation sensitivity, not a complete
  additive decomposition of optimization and statistical error.
- Controlled geometry: 100 paired scenes, seed 7130903; factorial separation
  100/700 m, strongest-to-weakest power ratio 1/10, and sensor coverage uniform
  across ROI / restricted to lower-left 500 m square. Three sources: two separated
  by the chosen distance around a randomized central point, third displaced 700 m
  perpendicularly. Random orientation and translation +/-150 m around ROI center.
  Powers are [3000*sqrt(r), 3000, 3000/sqrt(r)] mW, with source assignment randomly
  permuted but paired across factors. All cells use identical estimation bounds
  P in [200,20000] mW, sigma in [2,12] dB, ROI [0,2000]^2, known alpha=2.5,
  actual sigma=4 dB. Budget 6000. Wider power bounds are deliberate and identical
  between cells; this factorial is not directly pooled with the original primary.
  No claim that varying power ratio holds total received SNR fixed.
- Independent primary replication: 1000 scenes, seed 7130904, original default
  conditions and budget 5000. Primary contrast: SDU incumbent minus pool multistart
  conditional RMSE on common successes; report no-output difference on all scenes.
  Do not adjust methods after looking at earlier stages. Report old and new sets
  separately, irrespective of replication outcome.

The sensitivity run interrupted on September 7 is preserved, never silently
completed using altered code. Rerun its original seed/configuration in a new
directory, retaining exact source snapshots and checking overlap numerically;
compare numerical outputs, not runtimes.

## Statistics and artifacts

Hungarian matching minimizes total squared source-position error. Report common-
success paired RMSE bootstrap intervals (4000 resamples), unconditional no-output
rates with Wilson intervals, failure-or-scene-RMSE>500m rates, conditional P99 and
maxima, empirical best-known objective gaps, and measured costs. Missing-output
ROI-diagonal scores remain decision scores, not observed RMSE.
Factorial and DGP contrasts are exploratory pointwise intervals, not simultaneous
claims; resample paired scene IDs, not individual sources/links/settings. Do not
use a formal inequality-constrained CRLB or a regular bound for misspecified data.
Save raw scenes, latent seed mapping, configs, starts/traces, executed-source hashes
and environment versions. Verify moments, feasibility, counts, assignments,
summary reconstruction and source integrity independently before manuscript use.

The sample sizes are fixed computational allocations, not a power calculation
guaranteeing detection. No optional stopping on significance. No measured-data,
novelty or journal-acceptance claim follows automatically.
