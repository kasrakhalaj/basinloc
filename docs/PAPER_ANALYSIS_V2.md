# Toward a defensible basinloc paper

## Proposed research question

**How do nuisance-parameter treatment, physical bounds, model misspecification, and
robust loss design affect nonlinear range localization—and when does global-start
selection add value?**

This is stronger than “IPOPT localizes a phone.” IPOPT is the numerical instrument,
not the contribution. The contribution is a controlled study that separates effects
the legacy four modes changed simultaneously.

## Mathematical interpretation of “make parameters constraints”

For known `P0`, `beta`, or `b`, remove them from the decision vector and substitute
their values into the measurement mean. An equality-constrained formulation such as

```text
minimize f(x, y, P0, beta)
subject to P0 = P0_known, beta = beta_known
```

has the same feasible solutions as

```text
minimize f(x, y; P0_known, beta_known),
```

but the second has fewer variables and no unnecessary KKT multipliers. Bounds are
appropriate only when the quantities are unknown but physically restricted. Priors
are appropriate when calibration supplies uncertain, rather than exact, knowledge.

## Implemented improvements

1. Exact analytic Hessians for all RSSI/range and known/joint parameter designs.
2. Exact analytic Hessians used for the small core NLPs; the unstable redundant
   limited-memory switch was removed.
3. IPOPT iteration counts are now recorded.
4. Position bounds and nuisance bounds can be toggled independently.
5. A known nonzero range offset can be fixed using `b_fixed_m`.
6. Candidate screening profiles nuisance parameters instead of freezing them at an
   arbitrary initial value.
7. FIM inversion uses mixed-unit-aware nondimensionalization.
8. Covariance ordering tests use positive-semidefinite ordering rather than an
   incorrect elementwise comparison.
9. A cost-aware reduction-style start selector provides a transparent comparator to
   spatial K-means.
10. Huber loss and anchor-specific NLOS simulation add a realistic robustness study.

## Pilot 1: factorial common-bias experiment

Development run: 5 independent geometries × 40 paired noise trials per geometry,
10 anchors, `sigma_d = 30 m`. These are pilot numbers; the paper run is configured for
30 geometries × 200 trials.

| true common bias | estimator design | RMSE | mean geometry-level bias |
|---:|---|---:|---:|
| 0 m | oracle known `b`, free position | 19.75 m | 3.31 m |
| 0 m | estimate free `b` | 24.15 m | 3.85 m |
| 0 m | estimate bounded `b` | 21.99 m | 5.84 m |
| 20 m | oracle known `b` | 20.49 m | 3.09 m |
| 20 m | incorrectly fix `b=0` | 28.74 m | 18.37 m |
| 20 m | estimate free `b` | 24.13 m | 3.36 m |
| 40 m | oracle known `b` | 21.54 m | 3.33 m |
| 40 m | incorrectly fix `b=0` | 43.62 m | 35.14 m |
| 40 m | estimate free `b` | 24.99 m | 3.39 m |
| 40 m | estimate bounded `b` | 24.03 m | 4.00 m |

Adding the position box changed none of these pilot values to displayed precision,
because the truth and solutions were interior. This demonstrates why the old
“constrained versus unconstrained” label was misleading: its observed difference came
from nuisance treatment, not the position box.

The scientifically relevant tradeoff is now visible:

- correct calibration is best;
- estimating an unknown common bias costs roughly 3–5 m RMSE;
- ignoring a 40 m common offset roughly doubles RMSE;
- physical nuisance bounds regularize boundary cases but require constrained/bias-aware
  uncertainty analysis.

Signed biases must not be pooled across random geometries: each geometry's “outward”
direction differs, so vectors cancel. Geometry-level bias magnitude is the primary
summary.

## Pilot 2: equal-budget RSSI global starts

Development run: 3 geometries × 5 noise trials × two RSSI estimators. Four policies
received at most three IPOPT solves and were compared with a 30-survivor best-known
reference:

| start policy | mode 1 success | mode 2 success |
|---|---:|---:|
| spatial K-means centroids | 100% | 100% |
| reduction-style sample minima | 100% | 100% |
| three best profiled costs | 100% | 100% |
| three random candidates | 100% | 100% |

This pilot does **not** support a K-means contribution. It says the tested problem is
too easy at a three-solve budget. The full study must report geometry-level success
ranges and introduce controlled hard cases before claiming a global-search advantage.
If the full result remains tied, the honest result is that multistart clustering is
unnecessary under these conditions.

## Pilot 3: link-specific NLOS robustness

Development run: 5 geometries × 40 paired trials, independently obstructed anchors,
positive exponential NLOS excess with 100 m mean.

| NLOS link fraction | estimator | RMSE | 95th-percentile error |
|---:|---|---:|---:|
| 0% | least squares, `b=0` | 20.55 m | 35.17 m |
| 0% | Huber, `b=0` | 21.15 m | 39.05 m |
| 20% | least squares, `b=0` | 49.12 m | 96.07 m |
| 20% | Huber, `b=0` | **28.47 m** | **50.34 m** |
| 20% | LS, common `b` estimated | 55.67 m | 113.06 m |
| 40% | least squares, `b=0` | 69.90 m | 128.69 m |
| 40% | Huber, `b=0` | **47.70 m** | **91.47 m** |
| 40% | LS, common `b` estimated | 75.06 m | 141.61 m |

This is the strongest new scientific direction. Under clean Gaussian data, Huber pays
only a small efficiency cost. With 20% contaminated links it cuts RMSE by about 42% and
nearly halves tail error relative to least squares. Estimating one common bias does not
solve link-specific NLOS and can be worse, because the assumed nuisance structure is
wrong.

## Literature-calibrated interpretation of the pilots

The common-bias pilot demonstrates model-specification cost, not a new optimizer. At a
40 m true offset, fixing `b=0` increased RMSE from 21.54 m (oracle) to 43.62 m, a 2.03x
increase. Jointly estimating `b` reduced RMSE to 24.99 m, leaving a 16% nuisance-estimation
cost relative to the oracle. This agrees with the partitioned-FIM prediction that an
unknown nuisance cannot improve position information.

The robust-NLOS pilot is promising but Huber robustness itself is established prior
art. With 20% contaminated links, Huber reduced RMSE by 42% (49.12 to 28.47 m) and the
95th-percentile error by 48% (96.07 to 50.34 m). With 40% contamination, reductions were
32% and 29%. Under clean data its RMSE cost was only 2.9%. The publishable question is
therefore not whether Huber works, but when a simple robust loss is preferable to an
explicit LOS/NLOS mixture likelihood, a sparse link-bias model, or calibrated priors.

Estimating one common bias under link-specific contamination was worse than fixing it to
zero in both contaminated pilots. This is evidence that nuisance *structure* matters:
adding a physically plausible parameter can degrade localization when its sharing
assumption is wrong.

The global-start pilot contains no evidence for a K-means contribution: every three-solve
policy matched the 30-survivor best-known objective in the small tested sample. The next
comparison should include the consistent two-step/one-Gauss-Newton initializer of Hu et
al. (2025) and differential evolution, with geometry difficulty controlled by FIM and
hull metrics. See `LITERATURE.md` for the verified sources and benchmark matrix.

These are development effects, not final estimates. Their uncertainty is dominated by
only five geometries (three for the start study), so no paper should quote the percentages
without the preregistered full run and geometry-cluster confidence intervals.

## Candidate paper thesis

> Physical nuisance bounds can regularize common-offset localization, but nuisance
> structure matters more than optimizer sophistication. A common-bias estimator is
> effective only for genuinely common offsets; under link-specific NLOS, robust loss
> design provides substantially better accuracy and tail resistance. Spatial K-means
> is not a reliable or consistently necessary proxy for attraction basins.

That thesis contains positive and negative results, each supported by a falsifiable
experiment.

## Requirements before submission

1. Run the full factorial and robust studies—not the quick pilots.
2. Report geometry-cluster bootstrap confidence intervals and paired effect intervals.
3. Add Huber-threshold and NLOS-bias-scale sensitivity analyses.
4. Include at least one public or independently sourced measurement dataset if claims
   extend beyond simulation.
5. Pin an environment file and document Windows Conda DLL activation.
6. Treat the 30-start reference as “best known,” not proven global optimum.
7. Do not call ordinary CRLB ratios “efficiency” for active-bound, biased, robust, or
   misspecified estimators.
