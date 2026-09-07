# Scientific resolution: threshold, refinement, and evidence

This note separates an analytic result, an implementation choice, and empirical
evidence. It does not assert that the authors' unavailable implementation is wrong.
The fixed experimental protocol is `FULL_RUN_PROTOCOL_2026-09-07.md`.

## A structural limitation of the full-vector threshold

The public [Chu et al. preprint, Eq. 23](https://arxiv.org/html/2110.10435v1)
uses the largest sparse coefficient minus its standard deviation as a threshold.
We analyze its literal full-vector, sample-standard-deviation interpretation.

Let an exactly recovered vector contain K positive powers and N-K zeros.
Write S=sum(p_k), Q=sum(p_k^2). Expanding its sample variance gives

```text
s_N^2 = (Q - S^2/N)/(N-1).
threshold = p_max - s_N.
All K sources survive if and only if p_max - p_min <= s_N.
```

Perfect sparse recovery therefore does not imply that K candidates survive.
For [3800, 3000, 2200] mW and N=441 the threshold is 3547.304 mW:
only one exact source survives. This counterexample requires no noise,
optimizer failure, inaccurate BCS implementation, or off-grid approximation.

For fixed powers and K, s_N tends to zero as N grows. Eventually only
maximal-power entries survive if the powers differ. More precisely,

```text
s_(N+1)^2 - s_N^2 = [2 S^2 - (N+1) Q] / [N (N^2-1)].
```

Since S^2 <= KQ, variance decreases in the sparse regime N >= 2K.
It need not decrease for every N >= K. Scaling all powers by a positive
constant scales threshold and standard deviation equally, so normalization
cannot repair the retention condition. Population rather than sample standard
deviation changes the finite factor, not the asymptotic limitation.

The ideal-vector Monte Carlo uses independent uniform [2000,4000] mW powers,
reusing draws across N to isolate zero padding. For K=3, all-source retention
is 13.899% at N=121 and 4.315% at N=441 (100,000 draws per setting).
These are ideal support-retention rates, **not localization failure rates**.
Actual sparse solutions may contain many approximate peaks.

## Transparent alternatives, with limited guarantees

We compare the strongest positive 2K entries and positive spatial nonmaximum
suppression (NMS), capped at 2K with a one-cell exclusion radius. Both use the
existing weighted K-means and ML refinement. Strict Eq. 23 remains available
and remains the default reproduction path.

For an ideal K-sparse vector with coefficients above the numerical positivity
cutoff and source grid points farther apart than the NMS radius, both alternatives
retain the entire true support: pool capacity is at
least K and no false positive entries compete. This does not establish behavior
with false peaks, nearby sources, or off-grid mismatch. NMS can suppress distinct
nearby sources. Its radius is a modeling choice, not a universal improvement.
No test-error-driven radius search is used.

## SDU is not a descent algorithm for the continuous likelihood

Updating the sparse dictionary changes the next initializer. A new local ML
solve can finish with a worse objective. Returning the seventh iterate is
distinct from returning the lowest accepted objective among the seven iterates.
Both are reported as separate estimators.

For the incumbent, f_best(t)=min(f_best(t-1),f_t) is nonincreasing by definition,
using the same observations, likelihood and feasible set. This is an objective
guarantee, **not a position-error guarantee**. Truth is consulted only for
evaluation, never to select an incumbent. An earlier incumbent can survive
a later candidate or solver failure; incomplete trajectories remain reported.

## Fair comparisons and bounds

The primary comparison is one-refinement NMS versus one-refinement top-2K on
fresh paired scenes. Seven-refinement variants have a different computational
budget. Common-successful RMSE conditions on both methods succeeding and must
accompany unconditional failure rates and discordant outcome counts. A separate
ROI-diagonal-imputed score penalizes missing estimates; it is a declared decision
score, not an observed RMSE for nonexistent estimates.

Generation-box bounds use extra information about the power/shadowing generator.
They are not inferred from the printed physical-domain constraints. The paired
positive-only nuisance-domain sensitivity check is separate; positions remain
ROI-constrained in both versions. Neither certifies global optimality or an
exact lognormal-sum likelihood.

## Source version and reproducibility

The later article is *RSS-Based Multiple Co-Channel Sources Localization With
Unknown Shadow Fading and Transmitted Power*, IEEE TVT 71(12), 13344-13355 (2022),
[DOI:10.1109/TVT.2022.3201447](https://doi.org/10.1109/TVT.2022.3201447).
Preprint equation numbering is not a verified check of the final journal
implementation. The public sparse-stage reference inspected was
[BCS_fast_rvm.m](https://github.com/shihaoji/bcs/blob/master/BCS_demo/BCS_fast_rvm.m),
not the localization authors' end-to-end code, which was not located.
Lack of access does not mean no such code exists.

On this Windows installation, launching Python without activating Conda could
crash native SLSQP (0xc06d007f), even on a two-variable quadratic. Correct native
library paths resolved it; no objective, derivative, or tolerance was altered.
The failed smoke attempt is preserved and excluded from the experiments.

This supports an algorithm-audit and ablation study. Novelty relative to all
literature, general superiority, field validity, and publishability are not
established by this counterexample or by a single simulation family.
