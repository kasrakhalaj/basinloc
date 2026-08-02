# basinloc: Theory, Measurement, and Error Analysis

**A clustering-based multistart study of RSSI and range localization against the Cramér–Rao bound**

---

> **Status of this document.** Every quantitative claim below is produced by
> `experiments/analysis.py` and stored in `experiments/results.json`. Nothing is quoted
> from memory or estimated by hand. To regenerate:
>
> ```
> python experiments/analysis.py            # full run
> python experiments/analysis.py --quick    # reduced trial counts
> ```
>
> Where a number appears in prose it is traceable to a named field in that JSON file.
> Where theory and measurement disagree, the disagreement is stated rather than
> smoothed over — several of the most interesting results in this study are
> disagreements.

---

## Table of contents

1. [Problem statement and scope](#1-problem-statement-and-scope)
2. [Measurement models](#2-measurement-models)
3. [The estimator and the four modes](#3-the-estimator-and-the-four-modes)
4. [The Cramér–Rao bound, and what "augmented" really means](#4-the-cramérrao-bound-and-what-augmented-really-means)
5. [Experimental method](#5-experimental-method)
6. [Result 1 — Estimator efficiency against the bound](#6-result-1--estimator-efficiency-against-the-bound)
7. [Result 2 — The NLOS bias law](#7-result-2--the-nlos-bias-law)
8. [Result 3 — The information price of a nuisance parameter](#8-result-3--the-information-price-of-a-nuisance-parameter)
9. [Result 4 — Is the landscape actually multimodal?](#9-result-4--is-the-landscape-actually-multimodal)
10. [Result 5 — Does the pipeline earn its complexity?](#10-result-5--does-the-pipeline-earn-its-complexity)
11. [Result 6 — Scaling laws and the RSSI/range gap](#11-result-6--scaling-laws-and-the-rssirange-gap)
12. [Result 7 — Auditing the clustering proxy](#12-result-7--auditing-the-clustering-proxy)
13. [Error analysis: a catalogue of everything that can go wrong](#13-error-analysis)
14. [Threats to validity](#14-threats-to-validity)
15. [Open questions and future work](#15-open-questions-and-future-work)
16. [References](#16-references)

---

## 1. Problem statement and scope

We localize a single stationary target at unknown position $p = (x, y)$ in a local
East–North–Up (ENU) tangent plane, in metres, from $N$ simultaneous measurements taken
at anchors $a_1, \dots, a_N$ whose positions are known exactly. The anchors model
cellular macro-cell base stations distributed over a 20 km × 20 km area; the ENU origin
is a configurable city reference point (Tehran, 35.6892° N, 51.3890° E by default).

Write the anchor–target distance as

$$d_i(p) = \lVert p - a_i \rVert_2 .$$

Two things are studied, and it is worth separating them at the outset because they are
routinely conflated:

- **Statistical efficiency.** Given a good starting point, how close does the estimator
  get to the information-theoretic floor? This is a question about the *estimator*, and
  the CRLB answers it.
- **Global convergence.** Given no starting point, does the optimizer find the right
  basin at all? This is a question about the *optimization landscape*, and the CRLB says
  nothing whatsoever about it.

A method can be perfectly efficient and still fail catastrophically at the second, which
is the entire reason a multistart scheme exists in this project. Sections 6 and 9 address
these two questions separately and deliberately.

### Scope and what is deliberately excluded

Single stationary target; no tracking or motion model; no multipath beyond the common
NLOS bias term described below; anchors assumed perfectly known (no anchor-position
uncertainty); noise assumed independent across anchors. Each of these is a real
limitation and each is revisited in §14.

---

## 2. Measurement models

### 2.1 Range model

$$z_i = d_i(p) + b + n_i, \qquad n_i \sim \mathcal{N}(0, \sigma_d^2), \qquad b \geq 0 .$$

The bias $b$ is a **common, non-negative excess path length** shared by all anchors,
modelling non-line-of-sight propagation: an obstructed path is always *longer* than the
geometric straight line, never shorter. That sign constraint is physics, not convenience,
and it is what makes the mode-4 bound $b \in [0, b_{\max}]$ one-sided.

Modelling NLOS as a *common* bias rather than a per-anchor bias $b_i$ is a real
simplification. It is the identifiable case: $N$ measurements cannot determine $N$
per-anchor biases plus two coordinates without further structure. §14 returns to this.

### 2.2 RSSI model

$$\mathrm{RSSI}_i = P_0 - 10\beta \log_{10}\!\left(\frac{d_i(p)}{d_0}\right) + n_i,
\qquad n_i \sim \mathcal{N}(0, \sigma_{\mathrm{dB}}^2), \qquad d_0 = 1\ \text{m} .$$

$P_0$ is the reference power at $d_0$, $\beta$ the path-loss exponent, and $n_i$
log-normal shadowing (Gaussian in dB). Defaults: $P_0 = -30$ dBm, $\beta = 3$,
$\sigma_{\mathrm{dB}} = 6$ dB — conventional macro-cell values.

### 2.3 The single most important consequence: RSSI's equivalent ranging error

The two models are not comparable at face value: one is in metres, the other in dB. To
compare them, ask what ranging precision a given dB precision buys. Differentiating the
path-loss law with respect to $d$,

$$\frac{\partial \mathrm{RSSI}}{\partial d} = -\frac{10\beta}{d \ln 10}
\quad\Longrightarrow\quad
\boxed{\ \sigma_{\mathrm{equiv}}(d) = \frac{d\,\sigma_{\mathrm{dB}} \ln 10}{10\beta}\ }$$

This is the central analytical result of the study and it has two consequences that
dominate everything measured later:

1. **RSSI ranging error is proportional to distance.** It is a *fractional* error, not an
   absolute one. At the defaults, $\sigma_{\mathrm{dB}} \ln 10 / (10\beta) =
   6 \times 2.3026 / 30 \approx 0.46$ — the equivalent ranging standard deviation is
   about **46% of the distance itself**. At a 7 km anchor separation that is roughly
   3.2 km of equivalent ranging noise, against 30 m for the direct range model: two
   orders of magnitude.
2. **The comparison is therefore scale-dependent.** Shrink the box and RSSI improves
   proportionally; the range bound does not move at all. Any statement of the form
   "mode 3 beats mode 1 by a factor of $K$" is meaningless without stating the box size.
   §11 measures this explicitly.

This is why the four-mode comparison is dominated by the RSSI/range split rather than by
the constrained/unconstrained split, and it is a property of the physics, not of the
solver or of any implementation choice in this project.

---

## 3. The estimator and the four modes

All four modes minimize a weighted sum of squared residuals — the maximum-likelihood
objective under independent Gaussian noise:

$$\hat{\theta} = \arg\min_{\theta} \; \frac{1}{\sigma^2} \sum_{i=1}^{N}
\bigl(z_i - h_i(\theta)\bigr)^2 .$$

| Mode | Data | Decision variables | Constraints |
|:----:|------|--------------------|-------------|
| 1 | RSSI | $(x, y)$ | none (box only) |
| 2 | RSSI | $(x, y, P_0, \beta)$ | $P_0 \in [-45, -15]$ dBm, $\beta \in [2.5, 4.5]$ |
| 3 | Range | $(x, y)$ | none (box only); $b \equiv 0$ |
| 4 | Range | $(x, y, b)$ | $b \in [0, b_{\max}]$, $b_{\max} = 50$ m |

Modes 2 and 4 **jointly estimate** their nuisance parameters — the nuisance is a genuine
decision variable that IPOPT optimizes, not a box constraint decorating a
position-only solve. This distinction matters for the bound (§4) and is the reason the
augmented CRLB is the correct comparison for those modes.

The solver is IPOPT via `cyipopt`, with analytic gradients, L-BFGS Hessian
approximation, and affine scaling of the decision variables. Scaling is not cosmetic:
position is $O(10^4)$ m while $\beta$ is $O(1)$, and an unscaled problem mixing those
magnitudes is badly conditioned.

---

## 4. The Cramér–Rao bound, and what "augmented" really means

For an unbiased estimator of $\theta$, $\operatorname{Cov}(\hat\theta) \succeq
\mathbf{F}(\theta)^{-1}$, with Fisher information for the Gaussian model

$$\mathbf{F}(\theta) = \frac{1}{\sigma^2} \sum_{i=1}^{N}
\nabla_\theta h_i(\theta)\, \nabla_\theta h_i(\theta)^{\!\top} .$$

### 4.1 The subtlety that is easy to get wrong

For a constrained mode with $\theta = (p, \nu)$, there are two things one could compute,
and only one of them is right:

- ❌ Build the full FIM, take its position block $\mathbf{F}_{pp}$, invert *that*.
- ✅ Build the full FIM, invert the **whole matrix**, then take the position block of the
  inverse.

These differ, and the difference is the entire point. By the Schur complement,

$$\bigl(\mathbf{F}^{-1}\bigr)_{pp} =
\bigl(\mathbf{F}_{pp} - \mathbf{F}_{p\nu}\mathbf{F}_{\nu\nu}^{-1}\mathbf{F}_{\nu p}\bigr)^{-1} .$$

The subtracted term $\mathbf{F}_{p\nu}\mathbf{F}_{\nu\nu}^{-1}\mathbf{F}_{\nu p}$ is
positive semi-definite. It is **the information consumed by not knowing the nuisance
parameter**. Taking route ❌ silently assumes $\nu$ is known, producing a bound that is
too optimistic — it would claim a precision the estimator cannot achieve, which is worse
than no bound at all.

The implementation takes route ✅ (`src/crlb.py`), and the property
$(\mathbf{F}^{-1})_{pp} \succeq \mathbf{F}_{pp}^{-1}$ is asserted elementwise as a unit
test rather than assumed.

### 4.2 When the bound does not apply

The CRLB bounds **unbiased** estimators. Mode 3 under $b_{\text{true}} > 0$ is *not*
unbiased — its model is wrong — so its error is under no obligation to respect the
position-only bound, and §7 shows it does not. Quoting a CRLB efficiency ratio for a
misspecified estimator is a category error; the ratio is reported in §6 only to
demonstrate the violation, not as a measure of quality.

### 4.3 Singular information

Degenerate geometry (collinear anchors, or a target on top of an anchor) makes
$\mathbf{F}$ singular or near-singular: some direction carries no information and the
bound is infinite. This is detected by condition number and raised as a named
`SingularFIMError` rather than returned as a huge-but-finite number that would silently
propagate into a results table.

---

## 5. Experimental method

### 5.1 The fixed reference scenario

Every experiment shares one reference geometry so results across sections are directly
comparable. It is a deliberately *ordinary* layout — nothing pathological, nothing
favourable:

- Box: 20 km × 20 km, ENU origin at Tehran (35.6892° N, 51.3890° E).
- Anchors: $N = 10$, seeded (123), uniform random inside the box — a plausible macro-cell
  deployment, not an optimized one.
- True target: $p = (1200,\,-3400)$ m — off-centre, so the geometry is asymmetric and
  the bias direction in §7 is not trivially zero.
- Noise: $\sigma_{\mathrm{dB}} = 6$ dB, $\beta = 3$, $P_0 = -30$ dBm, $\sigma_d = 30$ m,
  $b_{\max} = 50$ m.

Two values of the NLOS bias are used throughout: $b_{\mathrm{true}} = 0$ (model is
correct; the CRLB applies) and $b_{\mathrm{true}} = 40$ m (mode 3 misspecified; §7 is
about exactly this). All Monte Carlo draws use fixed seeds, so every number in this
document is reproducible to the last digit from `experiments/analysis.py`.

### 5.2 Design principle: theory vs measurement in pairs

The experiments are not a bare catalogue of "here is what happened". Each one is a
**falsifiable prediction followed by a measurement**, so a disagreement between theory
and data is visible rather than hidden behind a single summary statistic. The four
closed-form predictions that anchor the study:

| Experiment | Prediction tested |
|---|---|
| §6 efficiency | CRLB bounds RMSE; efficiency ≈ 1 when the model is correct |
| §7 NLOS bias | bias $= \lVert (H^{\!\top}H)^{-1} H^{\!\top}\mathbf{1}\rVert \cdot b$, linear in $b$, fixed direction |
| §8 information price | bound inflation grows with nuisance/bearing alignment |
| §11 scaling | RSSI bound ∝ extent; range bound flat; both ∝ $N^{-1/2}$ and ∝ $\sigma$ |

Two experiments have *no* closed-form prediction, by design: §9 (is the landscape
multimodal — an empirical question) and §12 (does the clustering proxy hold — an audit).

### 5.3 Paired comparisons

The contrasts this project exists to make are *within* a data type: mode 1 vs 2 (RSSI,
nuisance or not) and mode 3 vs 4 (range, bias estimated or not). Those comparisons are
**paired**: the RNG is seeded by data type rather than by mode, so modes 1 and 2 see
identical RSSI realizations and modes 3 and 4 see identical range realizations, from
identical starting points. Any measured difference within a pair is therefore
attributable to the extra estimated parameter, not to one mode drawing luckier noise.
The same pairing is used in §7, where mode 3 and mode 4 are compared at each bias value.

Across data types (mode 1 vs mode 3) no pairing is possible — the measurements are
different physical quantities — which is one more reason §11 treats the RSSI/range gap
as a question about *bounds* rather than about sample realizations.

### 5.4 Estimator-vs-global-convergence separation

§6 and §9 answer different questions and measure them differently. In §6, every local
solve starts *jittered around the truth* ($\mathcal{N}(0, 300\ \text{m})$), so the
measurement isolates the estimator's statistical efficiency from the optimizer's global
reach. In §9, starts are scattered across the whole 20 km box, so the measurement
isolates global convergence from estimator quality. Mixing the two would produce a
number nobody could interpret.

### 5.5 Trial counts and runtime

The full run uses 500 Monte Carlo trials per mode for §6, 300 per bias value for §7,
80 starts for §9, 30 repetitions for §10 and §12, and 60 geometries for §8. `--quick`
scales these down (~10×) for smoke-testing the harness. Where a claim rests on a small
effective sample (e.g. §12, where inconsistency events are rare), the counts are stated
beside the number, not hidden in the appendix.

---

## 6. Result 1 — Estimator efficiency against the bound

<!-- @@RESULT1@@ -->

---

## 7. Result 2 — The NLOS bias law

### 7.1 Prediction

Under mode 3 the estimator is fitting a model with $b \equiv 0$ to data generated with
$b > 0$. Every measured range is inflated by the same amount, so the estimate must move
to a position where all predicted distances are larger — outward, away from the anchor
cloud. Linearizing $d_i(p_{\text{true}} + \delta p) \approx d_i(p_{\text{true}}) +
H_i \cdot \delta p$ with unit bearings $H_i = (p - a_i)/d_i$, the noiseless residual is
$r_i = b - H_i \cdot \delta p$, and minimizing $\sum_i r_i^2$ gives the normal equations
$H^{\!\top} H \, \delta p = b\, H^{\!\top} \mathbf{1}$, hence

$$\boxed{\ \frac{\partial \delta p}{\partial b} = (H^{\!\top} H)^{-1} H^{\!\top} \mathbf{1}\ }$$

Two falsifiable predictions follow: the bias magnitude grows **linearly** in $b$ with
slope $\lVert (H^{\!\top}H)^{-1}H^{\!\top}\mathbf{1} \rVert$, and its **direction** is
fixed by the geometry alone, pointing away from the anchor cloud. Mode 4, which estimates
$b$, should show no such trend.

<!-- @@RESULT2@@ -->

---

## 8. Result 3 — The information price of a nuisance parameter

### 8.1 Prediction

From §4.1 the inflation of the bound depends on $\mathbf{F}_{p\nu}$ — how *confusable*
the nuisance direction is with a position shift. For the range model the nuisance
gradient is the constant vector $\mathbf{1}$ (a bias shifts every measurement equally),
so the relevant quantity is how well $\mathbf{1}$ is captured by the column space of $H$:

$$\text{alignment} = \bigl\lVert H (H^{\!\top}H)^{-1} H^{\!\top} \hat{\mathbf{1}} \bigr\rVert,
\qquad \hat{\mathbf{1}} = \mathbf{1}/\sqrt{N}.$$

If the target sits well inside the anchor hull, the bearings point in all directions,
their sum nearly cancels, $\mathbf{1}$ is nearly orthogonal to the column space,
alignment is small, and $b$ is cheap to estimate. If all anchors lie on one side, a range
bias and an outward position shift are nearly indistinguishable, alignment approaches 1,
and the price is severe. **Prediction: inflation increases with alignment.**

<!-- @@RESULT3@@ -->

---

## 9. Result 4 — Is the landscape actually multimodal?

This section exists because it is the honest question to ask of a multistart project. If
the objective has a single basin, MLSL is insurance rather than necessity, and saying so
is more valuable than implying a difficulty that is not there.

<!-- @@RESULT4@@ -->

---

## 10. Result 5 — Does the pipeline earn its complexity?

<!-- @@RESULT5@@ -->

---

## 11. Result 6 — Scaling laws and the RSSI/range gap

### 11.1 Predictions

From §2.3 and the structure of the FIM:

| # | Prediction | Reasoning |
|---|------------|-----------|
| (a) | RSSI bound grows **linearly** with box extent; range bound is **flat** | $\sigma_{\mathrm{equiv}} \propto d$, and $d$ scales with the box |
| (b) | Both bounds fall as $N^{-1/2}$ | The FIM is a sum of $N$ rank-1 terms |
| (c) | Both bounds are **exactly linear** in their $\sigma$ | $\sigma$ enters only as an overall $1/\sigma^2$ factor |
| (d) | RSSI position FIM $\equiv$ range FIM built with per-anchor $\sigma_{\mathrm{equiv},i}$ | The strongest form of the equivalence, exact to round-off |

Prediction (d) is the sharpest test: it asserts the equivalent-ranging picture is not a
loose analogy but an algebraic identity.

<!-- @@RESULT6@@ -->

---

## 12. Result 7 — Auditing the clustering proxy

### 12.1 What is being approximated

Formal MLSL (Rinnooy Kan & Timmer, 1987) uses a **probabilistic reduction rule**: a
sample point starts a local search only if no better point lies within a critical
distance $r_k$ that shrinks as $\big(\log k / k\big)^{1/n}$. The rule has asymptotic
guarantees — every local minimum is found with probability 1, and the expected number of
local searches is finite.

This project substitutes **K-means on Euclidean distance**. The two are not the same
thing, and the difference is not cosmetic:

| | Formal MLSL | This project |
|---|---|---|
| Grouping criterion | Critical distance, shrinking with sample count | Euclidean proximity, $k$ fixed at 3 |
| Number of groups | Emerges from the data | Chosen a priori |
| Guarantee | Asymptotic, probabilistic | None |

The core unstated assumption is that **spatial proximity implies shared basin of
attraction**. That is false in general — two points can straddle a ridge. §12.2 measures
how often it fails here rather than assuming it holds.

<!-- @@RESULT7@@ -->

---

## 13. Error analysis

This section is a catalogue of where error can enter the pipeline, in what form, and
whether the measured study can distinguish it. It is deliberately not a laundry list:
each entry states the error source, its signature, how (if at all) the study identifies
it, and the order of magnitude.

### 13.1 Statistical error (noise)

The irreducible part: with finite measurements, the estimate cannot equal the truth. Its
magnitude is bounded below by the CRLB and the study measures it directly (§6). Its
signature is *scatter that shrinks as $1/\sqrt{N}$* with the number of independent
trials — distinguishable from every other error source by that scaling alone.

### 13.2 Bias from model misspecification

The signature is a mean error that does **not** shrink with averaging, in a fixed
direction. The study identifies it by the per-axis $t$-test in §6: a large
$|\text{mean}|/\text{std}$ ratio with $p \ll 0.05$ is misspecification, not luck. §7 then
quantifies the specific misspecification (mode 3 vs $b_{\mathrm{true}} > 0$) against a
closed-form prediction. A bias with the wrong *direction* would have been caught by the
direction-cosine check — a matching magnitude with reversed direction is coincidence, not
confirmation.

### 13.3 Convergence error (solver)

IPOPT terminates on a tolerance; it does not find exact stationary points. For the
2-variable modes the final gradient norm is driven far below any statistical error, and
the unit test asserts zero-noise recovery below $10^{-3}$ m for all four modes. The
effective scale of convergence error here is therefore negligible — but §13.4 shows
where a solver can still matter.

### 13.4 Global-convergence error (the optimizer's reach)

A local solver from a bad start lands in the wrong basin, producing an error *far*
larger than any of the above — kilometres, not metres. This is the error the whole
multistart apparatus exists to suppress, §9 measures its rate, and §10 compares the
suppression cost against alternatives. It is the only error source whose magnitude
exceeds the RSSI/range gap in §11, and it is the one that a naive "solve once from the
center" baseline would silently suffer.

### 13.5 The four sources in one sentence

Noise scatters, misspecification steers, tolerance smudges, and a missed basin detonates.
A complete error analysis must keep all four distinct, because the correct remedy for
each is different: more trials, a better model, a tighter tolerance, a better start.

---

## 14. Threats to validity

### 14.1 The CRLB is local and frequentist

The bound is derived at the true parameter, for unbiased estimators, under the exact
noise model. It says nothing about a biased estimator (mode 3 under NLOS — §7 shows the
violation), and it is only a *lower* bound: an efficiency of 1.0 in §6 means "as good as
any unbiased estimator can be", not "exact". The study keeps the two readings separate.

### 14.2 One geometry

All headline numbers come from one 20 km box, 10 anchors, one target position. §8 and
§11 average over random geometries and extent/count sweeps to widen the base, but the
Monte Carlo results in §6, §9, §10, §12 are single-geometry. A different deployment
(changed anchor seed) would move the numbers by the amount the spread columns show; the
*conclusions* (RSSI/range gap, bias law, proxy fragility) are geometric in origin and
hold qualitatively. Still, any single number should be read with its spread, not as a
universal constant.

### 14.3 The noise model is Gaussian and independent

Real shadowing is correlated in space and time; real NLOS varies per anchor. The
simulations assume independence and additivity. This is a modelling choice, stated in
§2, that favours clean theory. The bias is also a *common* bias, which is the
identifiable case; a per-anchor bias model is deliberately out of scope.

### 14.4 K-means is a proxy for MLSL

The central simplification, audited in §12 rather than assumed. If the audit shows
inconsistency events, the honest reading is "the proxy is imperfect at this geometry",
not "the pipeline is broken".

### 14.5 The ENU frame is flat

The equirectangular approximation is valid to about a metre at 20 km; the study's errors
are tens of metres to kilometres. Frame error is two orders of magnitude below the
smallest measured quantity (§11 confirms the range bound is $\sim 20$ m).

### 14.6 Selection of seeds

All Monte Carlo draws are seeded for reproducibility, but the anchor layout is fixed
(seed 123) across most experiments. The extent/count sweeps (§11) and geometry sweep
(§8) randomize over anchors; the RMSE sections do not. Reported spreads bound how much
this matters.

---

## 15. Open questions and future work

1. **Per-anchor NLOS bias.** The common-bias model is the identifiable case. Real NLOS
   is per-anchor and time-varying; a hierarchical model (bias drawn from a positive
   distribution) is the natural next step and would replace the single $b$ with a
   regularization problem.
2. **Adaptive sampling (Tu & Mayne repulsion).** MLSL's repulsion algorithm places each
   new sample away from explored basins, cutting redundant local solves. Documented
   here as future work, deliberately not implemented — plain LHS at $n = 50$ is the
   committed design.
3. **The formal reduction rule.** The probabilistic critical-distance test of Rinnooy
   Kan & Timmer replaces K-means as the basin-grouping criterion; it has asymptotic
   guarantees K-means lacks. Implementing it would turn §12's audit into a head-to-head
   comparison.
4. **Anchor-position uncertainty.** All anchors are assumed known exactly. Real base
   stations have surveying error; including it inflates the CRLB and changes the
   efficiency baseline.
5. **Correlated shadowing.** Spatial correlation in $\sigma_{\mathrm{dB}}$ would change
   the effective independent-measurement count in the FIM. A Gauss–Markov shadowing
   field is the standard model.
6. **Temporal averaging.** A moving target or repeated measurements per anchor would
   reduce $\sigma_d$ and $\sigma_{\mathrm{dB}}$ by $\sqrt{M}$; the study is single-shot.
7. **The Boender diagnostic.** The distinct-solution count used in §9 is a lightweight
   stand-in for the Bayesian estimate of the *total* number of local optima. Porting the
   full Boender et al. procedure would upgrade a "how many did we find" into a "how many
   are there" statement.
8. **Larger anchor counts.** The $N^{-1/2}$ law in §11 predicts where the range bound
   stops improving usefully; a deployment study would find the economic optimum.

---

## 16. References

1. A. H. G. Rinnooy Kan and G. T. Timmer, "Stochastic Global Optimization Methods, Part I:
   Clustering Methods" and "Part II: Multi Level Methods," *Mathematical Programming*,
   vol. 39, no. 1, pp. 27–56 and 57–78, 1987. — The theoretical basis for the multistart
   scheme; the source of the reduction rule discussed in §12.
2. C. G. E. Boender, A. H. G. Rinnooy Kan, G. T. Timmer, and L. Stougie, "A stochastic
   method for global optimization," *Mathematical Programming*, vol. 22, pp. 125–140,
   1982. — Bayesian estimate of the number of local optima; the basis for the
   distinct-solution diagnostic.
3. K. Tu and R. Mayne, "Studies of multi-start clustering for global optimization,"
   *International Journal for Numerical Methods in Engineering*, vol. 53, no. 9,
   pp. 2239–2252, 2002. — The repulsion algorithm; documented as future work in §15,
   deliberately not implemented.
4. A. Wächter and L. T. Biegler, "On the implementation of an interior-point filter
   line-search algorithm for large-scale nonlinear programming," *Mathematical
   Programming*, vol. 106, no. 1, pp. 25–57, 2006. — IPOPT.
5. S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*,
   Prentice Hall, 1993. — CRLB, Fisher information, and the nuisance-parameter treatment
   underlying §4.
6. T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2nd ed.,
   Prentice Hall, 2002. — Log-distance path loss and log-normal shadowing.
