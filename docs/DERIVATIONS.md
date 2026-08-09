# Derivations

Every formula this project implements, derived from first principles, each tied to the
code that implements it. Read this before defending the work: the numbers are only
worth what the derivation behind them is worth.

Notation throughout: the target is at `p = (x, y)`, anchor `i` at `a_i = (x_i, y_i)`,
and

```
d_i(p) = ||p - a_i||       the true range to anchor i
u_i    = (p - a_i) / d_i   the unit bearing from anchor i to the target
```

`u_i` is the single object that makes every gradient below compact, because

```
d d_i / dp = (p - a_i) / ||p - a_i|| = u_i                                    (1)
```

A distance's gradient is the unit vector pointing away from the anchor. Everything
else is the chain rule applied to (1).

---

## 1. Measurement models

### 1.1 RSSI (log-distance path loss)

Received power in dBm at anchor `i`:

```
z_i = P0 - 10 * beta * log10(d_i(p) / d0) + n_i,     n_i ~ N(0, sigma_dB^2)   (2)
```

`P0` is the reference power at `d0` (1 m here), `beta` the path-loss exponent
(2 = free space, 3-4 = urban). The noise is additive **in dB**, which means it is
*multiplicative* in linear power — that is the physically motivated choice for
shadowing, and it is why RSSI localization has range-proportional error.

Implemented at `src/propagation.py:92` (`rssi_mean`) and `:125`
(`simulate_rssi_measurements`).

### 1.2 Range (with common NLOS bias)

```
z_i = d_i(p) + b + n_i,     n_i ~ N(0, sigma_d^2)                            (3)
```

`b >= 0` is an excess-path bias. In this project `b` is **common to all anchors**
(`src/propagation.py:146`). That is a deliberate simplification and the project's main
modelling weakness: real NLOS is per-link, sparse and heavy-tailed. A common bias is
nearly absorbable by a position shift, which is exactly why the mode-3 bias law in
§5 comes out so clean.

---

## 2. The four modes

| mode | data | estimated | fixed |
|---|---|---|---|
| 1 | RSSI | `x, y` | `P0`, `beta` known |
| 2 | RSSI | `x, y, P0, beta` | — |
| 3 | range | `x, y` | `b = 0` |
| 4 | range | `x, y, b` | — |

The point of the pairs is the **information price of a nuisance parameter**: 1 vs 2 and
3 vs 4 differ only in whether a parameter is known or estimated, so the difference in
their bounds isolates what estimating it costs. Modes 3 and 4 additionally isolate
*misspecification*: when `b_true > 0`, mode 3 is solving the wrong problem.

Defined at `src/solver.py:71`.

---

## 3. Maximum likelihood becomes weighted least squares

For independent Gaussian noise, the log-likelihood of `theta` given `z` is

```
log L(theta) = -(1/2) * sum_i (z_i - h_i(theta))^2 / sigma^2 + const         (4)
```

where `h_i` is the noise-free model — (2) without `n_i`, or (3) without `n_i`.
Maximising (4) is minimising

```
J(theta) = sum_i (z_i - h_i(theta))^2 / sigma^2                              (5)
```

so **the MLE is the weighted-least-squares solution**. Two consequences worth stating
explicitly:

- With one sensor type and constant `sigma`, the `1/sigma^2` factor is a positive
  constant multiplier. It does not move the argmin — it is *cosmetic* here. It would
  become load-bearing the moment two measurement types with different units are fused,
  since it is what makes dB and metres commensurable.
- Gaussian noise is what makes ML equal least squares. Under heavy-tailed NLOS the
  least-squares objective stops being the MLE, which is the theoretical reason robust
  losses (Huber, L1) appear in the NLOS literature.

Implemented at `src/solver.py:287` (`objective`).

### 3.1 Gradient

Differentiating (5), with `r_i = z_i - h_i`:

```
dJ/dtheta = -(2/sigma^2) * sum_i r_i * dh_i/dtheta                           (6)
```

Implemented at `src/solver.py:317` (`gradient`), where `w = -2/sigma^2`.

### 3.2 Model derivatives

For RSSI, apply the chain rule to (2) using (1). With `log10(v) = ln(v)/ln(10)`:

```
dh_i/dp = -10*beta/ln(10) * (1/d_i) * u_i = -10*beta/ln(10) * (p - a_i)/d_i^2   (7)
dh_i/dP0   = 1                                                                  (8)
dh_i/dbeta = -10 * log10(d_i/d0)                                                (9)
```

The `1/d_i^2` in (7) is the whole story of RSSI localization: sensitivity decays with
the *square* of distance, so far anchors contribute almost nothing and the bound grows
quickly with scale.

For range, from (3) and (1):

```
dh_i/dp = u_i                                                                  (10)
dh_i/db = 1                                                                    (11)
```

Sensitivity is *unit magnitude at every distance* — the structural reason range beats
RSSI by two orders of magnitude in this project, and why its bound is scale-free (§4.3).

Code: (7) at `src/crlb.py:226`, (9) at `:255`, (10) at `:311`.

---

## 4. Fisher information and the CRLB

### 4.1 Definition and the Gaussian case

The Fisher information matrix is

```
F(theta) = E[ (d log L/dtheta) (d log L/dtheta)^T ] = E[ -d^2 log L/dtheta^2 ]  (12)
```

From (4), `d log L/dtheta = sum_i r_i/sigma^2 * dh_i/dtheta`, and at the true
parameter `r_i = n_i ~ N(0, sigma^2)` with `E[n_i n_j] = sigma^2 delta_ij`. So

```
F = (1/sigma^4) * sum_i sum_j E[n_i n_j] (dh_i)(dh_j)^T
  = (1/sigma^2) * sum_i (dh_i/dtheta)(dh_i/dtheta)^T                          (13)
```

Implemented at `src/crlb.py:228` (RSSI) and `:311` (range).

Note what (13) is: a sum of outer products, so `F` is positive semi-definite
automatically, and it is **singular** whenever fewer than `dim(theta)` of the `dh_i`
are linearly independent. That is the algebraic form of "bad geometry".

The Cramer-Rao bound states that any unbiased estimator satisfies

```
Cov(theta_hat) >= F^-1        (positive semi-definite ordering)                (14)
```

and the position RMSE bound reported everywhere in this project is

```
RMSE_bound = sqrt( trace( [F^-1]_position block ) )                            (15)
```

**The word "unbiased" carries the whole caveat.** Mode 3 under `b_true > 0` is biased,
so (14) does not constrain it — which is why its measured efficiency can exceed 1
(§5, and it does: 1.29). A constrained estimator sitting on a box bound is also outside
(14)'s scope, because the constraint supplies information `F` never counted. Both
appear in the results and both are correct behaviour, not bugs.

### 4.2 The price of a nuisance parameter (Schur complement)

Partition the augmented FIM over `theta = (p, eta)` with `eta` the nuisance:

```
F = [ A   B ]        A = position block, C = nuisance block
    [ B^T C ]
```

The position covariance when `eta` must also be estimated is the inverse of the
**Schur complement**:

```
Cov(p_hat) = ( A - B C^-1 B^T )^-1                                             (16)
```

Since `B C^-1 B^T` is PSD, `A - B C^-1 B^T <= A`, therefore

```
Cov(p_hat | eta unknown) >= Cov(p_hat | eta known)                             (17)
```

**Estimating a nuisance parameter can never improve the position bound, and strictly
worsens it unless `B = 0`** — that is, unless the nuisance is information-orthogonal to
position. `B = 0` is the geometric condition for a "free" nuisance parameter, and it is
what exp3's alignment analysis measures.

Implemented at `src/crlb.py:126` and `:161`. Note the augmented FIM's position block is
identical to the position-only FIM (verified in
`tests/test_estimator_validation.py`) — augmentation adds rows and columns, it does not
alter `A`. Without that, the two bounds would not be comparable and the whole
information-price comparison would be measuring two different quantities.

### 4.3 Two scaling laws that fall out

**RSSI bound is linear in scale.** Scale the geometry by `k`: `d_i -> k*d_i` and
`u_i` is unchanged, so by (7) `dh_i/dp -> (1/k) dh_i/dp`, hence `F -> F/k^2` and
`sqrt(trace(F^-1)) -> k * sqrt(trace(F^-1))`.

**Range bound is scale-free.** By (10) `dh_i/dp = u_i` does not depend on `d_i` at all,
so scaling the geometry leaves `F` *exactly* unchanged.

Both were confirmed numerically in the original scaling audit: RSSI scaled linearly
with extent, while the range bound remained identical to floating-point precision.
The identities follow directly from the FIM equations above and should be regenerated
as part of any final paper artifact rather than copied from a stale result file.

**Bounds are inversely proportional to sqrt(N)** only when added anchors are
statistically equivalent. Measured exponents are `-0.741` (RSSI) and `-0.611` (range),
both steeper than the naive `-0.5`, because anchors added inside a fixed box also
improve geometry — the two effects compound. Worth stating rather than smoothing over:
the naive prediction is wrong for a reason.

### 4.4 RSSI and range are the same problem

Comparing (7) and (10), the RSSI gradient is the range gradient scaled by
`10*beta/(ln(10) * d_i)`. So RSSI at `sigma_dB` carries the same information as ranging
with a *distance-dependent* effective sigma:

```
sigma_equiv(d_i) = ln(10)/(10*beta) * d_i * sigma_dB                           (18)
```

At this project's defaults, `sigma_equiv ~ 0.46 * d_i`, i.e. **46 % of the range** —
verified as `sigma_equiv_frac_of_dist = 0.4605`, and the FIM identity holds to
`3.33e-16`. This is the single most useful intuition in the project: RSSI is not a
different kind of measurement, it is a very bad ranging measurement whose quality
degrades linearly with distance.

Because that identity is algebra inside this project's own code, confirming it verifies
the *implementation*, not the world. It belongs in `tests/`, not in a results section.

---

## 5. Misspecification bias (mode 3 under NLOS)

When `b_true > 0` but mode 3 forces `b = 0`, every residual is offset by `b_true`. The
estimator absorbs what it can into position. Linearising `h` about the truth, the
first-order displacement is the least-squares fit of a constant offset onto the bearing
directions:

```
delta_p ~= b_true * ( sum_i u_i u_i^T )^-1 ( sum_i u_i )                       (19)
```

Two testable claims, and they are testable *separately*:

1. **Magnitude** is linear in `b_true`, slope `|| (sum u u^T)^-1 (sum u) ||`.
2. **Direction** is fixed by geometry alone — independent of `b_true`.

`exp2` confirms both. Predicting a *direction* and hitting it is what makes this a real
test rather than a curve fit: a wrong derivation would still produce a straight line.

The mechanism also explains the efficiency anomaly. Mode 3's total error is
`sqrt(bias^2 + variance)`, and (14) bounds only the variance of an *unbiased*
estimator. So mode 3's measured RMSE exceeds its own CRLB (efficiency 1.29 at
`b_true = 40`) with no contradiction. Mode 4, correctly specified, reaches 17.9 m —
better than mode 3's bound. **That comparison is the project's headline result**, and it
only became visible after ensemble RMSE replaced single-trial error.

---

## 6. Why multistart, and when it is unnecessary

`J` in (5) is non-convex in `p`. For range data the residual `z_i - d_i(p)` has a cone
singularity at each anchor; for RSSI the `log10` compounds it. Multiple local minima are
possible, especially with few anchors or a target outside the convex hull.

The pipeline: LHS candidates -> cheap screening -> IPOPT polish -> cluster survivors ->
report distinct optima (`src/pipeline.py`).

**But `exp5` shows the clustering earns nothing at the tested geometry:**

| variant | median error (m) |
|---|---|
| full pipeline | 1522.2044023 |
| brute-force 30 starts | 1522.2043922 |
| single centroid solve | 1522.2043973 |
| no polish | 3922.10 |
| single random start | 1671.78 |

Agreement to seven significant figures. The value is entirely in **screening plus IPOPT
polish**; the clustering machinery is inert here. Reported plainly because it is a
result, not a failure: a large part of the multistart localization literature assumes
this apparatus is needed without checking. The open question is where it *starts* to
matter — few anchors, target outside the hull, high noise — and that is unmeasured.

One caveat on the clustering itself: `exp7` finds a 73 % basin-inconsistency rate for
RSSI at `b_true = 40`. The Euclidean K-means proxy for basins of attraction fails most
of the time in exactly the regime where basins would matter.

---

## 7. What is derived here but not yet implemented

**Constrained CRLB.** Modes 2 and 4 hit their box bounds routinely — observed
`beta_hat = 4.500` exactly (bound 4.5) and `P0_hat = -15.000` exactly (bound -15). At an
active constraint the classical bound is the wrong yardstick: with `q` active
constraints having Jacobian `G`, the correct bound projects onto the feasible tangent
space,

```
Cov >= P (P^T F P)^-1 P^T,     P = basis of null(G)                            (20)
```

which is why modes 2 and 4 report efficiency *below* 1 (0.848, 0.90) without any
estimator bug. Until (20) is implemented, those two efficiencies should be read as
"compared against a bound that does not apply".
