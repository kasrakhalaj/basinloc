# Multi-source BCS / Eq. (23) Reproduction Audit

## Scope

This audit isolates the sparse front end of the Chu et al. multi-source localization
pipeline:

`RSS -> localization dictionary -> BCS -> s_hat -> Eq. (23) -> candidate set -> K-means`

The goal is to distinguish a BasinLoc implementation bug from an ambiguity/inconsistency
in the published sparse-front-end description. No hidden top-K rescue is used in the
paper reproduction path.

## Primary sources checked

1. Yueyan Chu et al., *RSS-based Multiple Sources Localization with Unknown Log-normal
   Shadow Fading*, arXiv:2110.10435 / IEEE TVT.
2. Shihao Ji, Ya Xue, Lawrence Carin, public BCS reference implementation
   `BCS_fast_rvm.m` associated with *Bayesian Compressive Sensing*.
3. The authors' earlier related paper, *Multiple Sources Localization with Sparse Recovery
   under Log-normal Shadow Fading*, arXiv:2105.15097.
4. MATLAB documentation for `std`.

## Confirmed BasinLoc implementation mistakes

### 1. The previous `bcs_fast_rvm` was not reference-semantics BCS_fast_rvm

The previous BasinLoc routine:
- normalized every dictionary column separately,
- started from an empty active set rather than the reference first-basis initialization,
- updated the noise variance repeatedly inside the basis-selection loop,
- used a different stopping condition/default tolerance,
- clipped negative posterior coefficients to zero before Eq. (23).

The public Ji/Xue/Carin reference instead:
- initializes the first basis from `(Phi' t)^2 / sum(Phi.^2)`,
- keeps the supplied `sigma2` fixed during the fast basis-selection loop,
- recommends `eta = 1e-8`,
- returns signed active `weights` plus `used` indices,
- re-estimates `sigma2` only after the loop.

BasinLoc now follows those reference semantics and zero-pads the returned signed active
weights back to the full grid vector.

### 2. The previous Eq. (23) used the wrong MATLAB standard-deviation convention

The paper writes

`Thr = max(s_hat) - std(s_hat)`.

MATLAB `std(vector)` uses the `N-1` normalization by default. The prior BasinLoc path
used NumPy's default `ddof=0` (`N` normalization). The scientific path now uses
`np.std(s_hat, ddof=1)`.

This is a real reproduction bug, but it is numerically too small to explain the
candidate-collapse problem for a 441-point vector.

### 3. Post-hoc positivity clipping was not faithful to the declared BCS solver

The public BCS reference returns signed posterior weights. The final localization
paper's Eq. (22) does not print a non-negativity constraint. Therefore clipping
negative BCS coefficients to zero before Eq. (23) was an undocumented algorithm change.

The default BCS result is now signed. `bcs_em` and FISTA remain explicit diagnostic /
ablation methods and must not be described as the final-paper BCS implementation.

## Hypothesis rejected: active-positive thresholding is not the fix

The earlier diagnostic suggested computing `std` only over positive active coefficients.
That interpretation is not supported by the paper and is not robust.

For the exact three-sparse vector

`[3800, 3000, 2200, 0, ..., 0]` with `N=441`,

even positive-only sample standard deviation retains only two coefficients. The full
paper/MATLAB interpretation retains only the strongest one.

The new diagnostic keeps active-only and positive-only variants as labeled diagnostics,
but neither is used by the scientific path.

## Stronger result: Eq. (23) is intrinsically fragile for the paper's power range

For an ideal, perfectly recovered three-sparse vector with `N=441`, `K=3`, and powers
drawn uniformly from the paper-style range `[2000, 4000] mW`, a deterministic
20,000-trial audit gives:

- candidate count 1: 13,344 trials
- candidate count 2: 5,806 trials
- candidate count >=3: 850 trials
- Eq. (23) passes the `K=3` requirement: **4.25%**
- Eq. (23) fails the `K=3` requirement: **95.75%**

This result contains no sparse solver at all. It proves that a literal full-vector
Eq. (23) can fail even when sparse recovery is perfect, whenever source powers are
sufficiently unequal.

It does **not**, by itself, prove what private MATLAB object the paper's authors passed
to `std`.

## Reference BCS stress test

With the corrected reference-semantics BCS, `M=90`, `N=441`, `K=3`,
`alpha=2.5`, `sigma=4 dB`, and random powers in `[2000,4000] mW`:

- 20 reproducible random scenes were tested,
- Eq. (23) candidate counts were 1 in all 20 trials,
- `K=3` pass rate was **0/20**,
- median BCS active count was about 10.5,
- median reconstruction residual ratio was about 0.028,
- median solver iteration count was about 42.

So the corrected BCS is fitting the observation reasonably well while the published
threshold still discards too many candidate grid points.

The deterministic controlled cases tell the same story. In the on-grid noiseless case,
reference BCS recovers the three correct grid points but Eq. (23) still retains only the
strongest coefficient. In the off-grid cases, the strongest recovered grid points remain
spatially informative, but the threshold removes most of them.

## Paper-level inconsistency / under-specification

The final paper states that:
- Eq. (22) can be solved by BPDN, OMP, or BCS,
- the authors adopt BCS,
- off-grid sources spread recovered power onto neighboring grid points,
- Eq. (23) thresholds `s_hat`,
- Eq. (24) uses `s_hat` directly as K-means averaging weights.

The final printed Eq. (22) has no explicit `s >= 0` constraint.

The authors' earlier related paper is materially different at the sparse stage:
- it explicitly uses BPDN,
- its sparse variable satisfies `0 <= s_n <= 1`,
- it introduces the same `max(s)-std(s)` adaptive threshold and weighted-candidate
  mechanism.

This suggests a plausible migration issue: the threshold/clustering mechanism was
developed for a bounded non-negative BPDN vector and then retained when the final paper
described the sparse solver as BCS. This is an inference from the public papers; it is
not proof of the authors' unpublished code.

## Scientific policy implemented in BasinLoc

The project now separates **faithful reproduction** from **possible repairs**.

For the default paper path:
- use reference-semantics BCS,
- use signed full zero-padded `s_hat`,
- use MATLAB-style `std(..., ddof=1)`,
- do not silently top-K rescue,
- raise/record `SparseCandidateError` when fewer than K candidates survive.

This is intentionally strict. A method that changes the candidate rule must be labeled
as a modified method/ablation, not reported as the published algorithm.

## Consequence for the current paper-validation experiment

After correcting the BCS implementation and Eq. (23) convention, the current `--quick`
paper-validation run has a 0% valid-run rate in its one-trial-per-setting smoke test
because Eq. (23) fails before K-means/ML. The pairing checks still remain invariant.

That is a scientifically useful result: the previous code could proceed only because its
BCS semantics and positivity handling differed from the public reference. The corrected
implementation exposes the unresolved paper-level sparse-threshold issue instead of
hiding it.

## Recommended next research step

Do not tune Eq. (23) blindly.

Run two explicitly named branches:

1. **Published-semantics audit** — keep the strict implementation exactly as it is now
   and report the threshold failure rate.
2. **Modified robust candidate selection** — test a clearly labeled alternative such as
   spatial local maxima / non-maximum suppression followed by top-K-or-more candidate
   retention, or a bounded non-negative sparse solver inspired by the predecessor paper.

If the modified method is used in a thesis/paper, describe it as a correction/extension,
not as an exact reproduction of Chu et al.

The highest-value external check would be obtaining the authors' actual sparse-recovery
MATLAB code or asking exactly what object was passed to `std()` after `BCS_fast_rvm` and
whether a non-negativity operation was applied before Eq. (23).
