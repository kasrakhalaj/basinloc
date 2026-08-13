# Basinloc architecture and scientific contract

## 1. The four concepts that must not be conflated

For a measurement mean `h(theta)`, every symbol belongs to exactly one category:

1. **Observed data:** RSSI/range measurements and anchor coordinates.
2. **Fixed model parameters:** known `P0`, `beta`, `b`, noise scales and `d0`.
3. **Decision variables:** quantities estimated by minimizing the objective.
4. **Constraints:** the feasible set of those decision variables.

If `P0` and `beta` are known, the clean formulation removes them from `theta` and
uses them as constants. Adding variables plus equality constraints
`P0 = P0_known`, `beta = beta_known` is mathematically equivalent but enlarges the
KKT system without adding information. If they are uncertain, they should either be
estimated, bounded, or given an explicit prior/regularization term.

The legacy modes remain compatibility aliases, but new experiments use these
orthogonal `SolverConfig` controls:

| Scientific choice | Configuration |
|---|---|
| RSSI vs range likelihood | legacy mode family / `uses_rssi` |
| nuisance known vs estimated | `estimates_nuisance` (mode 1/3 vs 2/4) |
| fixed known range offset | `b_fixed_m` |
| position box | `position_bounded` |
| nuisance box | `nuisance_bounded` |
| screening treatment | `screening_nuisance = profiled/nominal` |
| curvature supplied to IPOPT | exact analytic Hessian |

This makes factorial causal comparisons possible. “Constrained versus
unconstrained” is not a scientific factor unless the estimated parameter set is held
constant.

## 2. Runtime layers

```text
Scenario/data generation
    src/geometry.py, src/anchors.py, src/propagation.py
        |
        v
Statistical model and information benchmark
    src/solver.py objective/gradient/Hessian
    src/crlb.py FIM, ordinary and constrained diagnostics
        |
        v
Conditional nuisance handling
    src/profiling.py
        |
        v
Global-start policy
    src/candidates.py -> src/clustering.py
        |
        v
Local estimation
    src/solver.py::solve_localization (IPOPT)
        |
        v
Evaluation and experiments
    src/metrics.py, src/pipeline.py, experiments/
```

The estimator is the objective plus feasible set. Candidate generation and
clustering are optimization policies, not part of the statistical measurement model.
The CRLB evaluates the assumed likelihood; it does not certify global convergence.

## 3. Derivative contract

The weighted nonlinear least-squares objective is

```text
f(theta) = sum_i (z_i - h_i(theta))^2 / sigma^2.
```

The solver supplies:

```text
grad f = -2/sigma^2 sum_i r_i grad h_i
Hess f =  2/sigma^2 sum_i [grad h_i grad h_i^T - r_i Hess h_i].
```

All derivatives are written in physical units, tested against central differences,
and transformed internally by `theta_real = center + scale * theta_scaled`. The
scaled Hessian is `S^T H_real S`. Bounds have zero Hessian and the current NLP has no
general constraint rows (`m = 0`).

## 4. Screening contract

For a candidate position, joint modes default to the profiled objective:

- mode 4: `b_hat(p) = clip(mean(z - d(p)), 0, b_max)`;
- mode 2: bounded linear least squares in `(P0, beta)`.

Thus candidate costs answer “how well can this position fit?” rather than “how well
does this position fit when nuisance variables are arbitrarily frozen at their initial
guess?” Nominal screening remains as an ablation.

## 5. Paper claim hierarchy

Claims should be made in this order:

1. **Algebraic verification:** gradient and Hessian finite differences, zero-noise
   recovery, independent optimizer agreement.
2. **Estimator verification:** paired Monte Carlo over noise, bias, RMSE, coverage and
   convergence rate.
3. **Geometry robustness:** repeat over independently generated anchor layouts and
   targets; geometry is the resampling unit for confidence intervals.
4. **Model robustness:** common bias, link-specific bias/outliers, correlated
   shadowing, and deliberate parameter misspecification.
5. **Global optimization:** compare start policies against equal solve budgets and a
   high-budget reference; report probability of reaching the best-known objective.

A single draw may illustrate behavior but cannot establish estimator superiority.
An ordinary CRLB ratio is not called efficiency for a biased, misspecified, or
active-bound estimator.

## 6. Primary experiments

- `experiments/factorial_design.py`: paired multi-geometry range study separating
  known bias, wrong fixed bias, free bias estimation, physical nuisance bounds, and
  position bounds.
- `experiments/robust_nlos_study.py`: paired multi-geometry comparison of least
  squares, common-bias estimation, and Huber loss under link-specific obstruction.
- `experiments/global_start_study.py`: historical pilot start-policy comparison.
- `experiments/global_start_study_v2.py`: current random-geometry, fresh-candidate
  start-policy experiment with objective-aware K-means representatives, profiled
  nuisance starts, a mode-aware DE comparator, geometry-level bootstrap intervals,
  and a stronger independent best-known reference. See `docs/GLOBAL_START_STUDY_V2.md`.
  Replacing the finite reduction selector with a formally calibrated MLSL schedule
  remains future work.

The most defensible current research story is not “K-means solves localization.” It is
the interaction between nuisance identifiability, physical bounds, model
misspecification, and the failure of spatial clusters to reliably represent RSSI
attraction basins.
