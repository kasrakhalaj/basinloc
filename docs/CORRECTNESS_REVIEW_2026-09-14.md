# Correctness review - 14 September 2026

## Verdict and scope

The current multisource results are numerically reproducible and the primary
comparison survives independent reconstruction. This is not a certification that
every historical experiment, all possible inputs, the full author implementation,
or every scientific interpretation is correct. This review changed no estimator,
saved experiment, maintained manuscript, or published audit archive.

The review inspected the active multisource model and policies, reporting and
verification code, follow-up design, core single-source objective/derivatives,
and the current manuscript source. It reran the full test suite and performed
additional read-only numerical checks outside the saved reporting pipeline.

## Independent checks that passed

- 111 tests passed (6.27 seconds); dependency consistency check passed.
- All 51 existing artifact manifest entries match their SHA-256 hashes.
- Reconstructed selected outputs from attempt traces for all 4,900 scene/settings
  in the six reported studies, including the original validation. Checked
  best-so-far versus last-output selection and matched squared position errors.
- Reconstructed all 108 saved paired comparisons, including common-successful
  RMSE differences, ROI-diagonal decision scores, paired failure differences,
  discordance tests and 4,000-resample percentile intervals. Maximum discrepancy
  in RMSE statistics was 9.81e-13 m.
- Independently differentiated the Fenton-Wilkinson moments analytically and
  compared the resulting full scaled information matrices on all 1,000 fresh
  confirmation scenes. Maximum relative matrix-norm error was 7.17e-5;
  maximum relative minimum-eigenvalue error was 1.53e-5. The fixed-bin membership
  and failures agree exactly: 0/263, 4/264, 15/237 and 59/236.
- The likelihood moment construction and parameter-dependent variance term are
  consistent with the stated lognormal approximation. Ground truth is not passed
  to the estimator policies for start or output selection.

The fresh primary result remains SDU incumbent minus pool restart = 19.97 m,
95% paired bootstrap CI [4.23, 37.23] m, on 922 common-successful scenes.
Both policies have 78/1,000 missing outputs. This is an equal-allocation comparison,
not equal actual work, an exact maximum-likelihood solution, or a universal ranking.

## Findings, in priority order

### 1. Material SDU implementation choice is missing from the main description

`src/multisource.py::_replace_weak_grid_points` removes the smallest absolute
nonzero sparse coefficients. The public Chu preprint describes removing the
smallest values among nonzero coefficients (discussion around Eq. 27). These
are different interpretations for signed BCS coefficients. The source-code
comment explains the choice, but the maintained manuscript does not state it.

Fresh-scene check: 927/1,000 initial sparse recoveries contained negative active
coefficients. Among the 922 successful first SDU refinements, 863 initial sparse
recoveries had negative coefficients, and signed-value versus magnitude sorting
would choose different first-deletion sets in 806 cases. These are counterfactual
deletion-set comparisons, not rerun performance results for another SDU variant.

Action: document the absolute-magnitude deletion rule, numerical active-support
threshold, nuisance warm starts, and identity matching. Retain the interpretation
as a comparison of the implemented modified policies. Do not silently change the
rule beneath existing results or claim refutation of the authors' implementation.
If author-equivalent performance is the intended claim, a separately declared
variant comparison and final-source verification are required.

### 2. The automated verification claim is broader than its checks

`experiments/verify_budgeted_multisource.py` hashes `paired.json` but does not
recompute its confidence intervals or paired effects. It also relies on the
stored `last` selection rather than independently reconstructing all last-output
semantics. Its final input digest list excludes raw scene files. The report and
packaging steps can therefore trust a stale verification after raw-only edits.
Many critical gates use `assert`, which is disabled by optimized Python execution.

The independent checks in this review found no corruption or statistical mismatch
in the current artifacts. Action: turn those checks into permanent verification
gates, bind raw inputs to verification, and use explicit exceptions for critical
validation. A hash proves unchanged bytes, not correct arithmetic.

### 3. Smooth-solver assumptions have a real, rare distance-floor edge case

The model uses max(distance, 1 metre), creating a nondifferentiable surface at
one metre. Confirmation scene 789 has returned estimates within one millimetre
of this surface for pool restart, SDU incumbent and SR-ML. Large ordinary gradient
residuals there cannot be interpreted with smooth KKT reasoning alone.

An analytic-gradient/projection descent probe found no objective decrease above
1e-5 for either primary policy on its 922 returned estimates over the tested
step sizes; this is a limited diagnostic, not an optimality certificate. Excluding
scene 789 post hoc gives a primary RMSE difference of 20.35 m rather than 19.97 m.
This exclusion is a sensitivity check only; it does not replace the declared result.

Action: disclose the nonsmooth floor and distinguish near-floor estimates from
ordinary smooth-stationarity checks. Do not automatically reject them or change
the physical model to obtain a preferred result.

## Scientific limits that are not arithmetic bugs

- Frequent power-bound hits prevent an unconstrained-efficiency interpretation.
- The full surrogate FIM is not the true sum-model information matrix or a
  constraint-aware CRLB. The replicated failure association is not its cause.
- The DGP comparison also changes initialization and selection into common
  successes; it is not an isolated measure of likelihood approximation bias.
- The policy comparison changes dictionary updates, nuisance restart behavior
  and actual work together; it is not a one-factor causal ablation of updating.
- The evidence is synthetic; measured-data performance and full literature
  reproduction remain unestablished. The historical Mode-1 archive was not
  independently reprocessed in this review.

## External sources checked

- [Chu et al., public preprint, Eq. 27 discussion and Algorithm 1](https://arxiv.org/html/2110.10435v1).
- [SciPy SLSQP documentation: stopping criteria and success status](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html).

Recommended next action is a documentation/verification correction, not a new
solver or an unplanned rerun of all experiments.
