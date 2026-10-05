# Reliability follow-up: search failures versus sensor coverage

Protocol: [frozen design](RELIABILITY_DIAGNOSTIC_PROTOCOL_2026-10-03.md).
Executed estimator/harness commit: `125b15073aae545a97508668de6f033fdc9baa91`.
Both experiments started from that clean commit with four numerical-library
thread limits set to one. Source snapshots and installed package versions are
embedded in the result archives. The estimator, likelihood, bounds and local
solver are unchanged.

## 1. Existing large-error cases are recoverable with more search

This is an **exploratory diagnosis of the existing 500-scene confirmation**,
not a new method confirmation. We selected all seven extension results above
500 m and 28 random other scenes. An additional 32 truth-free full-ROI starts
used at most 20,000 additional likelihood evaluations, retaining the lowest
accepted objective including the original result. Separately, a refinement
initialized at the true parameters was used only as an offline diagnostic.

| Saved scene | Original error (m) | Extra-search error (m) | Truth-start diagnostic error (m) | Extra likelihood calls |
|---|---:|---:|---:|---:|
| 153 | 609.45 | 92.51 | 92.51 | 11,441 |
| 207 | 1,047.66 | 23.75 | 23.75 | 14,608 |
| 409 | 780.10 | 149.60 | 31.00 | 14,706 |
| 418 | 660.94 | 48.34 | 48.34 | 15,994 |
| 463 | 714.23 | 17.92 | 17.92 | 13,038 |
| 474 | 700.98 | 79.04 | 79.04 | 13,440 |
| 483 | 639.80 | 133.50 | 118.88 | 14,988 |

Error is matched-source RMS within a scene, not the maximum individual-source
error. All seven obtained a materially lower objective and lower error. The
extra search used an average 14,031 likelihood calls in these seven cases,
**in addition to** the original policy's work. All completed 32 extra attempts.
This is strong case-level evidence of search-recoverable failures, not evidence
that a 7-start/5,000-call estimator has been repaired. The frozen 500-scene
worst-case error remains 1,047.66 m; do not replace it with this selected-case
diagnostic. None of these results establishes a global optimum.

All seven original paths stopped at the **seven-attempt limit**, not the
5,000-call limit: actual use ranged from 2,155 to 3,472 calls. Thus there is
unused likelihood-call allowance in these failures. Testing additional starts
within the existing total cap is a motivated next experiment, but these data do
not demonstrate that such a policy would recover all seven within that cap.

Among the 28 sampled controls, one had a materially lower objective and an
error reduction greater than 1 m; none ended above 500 m. This selected sample
does not estimate the performance or failure rate of a new algorithm.

### Lower objective is not the same as lower localization error

Scene 409 makes this visible: the extra-search result has objective **14.014**
and error **149.60 m**; the truth-start result has the higher objective
**16.655** but much smaller error **31.00 m**. The operational estimator cannot
choose the latter using truth. Thus additional search can fix a missed basin
while still selecting a less accurate solution than another feasible fit.
This comparison does not separate finite-sample noise from approximation error:
generation sums independent lognormal links, while fitting uses the
Fenton-Wilkinson approximation.

All seven original and extended estimates hit at least one parameter bound.
Bound hits alone therefore do not distinguish the catastrophic from the
recovered estimate. None of the 35 original or retained extra-search estimates
has a sensor-source distance within 1 mm of the 1 m floor; that edge case is not
visible at these endpoints (this says nothing about intermediate solver probes).
The archived information spectra are scale-dependent local diagnostics, not
formal inequality-constrained CRLBs.

## 2. Fresh sensor-coverage stress test

The full run is in progress. No conclusions from partial results are reported.
The registered comparison uses 300 fresh latent scenes, each with full-region
and corner-only sensor coverage, and both unchanged estimators. Sources,
powers, and link-noise draws are paired across geometries; informative power
and sigma bounds are identical. The historical wider-power-bound stress test
is not substituted for this geometry-only comparison.

## Reproduction and verification

Activate the locked `basinloc` environment and set OMP, OpenBLAS, MKL and
NumExpr thread counts to one, as shown in the repository README. Use new output
directories. The diagnosis requires the original confirmation input or its
restored archive.

```powershell
python -m experiments.reliability_diagnosis --out results/new_tail_diagnosis
python -O -m experiments.reliability_diagnosis --verify --out results/new_tail_diagnosis
python -m experiments.coverage_stress --phase smoke --out results/new_coverage_smoke
python -m experiments.coverage_stress --phase full --out results/new_coverage_full
python -O -m experiments.coverage_stress --verify --out results/new_coverage_full
```

The experiment commit passed **145 tests**, including deliberately corrupted
measurements, incumbents and paired intervals. Verifiers use explicit exceptions
and check source/protocol hashes, raw-data binding, call budgets, parameter
bounds, independently arranged moment likelihoods, exhaustive source matching,
and reconstructed summaries. Coverage verification also replays paired
measurement generation and recomputes every reported bootstrap interval.

These experiments add synthetic evidence only. Known source count and path-loss
exponent, informative nuisance bounds, external-method comparisons and measured
RSS validation remain limitations or unfinished work. The current manuscript
has not been silently rewritten to claim these diagnostic results as a new
validated estimator.
