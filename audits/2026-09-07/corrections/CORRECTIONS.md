# Corrections and verification - 7 September 2026

The identified implementation and reporting defects have been corrected. This
does **not** mean the estimators are globally optimal, the entire project is
error-free, or the work is ready for publication without further experiments.
The earlier `PROJECT_REVIEW.md` remains a historical audit, not the current status.

## Implemented corrections

| Audit issue | Correction |
|---|---|
| IPOPT relaxed bounds conflicted with physical acceptance tolerance | Disable bound relaxation; retain raw feasibility checks; reject non-finite final results. Scene 258 is a regression test. |
| Solver final objective was uncounted | Count final verification through the same objective counter. Exact derivative formulas retained. |
| Simulator/solver disagreed at anchor coincidence | Share the 1e-6 m distance floor and zero derivative within it; reject nonregular near-anchor CRLB evaluations. |
| Invalid scales/configuration silently accepted | Validate finite RSS parameters, geometry extents, solver options, multi-source counts/domains and Hu input/rank/overflow. |
| Zero-noise FIM had infinities/NaNs and invented conditioning | FIM requires positive noise; zero-noise CRLB is a validated limiting result with explicitly labeled unit-noise reference information. Geometry starts always use unit-noise information. |
| Misleading CRLB/active-bound explanations | Correct PSD ordering, bias caveats and local equality-benchmark terminology. Mixture interpolation is explicitly not a theorem. |
| Empty K-means groups and invalid k=n edge | Repair empty groups; support distinct singleton groups; reject impossible duplicate-only groupings and non-finite inputs. |
| Best-of-N endpoint clustering added no value | Remove it and replace misleading exhaustive/global labels with best-of-N. |
| Means got free clustering time | Time member and mean clustering independently. Count actual solves and objective/gradient evaluations. |
| Failed estimates could be hits or arbitrary unreported fallbacks | Declare a deterministic fallback policy, keep failures in policy RMSE, separately show successful-only RMSE, exclude failures from hits and objective ties. |
| All-failed reference could crash | Safely represent a missing best-known objective; never claim a hit without an accepted feasible reference. |
| Raw and clipped Hu were conflated | Separate raw Hu, ROI-projected Hu and Hu-initialized one-solve results; add Top-1 baseline. |
| Incomplete scientific metrics | Add paired scene-bootstrap RMSE-difference intervals, P99/max, threshold exceedances, failure/boundary rates and saved estimates. |
| Missing fixed-geometry bias decomposition | Add a non-oracle noise sweep reporting bias norm, covariance trace, MSE and their exact empirical identity. |
| Invalid F-W penalty accepted as convergence | Reject the finite penalty sentinel, non-finite/domain-invalid parameters and infeasible final values. |
| Failed ML fed into SDU | Stop and preserve failure status, message and actual iteration count. |
| Multi-source assignment inconsistent with RMSE | Hungarian matching minimizes squared distances. |
| Mean per-trial RRMSE mislabeled as ensemble metric | Add ensemble RRMSE/RMSE with square root after averaging squared values; retain explicitly named per-trial means for compatibility. |
| SDU/SR-ML compared different successful populations | Compare common successful scene pairs per setting; report pair counts and conditional scope. |
| Dependent setting averages used for trend p-values | Keep descriptive rank correlation; remove the inferential p-value. |
| Degenerate weighted centers aborted inconsistently | Surface structured sparse-candidate failures without inventing centers. |
| Plot dependency missing | Install and pin Matplotlib and its project dependency closure; pip dependency check passes. |
| Dirty HEAD insufficient to reproduce a run | Save exact source snapshots, hashes, Git state, packages, seeds, observations and per-start traces. Existing unrelated changes remain untouched by Git commits. |
| Source snapshots confused test discovery | Restrict pytest discovery to the real tests directory. |
| Presentation omitted boundary column | Repair the row formatter; label conditional populations and projected Hu. |
| Duplicate manuscripts and unsupported claims | Maintain one source with generated validation tables. Withdraw global/invariance/always-better/convergence-rate claims and correct the 51.5% arithmetic example. |
| Unrelated stale PDF | Move it recoverably to historical-manuscripts; build and visually inspect the actual localization PDF. |

The large-scale runner was reduced from about 580 lines to 307 while
adding traceable reporting. Small shared utilities were added instead of a new
framework. Older harnesses remain compatibility experiments; the corrected
large-scale runner is the maintained source of new sampling-study results.

## Verification actually performed

- **92 tests pass**, including independent numerical derivative tests and new
  regression tests for acceptance, degeneracy, metrics and the main runner.
- `pip check`: no broken requirements.
- Corrected N=50 validation: **100 scenes x 6 noise levels**, 9,000 method rows,
  **76,200 local solves**. All 600 scene/noise datasets have raw per-start traces.
- Corrected N=10 validation: the same 100 scenes and six noise levels, 9,000
  method rows, **28,200 local solves**.
- Fixed geometry 0, unbounded estimator, 10 fixed candidate starts:
  **300 realizations at each of 0.1, 0.5, 2 and 6 dB**, comparing Top-3 with
  best-of-10. This adds **15,600 local solves**, for **120,000** across these
  three main validation runs (not counting tests and smoke runs).
- Independent `verify_corrected.py` reconstructs RMSE/P99, checks source-snapshot
  hashes, unique keys, solve totals, selected accepted objectives, position errors
  and final-objective consistency. Maximum objective reconstruction discrepancy
  is about **1.11e-12**. See `verification.json`.
- The largest absolute MSE-decomposition residual is **1.46e-10 m²**, consistent
  with numerical roundoff.
- Strict multi-source quick run: **141/141 method-setting rows fail the literal
  threshold**. Explicit NMS quick variant: **132 valid, 9 candidate failures**.
  These are method-setting rows from paired one-trial sweeps, not 141 independent
  deployment trials. Neither count demonstrates a localization-accuracy advantage.
- The four-page localization manuscript PDF was compiled from the maintained
  source with generated current validation tables and all pages visually checked.

## What the corrected checks say

For fixed geometry 0, Top-3 gave:

| RSS sigma (dB) | Bias norm (m) | tr(Cov), m² | MSE, m² | RMSE/regular CRLB |
|---:|---:|---:|---:|---:|
| 0.1 | 0.707 | 356.467 | 356.968 | 1.031 |
| 0.5 | 10.011 | 8,595.753 | 8,695.982 | 1.017 |
| 2 | 112.740 | 93,183.164 | 105,893.461 | 0.888 |
| 6 | 258.506 | 315,016.771 | 381,842.199 | 0.562 |

This is consistent with near-local-unbiased behavior at small noise and appreciable
finite-noise bias. It is one geometry, not a proof of an asymptotic law. In
particular, an RMSE/CRLB ratio below one does not by itself demonstrate a bug or
super-efficiency.

At N=50 and zero noise in this 100-scene sample, LHS Top-3 has essentially zero
numerical error, but LHS members have 57.6 m RMSE from a rare bad local solution.
Uniform Top-3 has 212.2 m RMSE. This does **not** certify LHS or Top-3 as universally
better. At N=10, LHS means have 188.8 m noiseless RMSE while several other methods
have essentially zero error on this smaller sample. Rare-tail rankings change;
the bootstrap and full-sample replication matter. P99 uses linear interpolation
and can be much smaller than RMSE when one worst error dominates 100 trials;
always inspect the saved maximum and exceedance rate too.

## Preserved files and provenance

No historical numerical result was overwritten. The old draft sources were copied
to `historical-manuscripts/start_method_comparison.tex` and `Paper1_main.tex`.
The unrelated `Paper1/main.pdf` was moved to
`historical-manuscripts/unrelated_template_main.pdf` and can be restored. Its SHA256
is `7d6f894acad4c04bc594199637706c914dded3ead7ae4335ffd1a024f9797771`.
The three old four-panel charts and stale build artifacts were moved into the
same historical archive. Template source assets remain marked historical and
are not referenced by the active paper.

Every run preserves its generating source state, even though the Git base remains
`0494b53b3b0c854faa5760ae38a1a0d3cf145302`. The final equality-benchmark label and
two additional regression tests were added after the validation snapshots; they
do not alter the Mode-1 solver, observations or numerical results. The snapshots
remain the exact evidence for those runs. No unrelated user changes were committed.

The native Conda lock records Ipopt 3.14.19 and its compiled dependencies. Recreate
it first, then install `requirements-lock.txt`; `environment.yml` uses that pinned
pip layer. The current environment was checked, not independently recreated on a
second machine. The PDF was built using Tectonic 0.17.0 from its
[official release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0),
with the release download SHA256 verified. Manuscript table inputs and generator
hashes are in `paper/validated_results.provenance.json`.

## Still research work, not a code fix

1. The strict published threshold reproduction remains unresolved. Silently
   substituting NMS would change the algorithm and hide this result.
2. The corrected 1000-scene publication runs have **not** been rerun. The current
   100-scene samples validate the implementation and can miss rare failures.
3. Independent geometry/pool replications, a predeclared primary comparison,
   measured-data validation and uncertainty coverage studies are not established
   by these corrections.
4. SDU's nonmonotone behavior is retained and reported, not changed into a different
   best-visited algorithm. Its accuracy benefit remains a research question.
5. No model is declared flawless, globally optimal or universally best. A release
   commit and independent environment recreation remain final publication steps.

Useful entry points: `docs/CORRECTED_PROTOCOL.md`, the three validation directories
beside this file, and `output/pdf/start_method_comparison.pdf`.
