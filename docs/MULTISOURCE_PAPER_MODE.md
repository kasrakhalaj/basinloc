# Mode 2 — multi-source RSS under unknown shadow fading

## Purpose

This mode is a **paper-inspired structural validation** of Yueyan Chu et al.,
“RSS-based Multiple Sources Localization with Unknown Log-normal Shadow Fading”
(arXiv:2110.10435; later IEEE TVT 2022).

It is a separate research question from Mode 1. Mode 1 studies start selection for a
single source with known channel parameters. Mode 2 studies **multiple co-channel
sources**, where every sensor receives the linear-scale sum of all source powers under
log-normal shadow fading, and the shadow-fading standard deviation and source powers
are unknown to the ML refinement.

## Important K-means distinction

The paper does **not** use the ordinary geometric K-means centroid as its final rough
source position. After sparse recovery and K-means grouping, it uses the recovered
sparse coefficients as weights and computes a weighted average inside each cluster:

```text
center_k = sum_{n in cluster k} s_hat[n] * grid[n]
           / sum_{n in cluster k} s_hat[n]
```

That is different from the Mode-1 diagnostic `prescreen_kmeans_mean3`, which uses the
plain arithmetic mean of the 2-D candidate points in each cluster.

## Paper-to-code mapping

- paper multi-source RSS model -> `simulate_scene` / paired-sweep builder `scene_from_latents`
- paper localization dictionary -> `localization_dictionary`
- paper BCS sparse stage -> `sparse_recovery_bcs_fast_rvm` (Ji/Xue/Carin reference semantics)
- simultaneous ARD/EM diagnostic -> `sparse_recovery_bcs_em`
- optional fixed-L1 ablation -> `sparse_recovery_fista`
- adaptive candidate threshold (paper Eq. 23) -> `adaptive_candidate_mask`
- experimental spatial candidate pooling -> `spatial_nms_candidate_mask`
- sparse-power-weighted K-means center (paper Eq. 24) -> `weighted_cluster_centers`
- Fenton-Wilkinson approximate ML -> `fenton_wilkinson_objective`
- SQP-style constrained refinement -> `refine_ml_slsqp`
- source-identity matching between SDU iterations -> `match_centers_to_reference`
- dynamic localization-dictionary update -> `_replace_weak_grid_points`
- SR-ML ablation -> `estimate_multisource(..., iterations=1)`
- SDU -> repeated sparse recovery + ML + dictionary update

## Reproduction guardrails

This is **not an exact numerical reproduction** of the paper because the authors' own
localization code and sparse-stage glue are not available here. The paper adopts BCS
through a fast RVM implementation. BasinLoc's default front end now follows the public
Ji/Xue/Carin `BCS_fast_rvm.m` semantics closely: the reference first-basis
initialization, fixed `sigma2` during sequential basis selection, Tipping--Faul
add/re-estimate/delete updates, the reference stopping rule, and signed active weights
zero-padded back to the full grid.

The simultaneous ARD/BCS-EM solver and the older globally-scaled non-negative FISTA
solver remain explicit diagnostics/ablations rather than the default scientific path.

Most importantly, Eq. (23) is now applied **literally**:

```text
Thr = max(s_hat) - std(s_hat)
```

For MATLAB compatibility, `std(s_hat)` uses sample normalization (`N-1`, NumPy
`ddof=1`). There is no top-K or top-6K rescue. If fewer than K candidates survive, the
scientific pipeline records a `sparse_threshold_failure`. The realization stays in the denominator
through `valid_run_rate` / `sparse_threshold_failure_rate`; it is not silently converted
into a different algorithm.

Because K-means label indices are arbitrary, every SDU iteration also Hungarian-matches
its new cluster centers to the previous ML source positions before reusing the previous
source-power vector. This prevents a source's power from being attached to another
cluster simply because K-means permuted its labels.

## Validation sweeps

`experiments/multisource_paper_validation.py` checks four paper-like trends:

1. larger shadow-fading sigma should worsen localization;
2. more sensors should improve localization;
3. more simultaneous sources should make localization harder;
4. repeated SDU dictionary updates should improve and then eventually saturate; the iteration sweep is kept as separate 2, 4, 6, and 8 dB curves.

It also reports whether SDU improves on the one-pass SR-ML baseline. Trend metrics use
only valid runs, while the summary separately reports the sparse-stage failure rate so
invalid sparse initializations cannot disappear from the study.

## Paired one-factor-at-a-time design

The validation sweeps are paired within each Monte-Carlo trial:

- shadow-sigma values reuse the same sensor/source geometry, source powers, and the
  same standard-normal link-shadow samples; changing sigma only rescales those samples;
- sensor-count values use nested prefixes of one maximum-size sensor realization;
- source-count values use nested prefixes of one maximum-size source/power realization;
- SDU iteration counts reuse the **exact same observations and K-means RNG seed**.

For the iteration sweep, `sparse_kmeans` and one-pass `sr_ml` must therefore have the
same status and, when valid, identical metrics for every iteration-count value within a
trial. The experiment writes these regression invariants as `pairing_checks`.

Before any Monte-Carlo validation, run the focused sparse-stage diagnostic:

```powershell
python experiments/diagnose_multisource_sparse.py
```

It compares fast-RVM, simultaneous BCS-EM, and FISTA on on-grid/off-grid controlled
scenes and reports residual fit, coefficient concentration, the literal Eq. (23)
candidate count, and distances of the strongest grid coefficients to the true sources.
It also evaluates Eq. (23) on an ideal exactly-K-sparse unequal-power vector; this is
important because the threshold itself can retain fewer than K coefficients even when
the sparse vector is otherwise perfect.

Quick end-to-end smoke test:

```powershell
python experiments/multisource_paper_validation.py --quick
```

For diagnosis only, `--sparse-method bcs_em` and `--sparse-method fista` remain
available; the default is `bcs_fast_rvm`. A larger finite run should only be attempted
after the sparse front-end is understood and the quick output shows an acceptable
`sparse_threshold_failure_rate`. Increasing Monte-Carlo count must not be used to hide a
reproduction mismatch.

## Experimental candidate-selection branch

The strict paper path remains the default and is never silently changed.  Because the
Eq. (23) audit shows that the literal full-vector threshold frequently leaves fewer
than `K` candidates, the code also exposes an explicit research-only alternative:

```text
BCS signed posterior
    -> keep physically positive coefficients
    -> rank by sparse weight
    -> spatial non-maximum suppression (one grid-cell radius by default)
    -> keep at most 2K candidate peaks
    -> same K-means + Eq. (24) weighted center + ML + SDU pipeline
```

This mode is selected only with:

```powershell
python experiments/multisource_paper_validation.py --quick --candidate-selection spatial_nms
```

It is **not claimed to reproduce Eq. (23)**.  It is a controlled modification for
testing the hypothesis that BCS contains useful spatial peak information that the
global `max(s)-std(s)` threshold discards.  It also does not fabricate missing peaks:
if fewer than `K` positive spatial peaks exist after BCS, the run remains invalid and
is recorded as `sparse_candidate_failure`.


See `docs/MULTISOURCE_BCS_THRESHOLD_AUDIT.md` for the solver/threshold audit and the paper-level ambiguity found during reproduction.

## September 2026 reporting corrections

Use `ensemble_rrmse`, not `mean_rrmse`, for the square-root-of-mean-squared-error
paper metric. Matching minimizes squared distances. Only accepted finite ML runs
are valid; invalid-likelihood plateaus are failures, and failed ML stops SDU.
Comparisons condition on common successful scene pairs and retain failure rates.
SDU's last-iterate rule is not a monotone-likelihood guarantee. A strict threshold
failure is not evidence that the experimental NMS variant has reproduced the paper.
