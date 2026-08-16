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
- paper BCS sparse stage -> `sparse_recovery_bcs_em`
- optional fixed-L1 ablation -> `sparse_recovery_fista`
- adaptive candidate threshold (paper Eq. 23) -> `adaptive_candidate_mask`
- sparse-power-weighted K-means center (paper Eq. 24) -> `weighted_cluster_centers`
- Fenton-Wilkinson approximate ML -> `fenton_wilkinson_objective`
- SQP-style constrained refinement -> `refine_ml_slsqp`
- source-identity matching between SDU iterations -> `match_centers_to_reference`
- dynamic localization-dictionary update -> `_replace_weak_grid_points`
- SR-ML ablation -> `estimate_multisource(..., iterations=1)`
- SDU -> repeated sparse recovery + ML + dictionary update

## Reproduction guardrails

This is **not an exact numerical reproduction** of the paper. The paper adopts Bayesian
Compressive Sensing through a fast RVM implementation. BasinLoc now uses an auditable
ARD/BCS-EM solver based on the posterior/evidence hyperparameter updates in Ji, Xue &
Carin (2008). That is substantially closer to the paper's sparse-recovery mechanism
than the earlier FISTA substitute, but it is not the same control flow as
`BCS_fast_rvm` and must not be described as an exact port.

The older FISTA solver remains available only as an explicit ablation. It uses one
global scale for the entire dictionary/observation pair; it never normalizes columns
independently under a fixed L1 penalty.

Most importantly, Eq. (23) is now applied **literally**:

```text
Thr = max(s_hat) - std(s_hat)
```

There is no top-K or top-6K rescue. If fewer than K candidates survive, the scientific
pipeline records a `sparse_threshold_failure`. The realization stays in the denominator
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

Quick smoke test:

```powershell
python experiments/multisource_paper_validation.py --quick
```

For diagnosis only, the older globally-scaled FISTA surrogate can be selected with
`--sparse-method fista`; the default `bcs_em` is the paper-oriented path.

A larger finite run should only be attempted after the quick output shows an acceptable
`sparse_threshold_failure_rate`. If the BCS-EM approximation still fails Eq. (23)
frequently, that is a reproduction problem to investigate rather than something to
hide by increasing Monte-Carlo count.
