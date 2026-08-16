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
- relaxed sparse recovery objective (paper Eq. 22) -> `sparse_recovery_fista`
- adaptive candidate threshold (paper Eq. 23) -> `adaptive_candidate_mask`
- sparse-power-weighted K-means center (paper Eq. 24) -> `weighted_cluster_centers`
- Fenton-Wilkinson approximate ML -> `fenton_wilkinson_objective`
- SQP-style constrained refinement with paper-style position/power/shadow boxes -> `refine_ml_slsqp`
- dynamic localization-dictionary update -> `_replace_weak_grid_points`
- SR-ML ablation -> `estimate_multisource(..., iterations=1)`
- SDU -> repeated sparse recovery + ML + dictionary update

## Reproduction guardrail

This is **not an exact reproduction** of the paper. The paper uses Bayesian
Compressive Sensing (BCS) for sparse recovery. BasinLoc intentionally uses a compact
non-negative FISTA solver for the relaxed L1 sparse-recovery objective instead, so the
correct claim is qualitative/structural validation: do the major trend directions
reported in the paper also appear under this implementation?

The candidate threshold follows the paper first. If FISTA returns fewer than enough
points to form the requested number of clusters, a documented strongest-coefficient
fallback is used. This is another reason not to claim numerical reproduction of the
paper's figures.

## Validation sweeps

`experiments/multisource_paper_validation.py` checks four paper-like trends:

1. larger shadow-fading sigma should worsen localization;
2. more sensors should improve localization;
3. more simultaneous sources should make localization harder;
4. repeated SDU dictionary updates should improve and then eventually saturate; the iteration sweep is kept as separate 2, 4, 6, and 8 dB shadow-fading curves rather than averaging those conditions together.

It also reports whether SDU improves on the one-pass SR-ML baseline.

## Paired one-factor-at-a-time design

The validation sweeps are explicitly paired within each Monte-Carlo trial so that a
trend is not confounded with a completely new random scene:

- shadow-sigma values reuse the same sensor/source geometry, source powers, and the
  same standard-normal link-shadow samples; changing sigma only rescales those samples;
- sensor-count values use nested prefixes of one maximum-size sensor realization;
- source-count values use nested prefixes of one maximum-size source/power realization;
- SDU iteration counts reuse the **exact same observations and K-means RNG seed**.

The last rule gives a useful regression invariant: `sparse_kmeans` and one-pass `sr_ml`
must be numerically identical across all iteration-count values within the same trial.
The experiment writes this as `pairing_checks` in the JSON output.

The reported trend-direction flag is intentionally descriptive
(`observed_direction_matches_expected`); a quick one-trial run is a smoke test and is
not treated as statistical confirmation of the paper.

Quick smoke test:

```powershell
python experiments/multisource_paper_validation.py --quick
```

A more useful finite run:

```powershell
python experiments/multisource_paper_validation.py --trials 100
```

The paper uses thousands of Monte-Carlo trials for its published curves, so small runs
are for implementation/trend checking only.
