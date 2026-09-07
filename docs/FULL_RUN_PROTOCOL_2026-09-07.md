# Full-run protocol fixed before this run

This is a transparent computational replication and a separate hypothesis test
of a modified multi-source candidate rule. It is not a registered trial, and
the original Mode-1 seeds have already been examined in earlier experiments.
No parameter will be selected by the best observed test-set localization error.

## Mode 1 full replication

- 1,000 scenes, original base seed 84200, six anchors, 5 km square ROI.
- Noise 0, 2, 4, 6, 8, 10 dB; paired scenes and noise vectors.
- N=50/survivors=30 and N=10/survivors=10; all 15 existing methods.
- Exact Hessian, existing solver tolerances and declared fallbacks unchanged.
- Expected actual local solves: 762,000 + 282,000 = 1,044,000.
- Primary interpretation: paired LHS members minus LHS Top-3 RMSE and failure/tail
  behavior; six noise conditions are reported together, not cherry-picked.
- The existing paired bootstrap intervals are pointwise, not simultaneous.
  No superiority/equivalence claim follows from a rounded zero difference.

## Fixed-geometry low-noise analysis

- Preselected IDs 0, 1 and 2; 300 independent noise realizations at each of
  0.1, 0.5, 2 and 6 dB; N=50 fixed candidates.
- Run both unbounded and ROI-bounded versions with matching noise and starts.
- Report bias vector/norm, covariance trace, MSE decomposition and boundary/failure
  rates separately per geometry. No truth-based initialization or geometry pooling.
- Expected solves: 381,600 across both versions.

## Multi-source scientific resolution

1. Derive the exact retention condition for the literal max-minus-standard-
   deviation rule on an ideal K-sparse nonnegative vector, and verify it directly.
   This separates a structural limitation from sparse-solver quality.
2. Audit ideal power vectors at N=121 and 441, K=2,3,6, on 100,000 independently
   generated draws per setting. Report binomial confidence intervals.
3. On 1,000 fresh paired scenes, base seed 2650907, M=90, N=441, K=3,
   alpha=2.5, sigma=4 dB, compare three fixed candidate policies:
   literal Eq.23; positive top-2K (NMS radius zero); positive spatial NMS
   (2K pool, one nominal grid-cell radius). No hyperparameter search.
4. Retain all seven SDU iterations where valid. Compare SR-ML (iteration one),
   last iterate, and an explicitly labeled best-accepted-likelihood incumbent.
   The incumbent may survive a later failure; report that fact and the failed
   path separately. Nonincreasing incumbent objective is algebraic bookkeeping,
   not a localization-error guarantee or the original paper algorithm.
5. Primary modified-method comparison: spatial NMS vs top-2K SR-ML on common
   successful scenes, paired RMSE difference with a scene-bootstrap interval,
   accompanied by unconditional failure rates. For missing outputs report a
   separately labeled worst-ROI-distance risk score, never call it actual RMSE.
6. Treat generation-box bounds as an implementation choice. A separately labeled
   positive-only sensitivity check will use the first 100 fresh scenes. Do not
   infer the authors' unpublished implementation from these tests.

## Execution and provenance

Runs use new directories under results/full_2026-09-07 and save exact source
snapshots, hashes, seeds and raw traces. Existing results remain untouched.
Native math libraries use one thread per worker (recorded in metadata); multiple
worker processes are used. Simultaneous jobs make runtime a throughput diagnostic,
not an isolated latency comparison. The full experiment is not field validation.
