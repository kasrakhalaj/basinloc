# Global-start study V4 — clustering as a diversity add-on

## Why V4 exists

The full V3 study changed the scientific conclusion. Objective-aware prescreening was
clearly useful under limited local-solve budgets, but spatial K-means did not beat the
simpler `top_profiled_cost` policy. Therefore V4 does **not** tune K blindly and does
not claim that clustering is already useful.

V4 tests a narrower hypothesis:

1. In Mode 2 the IPOPT decision state is `(x, y, P0, beta)`, while the old K-means sees
   only `(x, y)`.
2. Clustering should not throw away the two strongest top-cost starts. It should be
   tested as a *diversity add-on* for the third solve.

This gives two clean ablations:

- `xy_kmeans_best_member` vs `theta_kmeans_best_member` asks whether full profiled
  decision-state clustering is more meaningful than position-only clustering.
- `top_profiled_cost` vs `top2_theta_diverse` at budget 3 asks whether clustering adds
  anything **after the exact same top two starts are preserved**.

## Decision-space features

For Mode 2, every surviving candidate position is conditionally profiled to obtain
`(P0_hat, beta_hat)`. The clustering vector is

`[x_scaled, y_scaled, P0_scaled, beta_scaled]`.

Position is scaled by the map box and nuisance coordinates by their configured physical
bounds. This prevents metres from numerically dominating dBm or beta.

The current `CandidateSet` stores screening costs but not the profiled nuisance values,
so V4 re-profiles the 30 survivors. This overhead is recorded as
`cacheable_extra_profile_calls`; a production implementation could cache the values
already computed during prescreening.

## Strategies

- `top_profiled_cost`: the V3 winner/baseline; lowest-cost survivors in order.
- `xy_kmeans_best_member`: one best-cost member per 2-D spatial cluster.
- `theta_kmeans_best_member`: one best-cost member per scaled full decision-state cluster.
- `top2_xy_diverse`: top-1 and top-2 unchanged; third start comes from an unrepresented
  spatial cluster if possible.
- `top2_theta_diverse`: top-1 and top-2 unchanged; third start comes from an unrepresented
  full decision-state cluster if possible.

The last strategy is the primary V4 test. Budgets 1 and 2 are deliberately identical to
Top-Cost, so any budget-3 difference is attributable to the diversity choice for start 3.

## Benchmark protocol

V4 reuses `experiments/global_start_v3_results.json` as a fixed development benchmark:

- identical geometry, target, noise and candidate seeds;
- identical 50-candidate / 30-survivor design;
- V3's strong empirical best-known objective is kept as the reference;
- the expensive 30-solve V3 reference probe is not repeated.

If a V4 strategy beats V3's best-known objective, the event is flagged and that dataset's
reference should be strengthened.

This benchmark is **development**, not final confirmation: V4 was motivated by V3
results. Any apparent win must later be confirmed on fresh geometry/noise seeds.

## Run order

First, Mode 2 quick benchmark:

```powershell
python experiments/global_start_study_v4.py --quick
```

If the output is sane, full Mode 2 benchmark:

```powershell
python experiments/global_start_study_v4.py
```

Optional Mode 1 control:

```powershell
python experiments/global_start_study_v4.py --both-modes
```

Do not start K/hyperparameter tuning unless `top2_theta_diverse` gives a reproducible
budget-3 rescue advantage over the ordinary third Top-Cost start.

## Primary endpoint

The most interpretable V4 endpoint is conditional rescue:

> Among datasets where the first two Top-Cost starts miss the V3 best-known basin, what
> fraction are rescued by the third start?

Compare:

- Top-Cost third start;
- XY-cluster-diverse third start;
- full-theta-cluster-diverse third start.

This removes the old ambiguity where clustering replaced good starts and then got blamed
for the loss.

## ML status

V3 already exports leakage-conscious pre-solver features. Do **not** move to deep
learning yet. The existing failure class is small, especially at budget 3. First establish
whether a deterministic full-state diversity policy has a repeatable signal. If it does,
a later model can predict when to spend the extra diverse solve or which diversity policy
to choose, using held-out geometries.
