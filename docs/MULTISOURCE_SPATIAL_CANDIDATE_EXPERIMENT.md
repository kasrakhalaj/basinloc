# Experimental spatial candidate selection for Mode 2

## Why this exists

The strict reproduction keeps the paper's Eq. (23) unchanged:

```text
Thr = max(s_hat) - std(s_hat)
```

The threshold audit showed that the literal full-vector rule often retains fewer than
`K` candidates even when the BCS posterior contains source-near spatial peaks.  The
strict path therefore remains the default and records those realizations as failures.

This document describes a **separate experimental variant**.  It is not claimed to be
part of Chu et al.'s published algorithm.

## Experimental rule

`candidate_selection="spatial_nms"` performs:

1. reference-style signed BCS recovery;
2. candidate scoring with only positive coefficients (source power is physical and
   non-negative);
3. descending ranking by sparse weight;
4. greedy spatial non-maximum suppression using one nominal grid-cell radius;
5. retention of at most `2K` candidates;
6. the same K-means, sparse-weighted center, Fenton-Wilkinson ML, and SDU stages as the
   strict path.

No missing peak is fabricated.  If fewer than `K` positive spatial peaks exist, the
run is recorded as `sparse_candidate_failure`.

The NMS spacing is based on the nominal square-grid spacing, not the minimum unique
coordinate difference, so SDU insertion of continuous ML positions does not collapse
its radius on later iterations.

## Current smoke evidence

On the fixed 20-trial reference-BCS diagnostic (`M=90, N=441, K=3, sigma=4 dB`):

- strict Eq. (23): `0/20` trials retained at least `K` candidates;
- experimental spatial NMS: `20/20` trials retained at least `K` candidates;
- median BCS active count: `10.5`;
- median BCS residual ratio: about `0.0282`.

On the one-trial-per-setting end-to-end quick sweep:

- total method records: `105`;
- successful records: `96`;
- remaining spatial-candidate failures: `9`;
- all iteration-sweep baseline pairing checks remained invariant.

The nine failures are not caused by the NMS radius in the observed quick sweep.  In
those low-sensor scenes, BCS itself recovered fewer than `K` positive coefficients
(e.g. one positive coefficient at `M=60`, two at `M=80/100` for that paired scene).
The experimental selector intentionally exposes those cases instead of filling them
with arbitrary grid points.

The one-trial quick sweep is only a smoke test.  Its trend directions must not be
reported as statistical evidence.  Larger paired Monte-Carlo runs are required before
judging whether this candidate rule improves the final SDU estimator consistently.

## Commands

Strict reproduction:

```powershell
python experiments/multisource_paper_validation.py --quick
```

Experimental candidate selection:

```powershell
python experiments/multisource_paper_validation.py --quick --candidate-selection spatial_nms
```

Focused sparse diagnostic (reports both strict Eq.23 and spatial-NMS candidate counts):

```powershell
python experiments/diagnose_multisource_sparse.py
```
