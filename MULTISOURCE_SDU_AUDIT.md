# Multi-source SDU iteration audit

This audit isolates the iterative SDU loop used for the multi-source reproduction of
Chu et al., *RSS-based Multiple Sources Localization with Unknown Log-normal Shadow
Fading*.

## What was checked

1. **Fig. 9 schedule** — the paper evaluates iteration counts 1, 3, 5, 7, 9, 11,
   13, and 15. The validation script previously stopped at 9. It now matches the
   paper through 15.
2. **Paired prefix determinism** — one long trajectory is used per fixed observed
   scene. The same-process repeatability check is exact for sigma = 2, 4, 6, 8 dB.
3. **Survivor bias** — summaries are reported both over all currently valid trials
   and over a fixed cohort that remains valid through the maximum iteration.
4. **Dictionary-update survival** — after Eq. (27)-style replacement, the diagnostic
   records how many newly injected ML positions are selected by the experimental
   spatial-NMS candidate stage in the next iteration.
5. **ML parameter boxes** — the paper's printed Eq. (12) explicitly constrains only
   source coordinates to the ROI. The Python reproduction additionally bounds source
   powers and shadow sigma to the paper's simulation-generation ranges. Those bounds
   remain the default for backward-compatible numerical stability, but the audit
   reports how often they are active. An explicit `positive_only` ablation removes
   those generation boxes while retaining the physical domain `P>0, sigma>0`.

## Preliminary 10-trial result (quick solver caps, I <= 9)

Fixed-complete-cohort mean RRMSE:

| sigma (dB) | I=1 | I=3 | I=5 | I=7 | I=9 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.1014 | 0.0148 | 0.0184 | 0.0366 | 0.0151 |
| 4 | 0.0761 | 0.0578 | 0.0448 | 0.0536 | 0.0536 |
| 6 | 0.1600 | 0.0725 | 0.0437 | 0.0832 | 0.0725 |
| 8 | 0.1853 | 0.1239 | 0.1190 | 0.0764 | 0.1047 |

This small audit already shows the same broad mechanism described by Fig. 9: most of
the gain occurs in the first several dictionary updates, while later iterations can
fluctuate. It is **not** a numerical reproduction of the paper because the paper
averages 5000 random trials and the current candidate selector is the explicitly
experimental spatial-NMS replacement for the problematic Eq. (23).

A useful additional observation is that the median fraction of newly injected grid
locations surviving spatial-NMS often drops to zero in later iterations. This is not
proof of a code bug; it is a known interaction between the experimental candidate
selector and the paper's SDU mechanism and should be monitored rather than hidden.

## Why the core SDU algorithm was not silently changed

Several tempting changes were tested during the audit, including removing the
power/sigma simulation-range boxes and forcing stronger retention of injected points.
They did not improve all shadow-fading regimes consistently. Therefore the scientific
path is left unchanged. The patch adds observability and corrects the Fig. 9 sweep,
rather than choosing a favorable heuristic after looking at ground truth.

## Full BCS caps and ML-bound ablation

The fast diagnostic BCS cap of 80 basis actions is **not** suitable for final
scientific curves. In the 10-trial quick audit many sparse solves terminated exactly
at 80, while the same paired scenes under the reference cap required substantially
more actions (up to several hundred). Therefore paper-facing runs should use
`--full-solver-caps`.

The paper-fidelity ML-domain question is kept as an ablation rather than silently
changing the default. The two modes are:

* `generation_box` (default): ROI coordinates plus `P in [2000,4000]` mW and
  `sigma in [2,12]` dB, preserving the historical reproduction.
* `positive_only`: ROI coordinates plus only the physical positivity requirements
  `P>0` and `sigma>0`. The F-W objective now converts extreme overflow probes from
  SLSQP into a large finite penalty instead of aborting the experiment.

Use paired seeds and compare both modes; do not select one merely because it happens
to produce a lower ground-truth error on a small sample.

## Run

```powershell
python -m pytest -q
python experiments/diagnose_multisource_sdu.py --trials 10 --max-iterations 15 --full-solver-caps

# Explicit ML-domain ablation on the same seeds:
python experiments/diagnose_multisource_sdu.py --trials 10 --max-iterations 15 --full-solver-caps --ml-bounds-mode positive_only --out results/multisource_sdu_audit_positive_only.json
```

For a fast first check:

```powershell
python experiments/diagnose_multisource_sdu.py --trials 5 --max-iterations 15
```

Only after the audit is satisfactory should the broader experimental validation be
scaled up, for example:

```powershell
python experiments/multisource_paper_validation.py --trials 30 --candidate-selection spatial_nms
```

`spatial_nms` remains an experimental method; strict `paper_eq23` is still available
and should remain separately reported.
