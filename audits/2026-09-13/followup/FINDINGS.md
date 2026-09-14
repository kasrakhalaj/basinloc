# Verified follow-up findings - 14 September 2026

## What the evidence supports

1. **The primary result replicates.** At the same 5,000-call allocation and
   seven-attempt limit, pool multistart has 19.97 m lower conditional RMSE than
   best-so-far dictionary updating on 922 common-successful fresh scenes
   (paired bootstrap 95% CI 4.23 to 37.23 m). Both return no estimate on 78/1,000
   scenes. Their conditional RMSEs are 154.34 and 174.31 m. The original independent
   1,000-scene sample gave a 20.61 m difference (3.18 to 39.50 m) and 6.8% no output.
   The samples are reported separately, not pooled. Restarting uses more actual
   likelihood calls: approximately 2,436 versus 1,758 per fresh scene on average.
   This is not equal realized cost or a universal method ranking.
2. **Producing an estimate is not localization reliability.** All eight controlled
   separation/power/coverage cells are reported. With sensors restricted to the
   lower-left 500 m square, the restart baseline returns all 100 estimates in each
   cell, yet 95-97% exceed 500 m error; conditional RMSE is 798-863 m. With wide
   coverage, the corresponding RMSE range is 71-294 m and failure-or-error-over-500 m
   is 2-12%. Power-ratio changes also change received-power conditions; this is not
   a fixed-SNR intervention. All methods and paired effects remain in the archive.
3. **A diagnostic association replicates, but its cause is unresolved.** Cutoffs for
   the scaled full surrogate FIM condition number were fixed from the old sample.
   Fresh initial-candidate failure rates across those bins are 0/263, 4/264, 15/237,
   and 59/236. The highest-minus-lowest difference is 25.0 percentage points
   (bootstrap 95% CI 19.6 to 30.5). Large condition numbers do not alone establish
   weak identifiability: failed scenes also have much larger maximum eigenvalues.
   Scaling matters, and this diagnostic uses truth offline; it is not deployable.
4. **The primary estimator is strongly affected by bounds.** Among fresh returned
   restart estimates, 77.9% touch at least one power bound and 13.8% a position
   bound. Generation-range power bounds supply strong side information. These
   findings do not establish unconstrained statistical efficiency or a formal
   inequality-constrained CRLB. An offline feasible-truth objective witness shows
   that 3.3% of returned restart estimates cannot be global minima of the fitted
   objective; the remaining estimates are not thereby certified global.
5. **The smaller experiments do not establish a universal winner.** At 1,500-6,000
   calls the 100-scene budget sample numerically favors SDU best, but paired CIs
   include zero. A seven-attempt cap remains even when allocation increases. All
   nine sensitivity settings and their pointwise intervals are retained. At 8 dB,
   sum-generated observations yield lower conditional error than surrogate data
   but six percentage points more no output for both main policies. This changes
   initialization as well as fitting and is not pure approximation bias.

## Scientific value and remaining limits

The contribution is a reproducible, independently replicated empirical comparison
and a controlled reliability study, not a newly invented solver or a claim that
K-means/dictionary updating must help. Keeping negative, reversed and uncertain
results is essential. These findings are stronger than narrative selected from
one run, but do not by themselves establish publication novelty or acceptance.

Evidence remains synthetic aggregate co-channel RSS with known source count and
path-loss exponent. There is no measured-data validation, independent authors'
implementation reproduction, global-optimality proof, or established explanation
of the sparse-stage failure mechanism. The final Chu journal equations remain
unverified; the threshold observation is limited to the stated preprint reading.
Ordinary per-transmitter LoRa/BLE packet RSS is not automatically compatible with
this aggregate observation model. Historical single-source results remain separate.

## Where to inspect the evidence

- `confirmation/paired.json` and `confirmation/summary.csv`: primary replication.
- `identifiability_replication.json`: frozen-cutoff comparison and FIM spectra.
- `cross_condition_effects.json`: all paired DGP and controlled-factor contrasts.
- `design_verification.json`: independent DGP checks, boundary counts, optimization
  witnesses, and replay of all 513 completed interrupted scene/settings.
- Study ZIPs: observations, estimates, starts, per-attempt traces, configs, source
  snapshots and environment versions, including failures.
- `report_inputs.json` and `manifest.json`: input and artifact SHA-256 hashes.

Read `EXECUTION.md` for reconstruction instructions. The final focused PDF is
`output/pdf/multisource_reliability_2026-09-13.pdf` at the repository root.
