# Maintenance and verification audit, 2–3 October 2026

This work hardens verification and organizes the repository. It does not rerun a
new publication Monte Carlo experiment, change the fitted model or establish field
performance. The directory date records when the work began.

## Completed gates, in order

1. Preserved 22,602 workspace files, including ignored outputs and the uncommitted
   September 27 extension. Restored every file and checked its SHA256. Also verified
   a complete Git bundle. Local recovery: `E:/basinloc-archives/checkpoint-2026-10-02/`.
2. Established the baseline: 120 tests passed. Hardened verification, packaging and
   reporting gates; corrupt-data tests run the confidence-interval gate under
   `python -O`. Reverified all six completed budgeted study groups below, preserving
   original verification files. Regenerated numerical tables and the budget figure
   byte-for-byte unchanged. Statistical recalculation shares reporting helpers;
   an independent vectorized bootstrap test checks arithmetic, not every possible
   statistical modeling assumption.
3. Documented absolute-magnitude SDU deletion, its support threshold/fallback,
   nuisance warm starts, synthetic-only scope and nonsmooth distance floor. Added
   three convention tests. Recomputed the primary floor sensitivity: 19.9673023855 m
   overall, 20.3500293604 m excluding scene 789 post hoc. Neither changes the declared
   primary result. Compiled and visually reviewed the eight-page current PDF.
4. Rewrote README terminology and quick start. The two-scene quick start verifies
   eight method records; it is a smoke check, not performance evidence.
5. Archived 1,457 historical correction files and 117 legacy/build files with
   per-file SHA256 manifests. Tested full restoration before retiring loose copies.
   Renamed three root PDFs into `papers/` with byte-for-byte checks. No Git history
   was rewritten and no release assets were uploaded. See `archives/README.md`.
6. Extracted five implementation modules while retaining `src.multisource` imports.
   All 33 extracted function/class ASTs were identical before and after extraction.
   Eight pre/post policy traces matched exactly excluding timings: two fixed scenes
   times single, pool restart, SDU and coverage/fallback. This is a regression check,
   not a fresh performance study. `refactor-baseline.zip` preserves the reference
   traces and comparison script. Snapshot collection now includes nested modules.
   Final suite at this gate: **137 tests passed**.

## Saved studies reverified under optimized Python

| Report prefix | Scene/settings | Original input directory |
|---|---:|---|
| original_validation | 1,000 | `results/refinements_2026-09-07/validation_b5000` |
| confirmation | 1,000 | `results/followup_2026-09-13/confirmation` |
| budget | 400 | `results/followup_2026-09-13/budget` |
| approximation | 800 | `results/followup_2026-09-13/approximation` |
| controlled | 800 | `results/followup_2026-09-13/controlled` |
| sensitivity_rerun | 900 | `results/followup_2026-09-13/sensitivity_rerun` |

The 4,900 scene/settings contain 19,600 method records. Reports reconstruct last
and incumbent selection, independently recompute likelihood moments and assignment
errors, reconstruct row fields, recalculate summaries/paired intervals and hash
raw inputs. Maximum objective discrepancy across groups was below 6e-13.
The design report additionally checks 513 overlapping replay scene/settings and
3,000 follow-up scene/settings using independent DGP formulas and paired geometry.

Use the separate reports when regenerating tables:

```powershell
python -O paper/generate_followup.py --verification-dir audits/2026-10-02
```

New report supplements remain here; frozen September audit records are not replaced.
`implementation.zip` and its manifest preserve the final source, tests, manuscript
and environment lock files (73 files); `implementation_provenance.json` records
installed packages, execution environment and the still-uncommitted Git state.
Restored historical study sources are evidence of execution, not current live code.
The model retains the nonsmooth floor; reported near-floor flags are diagnostics,
not smooth optimality certificates. Measured aggregate-RSS validation and final
journal-source verification remain future research work. No new scientific claim
is implied by fewer files, more tests, or a successful compilation.
