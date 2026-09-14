# Execution and reconstruction - 14 September 2026

## Completed experimental workload

| Study | Seed | Paired scenes | Settings | Scene/settings |
| --- | ---: | ---: | ---: | ---: |
| Budget | 7130901 | 100 | 4 | 400 |
| Approximation | 7130902 | 200 | 4 | 800 |
| Controlled geometry/power | 7130903 | 100 | 8 | 800 |
| Sensitivity rerun | 6700911 | 100 | 9 | 900 |
| Independent confirmation | 7130904 | 1000 | 1 | 1000 |

Total: 3,900 new scene/settings, with four reported policies per setting (SDU
last/best share a trajectory). Settings in a study are paired, not independent
replications. The separate original 1,000-scene validation was reanalyzed. Four
two-scene smoke studies used different seeds and are excluded from paper data.

The local protocol freeze was recorded at 2026-09-13T17:32:18.521846+00:00.
Confirmation metadata records start time 2026-09-13T17:50:34.404540+00:00. This is
a local predeclaration record, not an externally registered protocol.

## Checks completed

- Independent per-study verification: objective reconstruction, feasible returns,
  evaluation caps, counts, trace selection, squared-error matching, summary/raw
  agreement and source hashes. All six reported full studies pass.
- Independent design verification: all 3,000 new budget/approximation/controlled/
  confirmation scene/settings checked against latent scene geometry and separate
  DGP formulas. Maximum relative observation difference: 1.43e-14.
- Replay: all 513 completed scene/settings in the interrupted sensitivity run
  agree with the rerun, excluding timing only (rtol 1e-9, atol 1e-7).
- Full test suite: 111 passed in 6.60 seconds on 14 September 2026.
- Dependency consistency: `python -m pip check` reports no broken requirements.
- Manuscript: compiled with Tectonic; eight pages rendered and visually checked.
  The build has no overfull/underfull layout warnings. Fontconfig emits a default
  configuration warning, but TeX fonts render correctly in the reviewed pages.
- Packaging checks ZIP integrity and records SHA-256 hashes. These checks do not
  prove absence of all software errors or independent scientific reproducibility.

## Environment and source identity

Runs used `C:/Users/kasra/miniconda3/envs/basinloc/python.exe` on Windows with the
environment and its `Library/bin` on PATH. OMP, MKL, OpenBLAS and NumExpr native
thread counts were set to one. Full versions and executable/platform details are
in each study's metadata. `environment-win64.lock.txt` and `requirements-lock.txt`
are included in executed source snapshots.

Base commit: `9c5144ebe1478e9a6217424b78f414eefd7b906f`. Execution used an uncommitted
checkout: the base commit alone does not reproduce this study. Use the archived
source snapshots and recorded hashes. No new commit or push was performed.

## Restore archived inputs into a fresh checkout

Extract each ZIP into a new directory at the following repository-relative path.
Do not overwrite an existing run; inspect it first. The archives contain paths
relative to the run directory, not an enclosing folder.

| ZIP in this folder | Destination |
| --- | --- |
| original_validation.zip | results/refinements_2026-09-07/validation_b5000 |
| sensitivity_interrupted.zip | results/refinements_2026-09-07/exploratory_b5000 |
| budget.zip | results/followup_2026-09-13/budget |
| approximation.zip | results/followup_2026-09-13/approximation |
| controlled.zip | results/followup_2026-09-13/controlled |
| sensitivity_rerun.zip | results/followup_2026-09-13/sensitivity_rerun |
| confirmation.zip | results/followup_2026-09-13/confirmation |
| diagnosis.zip | results/followup_2026-09-13/diagnosis |
| confirmation_diagnosis.zip | results/followup_2026-09-13/confirmation_diagnosis |

The interrupted archive is deliberately incomplete and is only an input to the
overlap check, not a complete study. To rebuild the report after restoring inputs:

```powershell
conda activate basinloc
python experiments/verify_followup_design.py
python paper/generate_followup.py
```

The generator verifies recorded input hashes. Compile `start_method_comparison.tex`
from `paper/` using a TeX installation (the local build used Tectonic). Preserve
historical PDFs. To repeat estimation rather than just rebuild reports, use the
frozen protocols and executed source snapshots with new output directories;
machine-dependent runtimes are not expected to match. Do not re-freeze the protocol.
