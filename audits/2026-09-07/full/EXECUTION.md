# Full execution record

The pre-run protocol is `docs/FULL_RUN_PROTOCOL_2026-09-07.md`.
All outputs use fresh folders under `results/full_2026-09-07`.
No historical result folders were overwritten. No solver core or tolerance was
changed during these runs. Exact source snapshots accompany individual runs.

## Commands (activate the locked Conda environment first)

```powershell
conda activate basinloc
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python experiments/large_scale_sampling_study.py --scenes 1000 --candidates 50 --survivors 30 --workers 6 --out-dir results/full_2026-09-07/mode1_n50
python experiments/large_scale_sampling_study.py --scenes 1000 --candidates 10 --survivors 10 --workers 3 --out-dir results/full_2026-09-07/mode1_n10
python experiments/multisource_resolution.py --scenes 1000 --workers 4 --out-dir results/full_2026-09-07/multisource_resolution
python experiments/multisource_resolution.py --scenes 100 --workers 2 --bounds positive_only --out-dir results/full_2026-09-07/multisource_positive_only
```

For each ID 0, 1, 2, separately:

```powershell
python experiments/fixed_geometry_diagnostics.py --scenes 0 --trials 300 --candidates 50 --out-dir results/full_2026-09-07/fixed_g0_unbounded
python experiments/fixed_geometry_diagnostics.py --scenes 0 --trials 300 --candidates 50 --bounded --out-dir results/full_2026-09-07/fixed_g0_bounded
```

The actual fixed-geometry launches called the same `run` function serially for
unbounded then bounded within each of three simultaneous processes. Native
thread caps were one. Concurrent worker timings are not isolated latency.

In addition, the existing complete (non-quick) multi-source sweep matrix was run
with its default **30 trials per setting**, as a secondary diagnostic, not the
fresh 1000-scene primary comparison:

```powershell
python experiments/multisource_paper_validation.py --out-dir results/full_2026-09-07/multisource_sweeps_strict
python experiments/multisource_paper_validation.py --candidate-selection spatial_nms --out-dir results/full_2026-09-07/multisource_sweeps_nms
```

These are not the published 5000 trials per setting. The ideal threshold audit
uses 100,000 draws for each K, paired across grid sizes (300,000 unique vectors,
600,000 vector/grid checks). Repeated summaries of one trajectory are not
independent observations or extra solves.

## Validation and report generation

```powershell
python -m pytest -q
python -m pip check
python audits/2026-09-07/full/verify_full.py
python paper/generate_results.py --run-dir results/full_2026-09-07/mode1_n50
python paper/generate_full_diagnostics.py
```

The incomplete `resolution_smoke` attempt is excluded: native SLSQP crashed
without the activated Conda DLL path. Its activated retry completed. The full
test suite subsequently passed 99 tests and package dependency checking passed.
No source observations from either smoke check enter the main experiment.

The two legacy sweep jobs had already loaded their code before the final export
corrections. Their original JSON preserves its historical NaN missing-value tokens;
verification emits an explicitly named `.strict.json` companion with nulls.
Future runner exports use strict JSON directly. This serialization-only correction
does not change estimators, generated scenes, or numerical results. Undefined
trend-direction flags are also normalized from false to null in the companion:
missing evidence is not a negative trend finding.
