"""Package verified study outputs and generate a descriptive research report."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'src/multisource.py').is_file())
SOURCE = ROOT / 'results/coverage_fallback_2026-09-27'
AUDIT = ROOT / 'audits/2026-09-27/coverage_fallback'
METHODS = ['multistart', 'coverage_only', 'fallback_only', 'coverage_fallback']
LABELS = ['Original pool starts', 'Broader starts', 'Fallback only', 'Broader + fallback']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(summary):
    lines = ['| Method | Returned | No output or >500 m | Output RMSE (m) | Median (m) | p99 (m) | Mean objective calls | Mean runtime (s) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        bad = s['n'] - s['returned'] + s['returned_over500']
        lines.append(f"| `{s['method']}` | {s['returned']}/{s['n']} | {bad}/{s['n']} ({100*s['failed_or_over500_rate']:.1f}%) | {s['conditional_rmse_m']:.2f} | {s['median_m']:.2f} | {s['p99_m']:.2f} | {s['mean_objective_evaluations']:.1f} | {s['mean_runtime_s']:.3f} |")
    return '\n'.join(lines)


def main():
    for phase in ('development', 'confirmation'):
        folder = SOURCE / phase
        verification = read(folder / 'verification.json')
        assert verification['status'] == 'verified'
        for name, digest in verification['input_sha256'].items():
            assert sha256((folder / name).read_bytes()).hexdigest() == digest, name
    dev = read(SOURCE / 'development/summary.json')
    summary = read(SOURCE / 'confirmation/summary.json')
    effects = read(SOURCE / 'confirmation/paired.json')
    stats = {s['method']: s for s in summary}
    rows = [r for path in sorted((SOURCE / 'confirmation').glob('scene_*.json'))
            for r in read(path)['rows']]
    indexed = {(r['scene_id'], r['method']): r for r in rows}
    common_ids = [i for i in range(500) if indexed[i, 'multistart']['valid']
                  and indexed[i, 'coverage_fallback']['valid']]
    common_errors = {m: np.array([indexed[i, m]['rmse_m'] for i in common_ids])
                     for m in ('multistart', 'coverage_fallback')}
    common_rmse = {m: float(np.sqrt(np.mean(e**2))) for m,e in common_errors.items()}
    primary = next(e for e in effects if e['primary'])
    rate = primary['failed_or_over500']
    rmse = primary['common_output_rmse']
    combined = stats['coverage_fallback']
    original = stats['multistart']

    # Descriptive paired outcomes, not extra tuned estimators or hypothesis tests.
    outcomes = {}
    for m in METHODS[1:]:
        pairs = [(indexed[i,m], indexed[i,'multistart']) for i in range(500)]
        common = [(a,b) for a,b in pairs if a['valid'] and b['valid']]
        bad = lambda r: not r['valid'] or r['large_error']
        outcomes[m] = dict(
            rescued_bad_outcomes=sum(bad(b) and not bad(a) for a,b in pairs),
            introduced_bad_outcomes=sum(bad(a) and not bad(b) for a,b in pairs),
            common_output_scenes=len(common),
            error_better_by_over_1m=sum(a['rmse_m'] < b['rmse_m'] - 1 for a,b in common),
            error_worse_by_over_1m=sum(a['rmse_m'] > b['rmse_m'] + 1 for a,b in common))

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.1,1]})
    missing = [100*(s['n']-s['returned'])/s['n'] for s in summary]
    large = [100*s['returned_over500']/s['n'] for s in summary]
    x = np.arange(4)
    axes[0].bar(x, missing, color='#738191', label='No estimate')
    axes[0].bar(x, large, bottom=missing, color='#d66a4b', label='Returned error >500 m')
    for i,(a,b,s) in enumerate(zip(missing,large,summary)):
        axes[0].text(i,a+b+.3,f'{a+b:.1f}%',ha='center',fontweight='bold')
    axes[0].set_xticks(x,['Original\npool starts','Broader\nstarts','Fallback\nonly','Broader +\nfallback'])
    axes[0].set_ylabel('Share of all 500 scenes (%)')
    axes[0].set_ylim(0,max(np.array(missing)+large)+5)
    axes[0].set_title('Missing or severely inaccurate estimates')
    axes[0].legend(loc='upper right',fontsize=9,frameon=False)
    for m,label,color in [('multistart','Original pool starts','#738191'),
                          ('coverage_fallback','Broader + fallback','#167e80')]:
        e = np.sort(common_errors[m])
        axes[1].step(e,np.arange(1,len(e)+1)/len(e),where='post',label=label,color=color,linewidth=2)
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Matched scene position error (m; logarithmic scale)')
    axes[1].set_ylabel('Fraction of shared-output scenes')
    axes[1].set_title(f'Accuracy where both returned ({len(common_ids)} scenes)')
    axes[1].legend(loc='lower right',fontsize=9,frameon=False)
    axes[1].grid(alpha=.15)
    fig.suptitle('BasinLoc: fixed variants on 500 fresh simulated scenes',fontsize=16,fontweight='bold')
    fig.text(.5,.02,'Same 5,000-evaluation ceiling and seven attempts. Best accepted likelihood retained; truth used only for evaluation.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.055,1,.94])
    image = ROOT / 'output/coverage_fallback_2026-09-27.png'
    fig.savefig(image,dpi=170,facecolor='white')
    plt.close(fig)

    effect_lines = ['| Variant minus original | Missing or >500 m difference, percentage points (95% CI) | Common-output RMSE difference, m (95% CI) |',
                    '|---|---:|---:|']
    for e in effects:
        a = e['failed_or_over500']; b = e['common_output_rmse']
        effect_lines.append(f"| `{e['comparison'].split(' minus ')[0]}` | {100*a['difference']:.2f} [{100*a['ci_low']:.2f}, {100*a['ci_high']:.2f}] | {b['delta_rmse_m']:.2f} [{b['ci_low_m']:.2f}, {b['ci_high_m']:.2f}] |")
    c = outcomes['coverage_fallback']
    text = f'''# Coverage and candidate-failure fallback: results, 2026-09-27

The combined experimental variant returned {combined['returned']}/500 estimates versus
{original['returned']}/500 for the unchanged pool-restart baseline. Missing estimates or
position errors above 500 m occurred in {100*combined['failed_or_over500_rate']:.1f}% versus
{100*original['failed_or_over500_rate']:.1f}% of scenes. The prespecified paired difference
was {100*rate['difference']:.2f} percentage points (95% paired bootstrap CI
[{100*rate['ci_low']:.2f}, {100*rate['ci_high']:.2f}]).

On the same {len(common_ids)} scenes where both returned an estimate, RMSE was
{common_rmse['coverage_fallback']:.2f} m versus {common_rmse['multistart']:.2f} m;
difference {rmse['delta_rmse_m']:.2f} m (95% CI [{rmse['ci_low_m']:.2f}, {rmse['ci_high_m']:.2f}]).
These results concern the tested simulation distribution, not measured network data.

## What was implemented

- `coverage_only`: retain the initial sparse cluster start; replace restart slots
  2, 4 and 6 (zero-based) with joint Latin-hypercube starts across the full ROI.
- `fallback_only`: retain the original schedule when sparse initialization succeeds;
  attempt seven global starts when candidate construction fails.
- `coverage_fallback`: combine both modifications. The fallback is explicitly logged.
- Every variant returns its lowest-objective completed accepted solve. Rejected or
  budget-interrupted solves cannot erase that incumbent. Best likelihood does not
  guarantee the most accurate position, since the true location is unavailable.

The variants remain opt-in in `src/multisource_restarts.py`; historical estimators,
defaults and frozen results were not changed. Each policy has the same maximum
5,000 objective calls and seven solve attempts, using the same objective and solver.
Actual compute can differ and is reported below. No truth-informed starts or
per-scene truth-based output selection are used.

## Fresh confirmation: 500 paired scenes

{table(summary)}

Output RMSE and quantiles exclude missing estimates. Their denominators differ;
use the common-output comparison for paired accuracy, and the primary missing-or-
over-500 m outcome for all-scene reliability. RMSE is the square root of the mean
squared matched scene error, not the average of scene errors.

{chr(10).join(effect_lines)}

All intervals use 4,000 paired scene resamples. Only the combined variant's
missing-or-over-500 m difference is the prespecified primary outcome; other
intervals are pointwise secondary descriptions without multiplicity adjustment.

## What still fails

The combined variant recovered {combined['fallback_returned']}/{combined['fallback_attempted']}
candidate-failure cases. Of these recovered estimates, {combined['fallback_over500']}
exceeded 500 m error; fallback-subset RMSE was
{combined['fallback_conditional_rmse_m']:.2f} m. Producing an estimate therefore does
not imply it is reliable. Across all its returned estimates, the largest error
was {combined['max_error_m']:.2f} m.

The combined variant removed {c['rescued_bad_outcomes']} baseline bad outcomes and
introduced {c['introduced_bad_outcomes']} bad outcomes under the prespecified threshold.
Among common-output scenes, error improved by more than 1 m in
{c['error_better_by_over_1m']} and worsened by more than 1 m in
{c['error_worse_by_over_1m']}. This is a descriptive breakdown, not another tuned
selection rule. Full-region starts broaden the search but only sample a small
number of joint source configurations; they do not guarantee basin coverage.

The synthetic generator, noise model, source count and fitting bounds are still
those of the primary experiment. Conclusions need separate tests under sensor
coverage gaps, changed propagation, other source counts and measured data.
Any further estimator tuning needs another fresh confirmation set.

## Development: 100 separate scenes

{table(dev)}

Development and confirmation seeds and all estimator settings were fixed in
`docs/COVERAGE_FALLBACK_PROTOCOL_2026-09-27.md` before inspecting these outcomes.
No estimator or protocol changes were made after development. The development
verifier initially rejected a baseline weighted center of 2000.0000000000002 m
at a 2000 m boundary. Only its bounds check was corrected to allow 1e-6 m
roundoff, with a regression test rejecting actual violations. Existing raw
development outputs and their original source snapshot were retained; verification
records separately identify the corrected verifier. Confirmation used that
corrected verifier from the outset.

## Validation and reproducibility

All 120 tests passed, including the nine new cases covering fallback, start
coverage, unchanged baseline behavior on successful initialization, incumbent
preservation, bounds roundoff and rejection of corrupted saved results.
Both complete studies passed verification: objective-call ceilings, accepted
bounds/status, incumbent reconstruction, independent likelihood moments and
exhaustive source-assignment errors, raw/CSV agreement, summary and paired
statistics recalculation, and source hashes. Every scene and report input is hashed.

The audit directory `audits/2026-09-27/coverage_fallback/` contains readable
summaries, metadata, protocol and verification records, plus complete ZIP archives
of both studies including raw observations, all starts, statuses, estimates and
executed source snapshots. `manifest.json` records artifact SHA-256 digests.
`paired_outcome_details.json` preserves the descriptive count breakdown above.
The two-panel figure is `output/coverage_fallback_2026-09-27.png`.

To verify an existing run in the activated environment:

```powershell
python experiments/coverage_fallback_study.py --verify --out-dir results/coverage_fallback_2026-09-27/confirmation
```

To reproduce, use the development and confirmation commands in README with
new empty output directories. Fix native numerical library thread counts to one.
Timing is local wall time and should not be generalized to other hardware.
'''
    report = ROOT / 'docs/COVERAGE_FALLBACK_RESULTS_2026-09-27.md'
    report.write_text(text,encoding='utf-8')

    AUDIT.mkdir(parents=True,exist_ok=True)
    for phase in ('development','confirmation'):
        folder = SOURCE / phase
        dest = AUDIT / phase
        dest.mkdir(exist_ok=True)
        for name in ('summary.json','summary.csv','paired.json','metadata.json','protocol.md','verification.json','records.csv'):
            shutil.copy2(folder/name,dest/name)
        with zipfile.ZipFile(AUDIT/f'{phase}.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for path in sorted(folder.rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts:
                    archive.write(path,path.relative_to(SOURCE).as_posix())
        with zipfile.ZipFile(AUDIT/f'{phase}.zip') as archive:
            assert archive.testzip() is None
    (AUDIT/'paired_outcome_details.json').write_text(json.dumps(outcomes,indent=2),encoding='utf-8')
    if Path(__file__).resolve() != (AUDIT/'generate_report.py').resolve():
        shutil.copy2(Path(__file__),AUDIT/'generate_report.py')
    # The copied reporting helper is retained as provenance, not part of an estimator.
    manifest = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                for p in sorted(AUDIT.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    manifest.update({p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in (report,image)})
    (AUDIT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(report),'figure':str(image),'primary':primary,'outcome_details':outcomes},indent=2))


if __name__ == '__main__':
    main()
