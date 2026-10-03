"""Package verified runs and render an explicitly scoped research report."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research import write_json
from src.verification import require, verify_input_hashes

NAMES={'single':'SR-ML (one solve)','multistart':'Pool multistart',
       'sdu_incumbent':'SDU best-so-far','sdu_last':'SDU last'}


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def report(base,out):
    out.mkdir(parents=True,exist_ok=True)
    studies={}
    for name in ('development_b2000','development_b5000','validation_b5000','exploratory_b5000'):
        folder=base/name
        verification=json.loads((folder/'verification.json').read_text())
        verify_input_hashes(folder,verification)
        studies[name]=(read_csv(folder/'summary.csv'),json.loads((folder/'paired.json').read_text()))
        # Include raw observations/traces and exact executed sources, not only plots.
        with ZipFile(out/(name+'.zip'),'w',compression=ZIP_DEFLATED,compresslevel=6) as archive:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    archive.write(path,path.relative_to(folder).as_posix())
        destination=out/name
        destination.mkdir(exist_ok=True)
        for filename in ('summary.csv','paired.json','metadata.json','verification.json','protocol.md'):
            shutil.copyfile(folder/filename,destination/filename)

    validation,effects=studies['validation_b5000']
    rows={r['method']:r for r in validation}
    primary=next(e for e in effects if e['primary'])
    effect=primary['common_successful']
    lines=['# Budgeted refinement findings - 7 September 2026','',
        '## Main result','',
        'On the fresh 1000-scene validation set, independent sparse-pool multistart',
        'outperformed best-so-far SDU in conditional RMSE under the predeclared',
        '**same allocated ML cap** (5000 objective calls and seven attempts).',
        'This is not an equal-actual-evaluations or equal-total-cost result.','',
        f"SDU minus multistart: **{effect['delta_rmse_m']:.2f} m**, paired scene-bootstrap 95% CI "
        f"**[{effect['ci_low_m']:.2f}, {effect['ci_high_m']:.2f}] m**, on {effect['n_pairs']} common-successful scenes.",
        'Both returned valid estimates on the same 932 scenes; both failed on 68.',
        'No superiority of dictionary updating over this restart baseline is supported.','',
        '## Validation results','',
        '| Method | Valid / 1000 | Conditional RMSE (m) | Conditional scene-error P99 (m) | No-output rate | Mean ML calls | Mean runtime (s) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    # Guard the specific prose above against reuse with different experimental data.
    require(effect['ci_low_m']>0 and effect['n_pairs']==932, 'data do not support the fixed historical prose')
    require(all(int(rows[m]['valid'])==932 for m in ('multistart','sdu_incumbent')), 'historical valid counts differ')
    for method in NAMES:
        r=rows[method]
        lines.append(f"| {NAMES[method]} | {r['valid']} | {float(r['conditional_rmse_m']):.2f} | "
            f"{float(r['conditional_p99_m']):.2f} | {100*float(r['failure_rate']):.1f}% | "
            f"{float(r['mean_evaluations']):.1f} | {float(r['mean_runtime_s']):.4f} |")
    lines+=['','RMSE aggregates squared Hungarian-matched source errors over available scenes.',
        'P99 is the percentile of each scene\'s matched-source RMSE, not the percentile',
        'of individual-source errors. Conditional results omit missing outputs; the',
        'last-iterate row has a different successful subset. Use paired effects below',
        'instead of subtracting differently conditioned table entries.','',
        '## Paired comparisons and failures','',
        '| Comparison (first minus second) | Common scenes | RMSE difference (m) | Pointwise 95% CI (m) | No-output difference (percentage points) |',
        '|---|---:|---:|---:|---:|']
    for e in effects:
        c=e['common_successful']
        lines.append(f"| {e['comparison']} | {c['n_pairs']} | {c['delta_rmse_m']:.2f} | "
            f"[{c['ci_low_m']:.2f}, {c['ci_high_m']:.2f}] | {100*e['failure_difference']:.1f} |")
    lines+=['','Returning the incumbent prevents 32 additional losses of an earlier valid',
        'estimate on the SDU path. This is standard incumbent retention, not a new',
        'optimization theorem. No-output Wilson intervals: 6.8% [5.40%, 8.53%] for',
        'multistart/incumbent/SR-ML and 10.0% [8.29%, 12.02%] for last-iterate SDU.',
        'All initial 68 failures are sparse-candidate failures; restarting this same',
        'unavailable pool cannot repair them. SDU encounters 32 additional later',
        'candidate failures, but its incumbent remains available. No ML rejection',
        'was recorded in this validation set.','',
        'The predeclared failure-or-error-over-500m event rates are 9.4% for multistart,',
        '10.6% for SDU incumbent, 17.9% for SDU last, and 14.5% for SR-ML.',
        'These secondary rates are descriptive; no independent tail-superiority claim',
        'is made. The all-scene ROI-diagonal failure-penalty score also favors multistart',
        f"by {primary['risk_score']['delta_rmse_m']:.2f} m, but is a decision score, not observed RMSE.",
        '', '## Cost and interpretation','',
        'Multistart averages 2471.2 ML evaluations versus 1785.6 for SDU. SDU averages',
        '6.464 sparse-stage calls versus one for multistart; its average sparse-stage',
        'time is 0.0665 s versus 0.0127 s. Total mean runtimes are approximately',
        '0.217 s for both on this machine, not evidence of hardware-independent equality.',
        'Only two multistart paths hit the evaluation cap; no SDU path did. The',
        'seven-attempt cap and early stopping, rather than exhaustion of 5000 calls,',
        'usually determine work. A cost-performance curve is still needed before',
        'a general efficiency claim. SR-ML is an intentionally cheaper reference.','',
        'The 100-scene development run at budget 5000 had the opposite point ordering,',
        'with an interval spanning zero. The fresh validation result is the primary',
        'result; development and validation are not pooled. This illustrates why a',
        'small favorable pilot should not determine a paper\'s conclusion.','',
        '## Exploratory sensitivity, not additional confirmatory tests','',
        'Each setting has 100 paired scenes. Intervals are pointwise, with no',
        'multiplicity correction. Settings share latent draws; do not treat them as',
        'independent replications or select only favorable settings.','',
        '| Setting | Common scenes | SDU incumbent minus multistart RMSE (m) | 95% CI (m) | No-output difference (pp) |',
        '|---|---:|---:|---:|---:|']
    for e in studies['exploratory_b5000'][1]:
        if e['primary']:
            c=e['common_successful']
            lines.append(f"| {e['setting']} | {c['n_pairs']} | {c['delta_rmse_m']:.2f} | "
                f"[{c['ci_low_m']:.2f}, {c['ci_high_m']:.2f}] | {100*e['failure_difference']:.1f} |")
    lines+=['','## Reproducibility and limits','',
        'The archives contain raw scenes, traces, starts, protocol bytes, environment',
        'versions, source snapshots and independent verification. Their base commit is',
        '`9c5144ebe1478e9a6217424b78f414eefd7b906f`; executed refinements were uncommitted',
        'and are identified by the per-file snapshot hashes, not by that commit alone.',
        'SHA-256 checksums are in `manifest.json`. The complete test suite passed',
        '**105 tests** and `pip check` reported no broken requirements. This is not',
        'a reconstruction in a fresh environment. Neither these tests nor the',
        'independent objective reconstruction proves global optimality.','',
        'The IPOPT core and the multisource likelihood, gradients and solver tolerances',
        'were not redesigned. The production change adds optional evaluation caps',
        'and accounting; experiment policies remain in the experiment module.','',
        'Current evidence is synthetic, with known source count and path-loss exponent.',
        'The primary nuisance bounds use the generation ranges. Positive-only bounds',
        'are only an exploratory sensitivity. The initial sparse-pool bottleneck',
        'remains. No claim against unimplemented literature methods follows.',
        'Final Chu journal equations, measured-data validation, source-separation/power-',
        'imbalance controls and independent-environment reconstruction remain pending.',
        '', 'Related-work and user-supplied-paper reviews are in',
        '`docs/REFINEMENT_LITERATURE.md` and `docs/ADDITIONAL_PAPERS_REVIEW.md`.',
        'The previous manuscript/PDF was preserved; these results are an audited',
        'supplement and must be incorporated before any updated paper submission.','']
    (out/'FINDINGS.md').write_text('\n'.join(lines),encoding='utf-8')

    records=read_csv(base/'validation_b5000'/'records.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for method in NAMES:
        rr=[r for r in records if r['method']==method]
        errors=np.sort([float(r['rmse_m']) for r in rr if r['valid']=='True'])
        axes[0].step(errors,np.arange(1,len(errors)+1)/len(rr),where='post',label=NAMES[method])
    axes[0].set(xlabel='Matched scene RMSE (m)',ylabel='Fraction of ALL 1000 scenes',
                title='Success probability within error threshold',xlim=(0,1300),ylim=(0,1))
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    methods=['single','multistart','sdu_incumbent']
    sparse=np.array([float(rows[m]['mean_sparse_s']) for m in methods])
    ml=np.array([float(rows[m]['mean_ml_s']) for m in methods])
    total=np.array([float(rows[m]['mean_runtime_s']) for m in methods])
    axes[1].bar(range(3),sparse,label='Sparse stage')
    axes[1].bar(range(3),ml,bottom=sparse,label='ML stage')
    axes[1].bar(range(3),np.maximum(total-sparse-ml,0),bottom=sparse+ml,label='Other overhead')
    axes[1].set(xticks=range(3),xticklabels=[NAMES[m] for m in methods],ylabel='Mean runtime (s)',
                title='Standalone cost; identical allocated ML cap')
    axes[1].tick_params(axis='x',labelsize=8); axes[1].legend(fontsize=8)
    fig.savefig(out/'validation.png',dpi=180); plt.close(fig)
    files={p.relative_to(out).as_posix():sha256(p.read_bytes()).hexdigest()
           for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    write_json(out/'manifest.json',dict(report_builder_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),files=files))
    print(out/'FINDINGS.md')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=ROOT/'results/refinements_2026-09-07')
    ap.add_argument('--out',type=Path,default=ROOT/'audits/2026-09-07/refinements')
    args=ap.parse_args(); report(args.base,args.out)
