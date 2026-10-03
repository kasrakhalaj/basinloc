"""Generate full-run diagnostic tables/figure only after independent verification."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/full_2026-09-07'
PAPER=Path(__file__).resolve().parent
AUDIT=ROOT/'audits/2026-09-07/full'


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def generate():
    verification=json.loads((AUDIT/'verification.json').read_text())
    if (verification['mode1_n50']['actual_solves']!=762000 or
            verification['mode1_n10']['actual_solves']!=282000):
        raise ValueError('historical solve counts differ; do not reuse fixed manuscript claims')
    fixed=rows(AUDIT/'fixed_geometry_diagnostics.csv')
    ms=rows(BASE/'multisource_resolution/summary.csv')
    paired=json.loads((BASE/'multisource_resolution/paired.json').read_text())
    figure=PAPER/'figures/full_fixed_geometry.png'
    figure.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(10,3.1),sharey=True)
    for sid,ax in enumerate(axes):
        for domain,marker in (('unbounded','o'),('bounded','s')):
            rr=sorted([r for r in fixed if r['run']==f'fixed_g{sid}_{domain}' and r['method']=='bestof50'],key=lambda r:float(r['sigma_db']))
            x=np.array([float(r['sigma_db']) for r in rr]); y=np.array([float(r['rmse_over_crlb']) for r in rr])
            lo=np.array([float(r['ratio_ci_low']) for r in rr]); hi=np.array([float(r['ratio_ci_high']) for r in rr])
            ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt=marker+'-',capsize=3,label=domain,markersize=4)
        ax.axhline(1,color='black',ls='--',lw=1)
        ax.set(title=f'Fixed geometry {sid}',xlabel='RSS noise sigma (dB)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('RMSE / regular CRLB benchmark')
    axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figure,dpi=180); plt.close(fig)
    out=[r'\subsection{Full-run evidence and finite-noise behavior}',
         'The two Mode-1 runs perform 1,044,000 local solves in total. Both use the',
         'original scene seeds and are computational replications, not independent',
         'confirmatory samples. The $N=10$ experiment is a separate budget ablation.',
         r'\begin{center}\small\begin{tabular}{rrr}\toprule',
         r'$\sigma$ & $N=10$: members minus Top-3 (m) & Paired 95\% CI (m) \\\midrule']
    for r in rows(BASE/'mode1_n10/paired_comparison.csv'):
        if r['comparison']=='lhs_kmeans3 minus lhs_top3':
            out.append(f"{float(r['sigma_db']):g} & {float(r['delta_rmse_m']):.1f} & [{float(r['ci_low_m']):.1f}, {float(r['ci_high_m']):.1f}] "+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',
        'Different methods can share almost all solutions while rare local minima',
        'dominate squared error. Lower noisy likelihood is not necessarily lower',
        'position error, even when more starts find a better objective.',
        'At zero noise with $N=50$, LHS Top-3 has seven errors above 1 m in 1000',
        'scenes: its RMSE is 48.63 m even though P99 is essentially zero. All seven',
        'are accepted local solves; zero solver-failure rate is not zero wrong-basin',
        'rate. Hu-initialized IPOPT has no such errors in this noiseless sample.',
        'At 10 dB, however, raw Hu RMSE is 132.4 km, versus 1961.9 m after ROI',
        'projection and 1648.8 m after IPOPT refinement. A finite output is not a',
        'statistical-accuracy guarantee, and six anchors do not establish an',
        'asymptotic literature claim. These are explicitly different estimators.',
        'The fixed-geometry experiment uses 300 independent noise realizations per',
        'condition, four noise levels, three preselected geometries and both domains:',
        '381,600 additional local solves. The following table uses best-of-50.',
        r'\begin{center}\small\begin{tabular}{rrrrrr}\toprule',
        r'Geometry & $\sigma$ & Bias norm (m) & tr(Cov) (m$^2$) & MSE (m$^2$) & Ratio \\\midrule'])
    for r in fixed:
        if r['run'].endswith('_unbounded') and r['method']=='bestof50' and float(r['sigma_db']) in (.1,6.):
            out.append(f"{r['scene_id']} & {float(r['sigma_db']):g} & {float(r['bias_norm_m']):.3f} & {float(r['trace_covariance_m2']):.2f} & {float(r['mse_m2']):.2f} & {float(r['rmse_over_crlb']):.3f} "+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',
        'This table is unbounded only. MSE equals covariance trace plus squared bias',
        'to numerical precision. Bias is an empirical estimate, not an unbiased',
        'estimate of bias magnitude. Coordinatewise bootstrap intervals are saved',
        'separately; all intervals here are pointwise, not simultaneous.',
        r'\begin{figure}[htbp]\centering',
        r'\includegraphics[width=\linewidth]{\BasinPaperRoot/figures/full_fixed_geometry.png}',
        r'\caption{Best-of-50, fixed geometries: pointwise 95\% noise-realization',
        'bootstrap intervals. The dashed line is a regular unbiased benchmark,',
        'not a constraint-aware efficiency target. Finite-noise ratios need not',
        r'approach one monotonically or from above.}\end{figure}',
        r'\subsection{Fresh multi-source comparison}',
        'The predeclared fixed-condition experiment uses 1000 fresh paired scenes,',
        r'$M=90$, $N=441$, $K=3$, $\alpha=2.5$, and 4 dB shadowing. Power/shadowing',
        'generation-box constraints are used in this primary experiment.',
        r'\begin{center}\small\begin{tabular}{lrrr}\toprule',
        r'Policy and returned iterate & Valid / 1000 & Conditional RMSE (m) & Failure (\%) \\\midrule'])
    labels={'strict_eq23_sr_ml':'Strict threshold, SR-ML','strict_eq23_sdu_last':'Strict threshold, last',
            'positive_top2k_sr_ml':'Positive top-2K, SR-ML','positive_top2k_sdu_last':'Positive top-2K, last',
            'positive_top2k_sdu_incumbent':'Positive top-2K, incumbent',
            'spatial_nms_sr_ml':'Spatial NMS, SR-ML','spatial_nms_sdu_last':'Spatial NMS, last',
            'spatial_nms_sdu_incumbent':'Spatial NMS, incumbent'}
    for method,label in labels.items():
        r=next(r for r in ms if r['method']==method)
        error=f"{float(r['conditional_ensemble_rmse_m']):.1f}" if r['conditional_ensemble_rmse_m'] else '--'
        out.append(f"{label} & {r['valid']} & {error} & {100*float(r['failure_rate']):.1f} "+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',
        'Rows with different valid populations must not be compared by simply',
        'subtracting their conditional RMSEs. The paired contrasts below use common',
        'successful scenes. A negative difference favors the first method.',
        r'\begin{center}\small\begin{tabular}{lrrr}\toprule',
        r'Paired contrast & Pairs & Difference (m) & 95\% CI (m) \\\midrule'])
    for label,r in zip(('NMS minus top-2K, SR-ML','NMS last minus SR-ML','NMS incumbent minus SR-ML','NMS incumbent minus last'),paired):
        p=r['common_successful_effect']
        out.append(f"{label} & {p['n_pairs']} & {p['delta_rmse_m']:.1f} & [{p['ci_low_m']:.1f}, {p['ci_high_m']:.1f}] "+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',
        'The primary one-refinement contrast does not demonstrate NMS accuracy',
        'superiority. Eleven scenes succeed with top-2K but not NMS, with none in',
        'the reverse direction (exact paired discordance test $p=0.000977$).',
        'For NMS, 317 trajectories have a material objective increase, and 35',
        'incumbents survive a later failure. The incumbent accuracy improvement',
        'is encouraging but secondary, and uses up to seven refinements versus one.',
        'A separate positive-only nuisance-domain check uses the first 100 fresh',
        'scenes; it is not pooled with the 1000-scene experiment. Non-quick legacy',
        'parameter sweeps use 30 trials per setting, not the published 5000.',
        'Failure intervals, tail errors, declared missing-output risk scores,',
        'per-iteration traces and independent objective reconstructions are saved',
        'alongside the tables. No result establishes field performance.'])
    (PAPER/'full_diagnostics.tex').write_text('\n'.join(out)+'\n',encoding='utf-8')
    inputs=[AUDIT/'verification.json',AUDIT/'fixed_geometry_diagnostics.csv',BASE/'mode1_n10/paired_comparison.csv',
            BASE/'multisource_resolution/summary.csv',BASE/'multisource_resolution/paired.json']
    provenance={'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (PAPER/'full_diagnostics.provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')


if __name__=='__main__':
    generate()
