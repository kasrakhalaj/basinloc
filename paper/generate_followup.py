"""Evidence-linked tables/figures for the focused multisource manuscript."""
import argparse
import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research import paired_rmse_bootstrap,write_json
from src.verification import require, verify_input_hashes
from experiments.multisource_resolution import binomial_interval

NAMES={'single':'SR-ML','multistart':'Pool restart','sdu_last':'SDU last','sdu_incumbent':'SDU best'}
CUTS=np.array([3.2856906992567247,3.618981983409048,4.044939337993793])


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def number(x,digits=2):
    if x is None or x=='':
        return '--'
    value=float(x)
    return f'{0. if abs(value)<.5*10**(-digits) else value:.{digits}f}'


def interval(effect):
    return f"[{number(effect.get('ci_low_m'))}, {number(effect.get('ci_high_m'))}]"


def table(header,rows,align):
    return '\\begin{center}\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{'+align+'}\\toprule\n'+header+r' \\ \midrule'+'\n'+\
        '\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n\\bottomrule\\end{tabular}\\end{center}\n'


def contrast(a,b):
    """Paired differences across settings for a fixed method; scene is the unit."""
    require({r['scene_id'] for r in a}=={r['scene_id'] for r in b}, 'unpaired scene IDs')
    aa={r['scene_id']:r for r in a}; bb={r['scene_id']:r for r in b}
    pairs=[(aa[s],bb[s]) for s in sorted(aa)]
    good=[(x,y) for x,y in pairs if x['valid']==y['valid']=='True']
    return dict(common_successful=paired_rmse_bootstrap([float(x['rmse_m']) for x,y in good],
        [float(y['rmse_m']) for x,y in good],n_boot=4000) if good else dict(n_pairs=0),
        no_output_difference=float(np.mean([(x['valid']!='True')-(y['valid']!='True') for x,y in pairs])))


def fixed_bins(records):
    values=np.array([r['log10_scaled_fim_condition'] for r in records])
    failure=np.array([r['initial_failure'] for r in records],dtype=float)
    bins=np.searchsorted(CUTS,values,side='right')
    counts=[]
    for b in range(4):
        n=int(np.sum(bins==b)); failures=int(failure[bins==b].sum())
        counts.append(dict(n=n,failures=failures,rate=failures/n,ci=binomial_interval(failures,n)))
    rng=np.random.default_rng(91309); draws=[]
    for _ in range(4000):
        idx=rng.integers(0,len(records),len(records)); lo=bins[idx]==0; hi=bins[idx]==3
        if lo.any() and hi.any():
            draws.append(float(failure[idx][hi].mean()-failure[idx][lo].mean()))
    spectrum=[]
    for failed in (False,True):
        rr=[r for r in records if r['initial_failure']==failed]
        spectrum.append(dict(failed=failed,n=len(rr),
            median_min_eigenvalue=float(np.median([r['scaled_fim_min_eigenvalue'] for r in rr])) if rr else None,
            median_max_eigenvalue=float(np.median([r['scaled_fim_min_eigenvalue']*10**r['log10_scaled_fim_condition'] for r in rr])) if rr else None))
    return dict(cutoffs=CUTS,groups=counts,high_minus_low=counts[3]['rate']-counts[0]['rate'],
                ci=np.percentile(draws,[2.5,97.5]),valid_bootstrap_replicates=len(draws),spectrum=spectrum)


def build(base, verification_dir=None):
    base=Path(base).resolve()
    verification_dir=Path(verification_dir).resolve() if verification_dir else None
    folders={'original':ROOT/'results/refinements_2026-09-07/validation_b5000',
             **{name:base/name for name in ('budget','approximation','controlled','confirmation','sensitivity_rerun')}}
    data={}; inputs={}
    for label,folder in folders.items():
        report_name='original_validation' if label=='original' else label
        report=(verification_dir/f'{report_name}_verification.json') if verification_dir else folder/'verification.json'
        verification=json.loads(report.read_text())
        verify_input_hashes(folder,verification)
        for name,h in verification['input_sha256'].items():
            inputs[(folder/name).relative_to(ROOT).as_posix()]=h
        data[label]=dict(summary=read_csv(folder/'summary.csv'),records=read_csv(folder/'records.csv'),
                         paired=json.loads((folder/'paired.json').read_text()))
    diagnostics={}
    for label,folder in (('original',base/'diagnosis'),('confirmation',base/'confirmation_diagnosis')):
        source=folder/'diagnosis.json'
        diagnostics[label]=fixed_bins(json.loads(source.read_text())['records'])
        inputs[source.relative_to(ROOT).as_posix()]=sha256(source.read_bytes()).hexdigest()
    design_source=(verification_dir or base)/'design_verification.json'
    design=json.loads(design_source.read_text())
    require(design['status']=='verified' and bool(design.get('input_sha256')), 'reverify design with raw hashes')
    for name,h in design['input_sha256'].items():
        require(sha256((ROOT/name).read_bytes()).hexdigest()==h,'design input changed: '+name)
    inputs[design_source.relative_to(ROOT).as_posix()]=sha256(design_source.read_bytes()).hexdigest()
    tex=['\\subsection{Original validation and independent replication}']
    primary_rows=[]; primary={}
    for label in ('original','confirmation'):
        primary[label]=next(e for e in data[label]['paired'] if e['primary'])
        for r in data[label]['summary']:
            primary_rows.append([label,NAMES[r['method']],r['valid'],number(r['conditional_rmse_m']),
                                 number(100*float(r['failure_rate']),1),number(r['mean_evaluations'],0)])
    tex.append(table('Sample & Policy & Valid/1000 & RMSE (m) & No output (\\%) & ML calls',primary_rows,'llrrrr'))
    for label,e in primary.items():
        c=e['common_successful']
        tex.append(f"{label.capitalize()}: SDU best minus pool restart is {number(c.get('delta_rmse_m'))} m, "
                   f"95\\% CI {interval(c)} m, on {c['n_pairs']} common-successful scenes. "
                   f"No-output difference is {number(100*e['failure_difference'],1)} percentage points.\n")
    tex.append('The samples are not pooled. All RMSEs in this table are conditional on output; paired contrasts use identical subsets. ML calls are means over all scenes.\n')
    rows=[]
    for r in design['boundary_counts']:
        if r['phase']=='confirmation':
            rows.append([NAMES[r['method']],r['valid'],*[number(100*r[k]/r['valid'],1) for k in ('position','power','sigma','non_global_witness')]])
    tex.append(table('Fresh policy & Valid & Position bound & Power bound & Sigma bound & Witness',rows,'lrrrrr'))
    tex.append('Entries after valid count are percentages among returned estimates; any component counts as a hit. '
               'Boundary tolerance is $10^{-6}$ times the parameter interval. Witness denotes the post-hoc feasible-truth '
               'optimization check, not a measured-error threshold.\n')
    tex.append('\\subsection{Information conditioning and initial failure}')
    rows=[]
    for label,d in diagnostics.items():
        for b,g in enumerate(d['groups']):
            rows.append([label,b+1,f"{g['failures']}/{g['n']}",number(100*g['rate'],1),
                         f"[{number(100*g['ci'][0],1)}, {number(100*g['ci'][1],1)}]"])
    tex.append(table('Sample & Fixed bin & Failures/scenes & Rate (\\%) & Wilson 95\\% CI',rows,'llrrr'))
    d=diagnostics['confirmation']
    tex.append(f"Fresh highest-minus-lowest bin failure difference: {number(100*d['high_minus_low'],1)} percentage points, "
               f"bootstrap CI [{number(100*d['ci'][0],1)}, {number(100*d['ci'][1],1)}]. "
               'Cutoffs were fixed from the old sample; fresh bin sizes need not equal 250. '
               'The observed association replicates; this is not a causal explanation.\n')
    for label,d in diagnostics.items():
        good,bad=d['spectrum']
        tex.append(f"{label.capitalize()} median smallest eigenvalues are {number(good['median_min_eigenvalue'])} "
                   f"(success) and {number(bad['median_min_eigenvalue'])} (failure); largest eigenvalues are "
                   f"{number(good['median_max_eigenvalue'],0)} and {number(bad['median_max_eigenvalue'],0)}.\n")
    tex.append('A large condition number can reflect strong information in one direction, '
               'not necessarily weak information in the least-informed direction. '
               'The bin association alone does not establish weak identifiability as the failure mechanism.\n')
    tex.append('\\subsection{Budget performance}')
    rows=[]
    for budget in (500,1500,3000,6000):
        for r in data['budget']['summary']:
            if r['setting']==f'budget_{budget}' and r['method'] in ('multistart','sdu_incumbent'):
                rows.append([budget,NAMES[r['method']],number(r['conditional_rmse_m']),
                    number(100*float(r['failure_rate']),1),number(r['mean_evaluations'],0),number(r['mean_runtime_s'],3)])
    tex.append(table('Cap & Policy & RMSE (m) & No output (\\%) & Actual calls & Time (s)',rows,'rlrrrr'))
    rows=[]
    for e in sorted(data['budget']['paired'],key=lambda e:int(e['setting'].split('_')[1])):
        if e['primary']:
            c=e['common_successful']; rows.append([e['setting'].split('_')[1],c['n_pairs'],number(c.get('delta_rmse_m')),interval(c)])
    tex.append(table('Cap & Pairs & SDU best minus restart (m) & 95\\% CI (m)',rows,'rrrr'))
    tex.append('These 100-scene curves retain the seven-attempt limit. Both allocation and actual work matter; '
               'the table includes sparse-stage cost in measured total runtime.\n')
    tex.append('\\begin{figure}[htbp]\\centering\n\\includegraphics[width=\\linewidth]{\\BasinPaperRoot/figures/followup_budget.png}\n'
               '\\caption{Budget sensitivity on paired scenes. RMSE is conditional on output; no-output rates are shown separately. '
               'The three no-output curves coincide. A plateau does not certify convergence to a global optimum.}\\end{figure}\n')
    cross=[]; tex.append('\\subsection{Likelihood-approximation sensitivity}')
    rows=[]
    for sigma,method in itertools.product((2.,8.),('multistart','sdu_incumbent')):
        rr=data['approximation']['records']
        select=lambda d:[r for r in rr if r['setting']==f'sigma_{sigma}_{d}' and r['method']==method]
        e=contrast(select('sum'),select('surrogate')); c=e['common_successful']
        cross.append(dict(experiment='DGP',sigma=sigma,method=method,**e))
        rows.append([int(sigma),NAMES[method],c['n_pairs'],number(c.get('delta_rmse_m')),interval(c),number(100*e['no_output_difference'],1)])
    tex.append(table('$\\sigma$ (dB) & Policy & Pairs & $\\Delta$RMSE (m) & 95\\% CI (m) & $\\Delta$failure (pp)',rows,'rlrrrr'))
    tex.append('Both differences are sum-generated minus surrogate-generated. Failure denotes no returned estimate; pp means percentage points.\n')
    tex.append('A difference here includes effects of the DGP on initialization and refinement. '
               'It does not isolate pure approximation bias or establish a misspecified CRLB.\n')
    tex.append('\\subsection{Controlled separation, powers and sensor coverage}')
    rows=[]
    for r in data['controlled']['summary']:
        if r['method']=='multistart':
            tokens=r['setting'].split('_')
            rows.append([int(float(tokens[1])),int(float(tokens[3])),tokens[5],r['valid'],
                number(r['conditional_rmse_m']),number(100*float(r['failed_or_large_error_rate']),1)])
    tex.append(table('Separation & Ratio & Coverage & Valid/100 & RMSE (m) & Failed or $>500$ m (\\%)',rows,'rrlrrr'))
    rr=data['controlled']['records']
    for method in ('multistart','sdu_incumbent'):
        for sep,ratio in itertools.product((100.,700.),(1.,10.)):
            pick=lambda cov:[r for r in rr if r['method']==method and r['setting']==f'sep_{sep}_ratio_{ratio}_coverage_{cov}']
            cross.append(dict(experiment='coverage',method=method,separation=sep,ratio=ratio,**contrast(pick('corner'),pick('wide'))))
        for cov,ratio in itertools.product(('wide','corner'),(1.,10.)):
            pick=lambda sep:[r for r in rr if r['method']==method and r['setting']==f'sep_{sep}_ratio_{ratio}_coverage_{cov}']
            cross.append(dict(experiment='separation',method=method,coverage=cov,ratio=ratio,**contrast(pick(100.),pick(700.))))
        for cov,sep in itertools.product(('wide','corner'),(100.,700.)):
            pick=lambda ratio:[r for r in rr if r['method']==method and r['setting']==f'sep_{sep}_ratio_{ratio}_coverage_{cov}']
            cross.append(dict(experiment='power_ratio',method=method,coverage=cov,separation=sep,**contrast(pick(10.),pick(1.))))
    tex.append('The table displays the simple restart baseline across all eight cells, not selected favorable cases. '
               'All methods and paired factor effects are retained in the supplement. '
               'An estimate may return successfully yet have large position error.\n')
    tex.append('\\subsection{Completed original sensitivity matrix}')
    rows=[]
    for e in data['sensitivity_rerun']['paired']:
        if e['primary']:
            c=e['common_successful']; name=e['setting'].replace('_',r'\_')
            rows.append([name,c['n_pairs'],number(c.get('delta_rmse_m')),interval(c)])
    tex.append(table('Setting & Pairs & $\\Delta$RMSE (m) & 95\\% CI (m)',rows,'lrrr'))
    tex.append('Differences are SDU best minus pool restart.\n')
    tex.append('Each setting uses 100 paired scenes. These are exploratory pointwise intervals. '
               'The 513 completed scene/settings from the interrupted run are checked against the rerun; timings are not expected to match.\n')

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for method in ('multistart','sdu_incumbent','single'):
        rr=sorted([r for r in data['budget']['summary'] if r['method']==method],key=lambda r:int(r['setting'].split('_')[1]))
        x=[int(r['setting'].split('_')[1]) for r in rr]
        axes[0].plot(x,[float(r['conditional_rmse_m']) for r in rr],'o-',label=NAMES[method])
        axes[1].plot(x,[100*float(r['failure_rate']) for r in rr],'o-',label=NAMES[method])
    for ax in axes:
        ax.set_xscale('log'); ax.set_xlabel('Allocated likelihood evaluations'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        ax.set_xticks([500,1500,3000,6000],labels=['500','1500','3000','6000'])
        ax.minorticks_off()
    axes[0].set_ylabel('Conditional scene RMSE (m)'); axes[1].set_ylabel('No output (%)')
    (ROOT/'paper/figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'paper/figures/followup_budget.png',dpi=180); plt.close(fig)
    out=verification_dir or ROOT/'audits/2026-09-13/followup'
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'cross_condition_effects.json',cross)
    write_json(out/'identifiability_replication.json',diagnostics)
    write_json(out/'report_inputs.json',dict(inputs=inputs,generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    (ROOT/'paper/followup_results.tex').write_text('\n'.join(tex),encoding='utf-8')
    print('Generated verified manuscript tables, budget figure, and diagnostic/paired-effect supplements.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=ROOT/'results/followup_2026-09-13')
    ap.add_argument('--verification-dir',type=Path,help='Separate current verification reports for frozen studies')
    args=ap.parse_args(); build(args.base,args.verification_dir)
