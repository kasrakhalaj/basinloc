"""Generate the manuscript's small validation table from an identified run."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def generate(run_dir: Path, paper_dir: Path):
    meta=json.loads((run_dir/'metadata.json').read_text(encoding='utf-8'))
    if meta['status']!='complete':
        raise ValueError('run is not complete')
    with (run_dir/'summary.csv').open(encoding='utf-8') as f:
        summary=list(csv.DictReader(f))
    n=meta['config']['n_scenes']
    budget=meta['config']['candidate_count']
    lines=[f'The corrected run contains {n} scenes and {budget} candidates per sampler,',
           f'with {meta["total_solves"]:,} actual local solves across the recorded noise sweep.',
           'These are newly generated corrected results, not relabeled historical output.',
           r'\begin{center}\small',
           r'\begin{tabular}{rlrrrr}\toprule',
           r'$\sigma$ & Method & RMSE (m) & P99 (m) & Failure (\%) & Boundary (\%) \\\midrule']
    names={'lhs_top3':'LHS Top-3','uniform_top3':'Uniform Top-3','lhs_kmeans3':'LHS members'}
    for row in summary:
        if row['method'] in names:
            values=[float(row[k]) for k in ('sigma_db','rmse_m','p99_error_m','failure_pct','boundary_hit_pct')]
            s,rmse,p99,fail,bound=values
            lines.append(f'{s:g} & {names[row["method"]]} & {rmse:.1f} & {p99:.1f} & {fail:.1f} & {bound:.1f} '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
              'RMSE includes the declared failure fallback. Boundary rates refer to returned estimates.',
              'The complete CSV also reports best-of-$N$, Top-1, geometry starts, raw and projected Hu,',
              'Hu-initialized IPOPT, objective evaluations and paired-scene bootstrap intervals.']
    with (run_dir/'paired_comparison.csv').open(encoding='utf-8') as f:
        paired=list(csv.DictReader(f))
    lines += [r'\begin{center}\small',r'\begin{tabular}{rrr}\toprule',
              r'$\sigma$ & Members minus Top-3 RMSE (m) & Paired 95\% CI (m) \\\midrule']
    for row in paired:
        if row['comparison']=='lhs_kmeans3 minus lhs_top3':
            lines.append(f'{float(row["sigma_db"]):g} & {float(row["delta_rmse_m"]):.1f} & '
                         f'[{float(row["ci_low_m"]):.1f}, {float(row["ci_high_m"]):.1f}] '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{center}']
    (paper_dir/'validated_results.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=['metadata.json','records.csv','summary.csv','paired_comparison.csv','comparison_plot.png']
    provenance={'run_directory':str(run_dir.resolve()),'source_bundle_sha256':meta['provenance']['source_bundle_sha256'],
                'input_sha256':{name:sha256((run_dir/name).read_bytes()).hexdigest() for name in files},
                'generator_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
    (paper_dir/'validated_results.provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    generate(args.run_dir,Path(__file__).resolve().parent)
