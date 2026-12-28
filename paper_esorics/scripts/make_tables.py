"""Build the LaTeX tables for the ESORICS version straight from the saved result files.

Usage:
  python paper_esorics/scripts/make_tables.py --results final_results --out paper_esorics/tables

Every number in the tables comes from final_results/full_metrics/summary.csv (means over six
rounds) and summary_ci.csv (half-width of the 95% t-interval over the six rounds).
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
fm = Path(a.results) / 'full_metrics'
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

mean = pd.read_csv(fm / 'summary.csv').set_index(['detector', 'train_on'])
ci = pd.read_csv(fm / 'summary_ci.csv').set_index(['detector', 'train_on'])

ROWS = [('real', 'Real logs, all'), ('Real seeds', 'Real logs, twins\' windows'),
        ('Mistral 7B', 'Mistral 7B twins'), ('Foundation-Sec 8B', 'Foundation-Sec 8B twins'), ('Qwen 2.5 7B', 'Qwen 7B twins'), ('Qwen 2.5 72B', 'Qwen 72B twins'),
        ('GPT-4.1-mini', 'GPT-4.1-mini twins'), ('GPT-4.1', 'GPT-4.1 twins'), ('GPT-5-mini', 'GPT-5-mini twins'),
        ('GPT-4.1-mini + judge', 'GPT-4.1-mini + judge twins'),
        ('real + Real seeds', 'Real + copies of twins\' windows'), ('real + Mistral 7B', 'Real + Mistral 7B'), ('real + Foundation-Sec 8B', 'Real + Foundation-Sec 8B'), ('real + Qwen 2.5 7B', 'Real + Qwen 7B'), ('real + Qwen 2.5 72B', 'Real + Qwen 72B'),
        ('real + GPT-4.1-mini', 'Real + GPT-4.1-mini'), ('real + GPT-4.1', 'Real + GPT-4.1'), ('real + GPT-5-mini', 'Real + GPT-5-mini'),
        ('real + GPT-4.1-mini + judge', 'Real + GPT-4.1-mini + judge')]
# keep only training sets that have results for both detectors (GPT-5-mini appears once its runs are in)
ROWS = [r for r in ROWS if all((d, r[0]) in mean.index for d in ('LR/RF/XGB', 'graph'))]
METRICS = [('AUPRC', 'AUPRC'), ('AUROC', 'ROC-AUC'), ('recall_at_1pct_FPR', 'R@1\\%'), ('F1', 'F1'),
           ('MCC', 'MCC'), ('ad_AUPRC', 'AUPRC$_{\\text{day}}$'), ('FPR', 'FPR')]


def cell(det, src, m):
    v, h = mean.loc[(det, src), m], ci.loc[(det, src), m]
    if m == 'FPR':
        return f'{100 * v:.2f}\\%'
    return f'{v:.2f}{{\\tiny$\\pm${h:.2f}}}'


def table(det, label, caption):
    lines = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular}{l' + 'c' * len(METRICS) + '}', '\\toprule',
             'Trained on & ' + ' & '.join(n for _, n in METRICS) + ' \\\\', '\\midrule']
    for i, (src, name) in enumerate(ROWS):
        if i > 0 and ROWS[i - 1][0] == 'Real seeds' or (src.startswith('real +') and not ROWS[i - 1][0].startswith('real +')):
            lines.append('\\midrule')
        lines.append(name + ' & ' + ' & '.join(cell(det, src, m) for m, _ in METRICS) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (out / f'{label.split(":")[1]}.tex').write_text('\n'.join(lines) + '\n')


table('LR/RF/XGB', 'tab:words', 'Word-based detectors (LR, RF and XGBoost together), mean over six test rounds with 95\\% confidence intervals.')
table('graph', 'tab:graph', 'Graph detector (GraphSAGE), mean over six test rounds with 95\\% confidence intervals.')

# Main results table: both detectors side by side, four metrics each (professor: pick some metrics, not all 21).
MAIN = [('AUPRC', 'AUPRC'), ('recall_at_1pct_FPR', 'R@1\\%'), ('MCC', 'MCC'), ('FPR', 'FPR')]


def main_cell(det, src, m):
    v, h = mean.loc[(det, src), m], ci.loc[(det, src), m]
    if m == 'FPR':
        return f'{100 * v:.1f}\\%' if v >= 0.01 else f'{100 * v:.2f}\\%'
    return f'{v:.2f}{{\\tiny$\\pm${h:.2f}}}' if m == 'AUPRC' else f'{v:.2f}'


lines = ['\\begin{table}[t]', '\\centering',
         '\\caption{Results on real attacks, mean over six test rounds; $\\pm$ is the 95\\% confidence interval. R@1\\% is recall at a 1\\% false alarm rate. FPR is the share of real normal test windows that are flagged. The second row uses only the real windows the twins were written from.}',
         '\\label{tab:main}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.6pt}',
         '\\begin{tabular}{l' + 'cccc' + '@{\\hspace{8pt}}' + 'cccc}', '\\toprule',
         ' & \\multicolumn{4}{c}{Word-based (LR/RF/XGBoost)} & \\multicolumn{4}{c}{Graph (GraphSAGE)} \\\\',
         '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
         'Trained on & ' + ' & '.join(n for _, n in MAIN) + ' & ' + ' & '.join(n for _, n in MAIN) + ' \\\\', '\\midrule']
for i, (src, name) in enumerate(ROWS):
    if i > 0 and ROWS[i - 1][0] == 'Real seeds' or (src.startswith('real +') and not ROWS[i - 1][0].startswith('real +')):
        lines.append('\\midrule')
    lines.append(name + ' & ' + ' & '.join(main_cell('LR/RF/XGB', src, m) for m, _ in MAIN) + ' & '
                 + ' & '.join(main_cell('graph', src, m) for m, _ in MAIN) + ' \\\\')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(out / 'main.tex').write_text('\n'.join(lines) + '\n')
print('wrote', sorted(p.name for p in out.glob('*.tex')))
