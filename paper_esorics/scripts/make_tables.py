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

ROWS = [('real', 'Real logs'),
        ('Mistral 7B', 'Mistral 7B twins'), ('Qwen 2.5 7B', 'Qwen 7B twins'), ('Qwen 2.5 72B', 'Qwen 72B twins'),
        ('GPT-4.1-mini', 'GPT-4.1-mini twins'), ('GPT-4.1', 'GPT-4.1 twins'),
        ('real + Mistral 7B', 'Real + Mistral 7B'), ('real + Qwen 2.5 7B', 'Real + Qwen 7B'), ('real + Qwen 2.5 72B', 'Real + Qwen 72B'),
        ('real + GPT-4.1-mini', 'Real + GPT-4.1-mini'), ('real + GPT-4.1', 'Real + GPT-4.1')]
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
        if i in (1, 6):
            lines.append('\\midrule')
        lines.append(name + ' & ' + ' & '.join(cell(det, src, m) for m, _ in METRICS) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (out / f'{label.split(":")[1]}.tex').write_text('\n'.join(lines) + '\n')


table('LR/RF/XGB', 'tab:words', '\\TODO{caption: word-based detectors (LR, RF, XGBoost pooled), mean over six held-out rounds $\\pm$ 95\\% CI}')
table('graph', 'tab:graph', '\\TODO{caption: graph detector (GraphSAGE), mean over six held-out rounds $\\pm$ 95\\% CI}')
print('wrote', sorted(p.name for p in out.glob('*.tex')))
