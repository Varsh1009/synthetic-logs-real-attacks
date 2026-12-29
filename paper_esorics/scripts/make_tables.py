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
        ('GPT-4.1-mini + judge', 'GPT-4.1-mini + judge twins'), ('GPT-5-mini + agents 2', 'GPT-5-mini + agents twins'),
        ('real + Real seeds', 'Real + copies of twins\' windows'), ('real + Mistral 7B', 'Real + Mistral 7B'), ('real + Foundation-Sec 8B', 'Real + Foundation-Sec 8B'), ('real + Qwen 2.5 7B', 'Real + Qwen 7B'), ('real + Qwen 2.5 72B', 'Real + Qwen 72B'),
        ('real + GPT-4.1-mini', 'Real + GPT-4.1-mini'), ('real + GPT-4.1', 'Real + GPT-4.1'), ('real + GPT-5-mini', 'Real + GPT-5-mini'),
        ('real + GPT-4.1-mini + judge', 'Real + GPT-4.1-mini + judge'), ('real + GPT-5-mini + agents 2', 'Real + GPT-5-mini + agents')]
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
             '\\scriptsize', '\\setlength{\\tabcolsep}{2.4pt}',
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

# Main results table: one row per training source, two metrics; "added" = AUPRC when the source is added to all real logs.
def share(v): return f'{100 * v:.1f}\\%' if v >= 0.01 else f'{100 * v:.2f}\\%'


def main_cells(det, src):
    a, h = mean.loc[(det, src), 'AUPRC'], ci.loc[(det, src), 'AUPRC']
    plus = '--' if src == 'real' else f"{mean.loc[(det, 'real + ' + src), 'AUPRC']:.2f}"
    return f"{a:.2f}{{\\tiny$\\pm${h:.2f}}} & {share(mean.loc[(det, src), 'FPR'])} & {plus}"


lines = ['\\begin{table}[t]', '\\centering',
         '\\caption{Results on real attacks, mean over six test rounds; $\\pm$ is the 95\\% confidence interval. ``Alone\'\': the detector is trained only on the set in that row. ``+ all real\'\': it is trained on all real windows plus that set, so the row of the real seed windows shows the effect of adding copies. False alarms (FA) are the share of real normal windows that are flagged.}',
         '\\label{tab:main}', '\\footnotesize', '\\setlength{\\tabcolsep}{2.4pt}',
         '\\begin{tabular}{lccc@{\\hspace{10pt}}ccc}', '\\toprule',
         ' & \\multicolumn{3}{c}{TF-IDF detectors} & \\multicolumn{3}{c}{GraphSAGE detector} \\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         ' & \\multicolumn{2}{c}{Alone} & + all real & \\multicolumn{2}{c}{Alone} & + all real \\\\',
         'Training set & ' + ' & '.join(['AUPRC & FA & AUPRC'] * 2) + ' \\\\', '\\midrule']
for src, name in ROWS:
    if src.startswith('real +'): continue
    name = {'real': 'All real windows', 'Real seeds': 'Real seed windows'}.get(src, name)
    lines.append(name + ' & ' + main_cells('LR/RF/XGB', src) + ' & ' + main_cells('graph', src) + ' \\\\')
    if src == 'Real seeds': lines.append('\\midrule')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(out / 'results_table.tex').write_text('\n'.join(lines) + '\n')
# Appendix table: every round on its own, with the share of attacks in its test set (= AUPRC of a random detector)
pr = pd.read_csv(fm / 'per_round.csv').set_index(['detector', 'train_on', 'fold']).AUPRC
wm = pd.read_csv(fm / 'words_all_metrics.csv')
LLM = ['Mistral 7B', 'Foundation-Sec 8B', 'Qwen 2.5 7B', 'Qwen 2.5 72B', 'GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini']
TESTS = {'G1': (13, 2368), 'G2': (12, 2345), 'G3': (12, 2340), 'G4': (18, 2343), 'G5': (6, 2328), 'G6': (7, 2332)}   # common.real_fold
lines = ['\\begin{table}[h]', '\\centering',
         '\\caption{AUPRC in each test round. ``Twins\'\' gives the lowest and highest value of the seven LLMs. A random detector would score the share of attacks.}',
         '\\label{tab:rounds}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.4pt}', '\\begin{tabular}{lccccccccc}', '\\toprule',
         ' & & Test & Share of & \\multicolumn{3}{c}{TF-IDF detectors} & \\multicolumn{3}{c}{GraphSAGE detector} \\\\',
         '\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
         'Round & Attacks & windows & attacks & All real & Real seeds & Twins & All real & Real seeds & Twins \\\\', '\\midrule']
for f, (n, m) in TESTS.items():
    c = [f, str(n), f'{m:,}', f'{100 * n / m:.2f}\\%']
    for d in ('LR/RF/XGB', 'graph'):
        v = [pr[(d, g, f)] for g in LLM]
        c += [f"{pr[(d, 'real', f)]:.2f}", f"{pr[(d, 'Real seeds', f)]:.2f}", f'{min(v):.2f}--{max(v):.2f}']
    lines.append(' & '.join(c) + ' \\\\')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
(out / 'rounds_table.tex').write_text('\n'.join(lines) + '\n')
print('wrote', sorted(p.name for p in out.glob('*.tex')))
