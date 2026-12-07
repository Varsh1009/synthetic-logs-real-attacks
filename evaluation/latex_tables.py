#!/usr/bin/env python3
"""Write the appendix tables (every metric, every training set) as LaTeX, straight from summary.csv.

    python evaluation/latex_tables.py      (paste the output into the appendix of paper/main.tex)
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'final_results', 'full_metrics')
S = pd.read_csv(os.path.join(R, 'summary.csv')).set_index(['detector', 'train_on'])
CI = pd.read_csv(os.path.join(R, 'summary_ci.csv')).set_index(['detector', 'train_on'])

COLS = [('real', 'Real'), ('real + Mistral 7B', '+Mistral'), ('real + Qwen 2.5 7B', '+Qwen'), ('real + GPT-4.1-mini', '+GPT'),
        ('real + GPT-4.1-mini graph-first', '+G-f'), ('Mistral 7B', 'Mistral'), ('Qwen 2.5 7B', 'Qwen'),
        ('GPT-4.1-mini', 'GPT'), ('GPT-4.1-mini graph-first', 'G-f')]
ROWS = [('AUROC', 'ROC-AUC'), ('AUPRC', 'AUPRC'), ('recall_at_1pct_FPR', 'Recall @ 1\\% FPR'),
        ('recall_at_0.1pct_FPR', 'Recall @ 0.1\\% FPR'), ('FPR_at_90pct_recall', 'FPR @ 90\\% recall $\\downarrow$'),
        ('brier', 'Brier score $\\downarrow$'), ('log_loss', 'Log loss $\\downarrow$'),
        ('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced accuracy'), ('precision', 'Precision'),
        ('recall', 'Recall'), ('specificity', 'Specificity'), ('NPV', 'NPV'), ('F1', 'F1'), ('F2', 'F2'),
        ('MCC', 'MCC'), ('kappa', "Cohen's $\\kappa$"), ('G_mean', 'G-mean'), ('FPR', 'FPR $\\downarrow$'),
        ('FNR', 'FNR $\\downarrow$'), ('attacks_caught', 'Attacks caught'),
        ('ad_AUPRC', 'AUPRC, attack days'), ('ad_F1', 'F1, attack days'), ('ad_MCC', 'MCC, attack days')]


def cell(v, h=np.nan):
    if pd.isna(v): return '--'
    return f'{v:.3f}' if pd.isna(h) else f'{v:.3f}{{\\tiny$\\pm${h:.3f}}}'


def table(det, caption, label):
    out = ['\\begin{table*}[!tp]', f'\\caption{{{caption}}}', f'\\label{{{label}}}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
           '\\begin{tabular}{@{}l' + 'c' * 5 + '|' + 'c' * 4 + '@{}}', '\\toprule',
           ' & \\multicolumn{5}{c|}{Real logs + twins} & \\multicolumn{4}{c}{Twins only} \\\\',
           'Metric & ' + ' & '.join(c[1] for c in COLS) + ' \\\\', '\\midrule']
    for key, name in ROWS:
        cells = []
        for c, _ in COLS:
            v = S.loc[(det, c), key] if (det, c) in S.index and key in S else np.nan
            h = CI.loc[(det, c), key] if (det, c) in CI.index and key in CI else np.nan
            cells.append(cell(v, h))
        out.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(out)


NOTE = ('Mean of six rounds $\\pm$ the half-width of its 95\\% confidence interval over rounds. '
        'Real = real logs only; +X = real logs plus X\'s twins; X alone = twins only. '
        'G-f = graph-first GPT. $\\downarrow$ = lower is better. -- = not saved for the graph-first run (needs the raw scores).')
print(table('LR/RF/XGB', 'Every metric for the word-based detectors (logistic regression, random forest and XGBoost pooled). ' + NOTE, 'tab:metrics'))
print()
print(table('graph', 'Every metric for the graph detector (GraphSAGE; ten seeds per round, three for the graph-first twins). ' + NOTE, 'tab:metrics-graph'))
