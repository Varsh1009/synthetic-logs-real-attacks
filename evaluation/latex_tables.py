#!/usr/bin/env python3
"""Write the appendix tables (every metric, every training set) as LaTeX, straight from summary.csv.

    python evaluation/latex_tables.py      (paste the output into the appendix of paper/main.tex)
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_csv(os.path.join(HERE, '..', 'final_results', 'full_metrics', 'summary.csv')).set_index(['detector', 'train_on'])

COLS = [('real', 'Real'), ('real + Mistral 7B', '+Mis.'), ('real + Qwen 2.5 7B', '+Qwen'), ('real + GPT-4.1-mini', '+GPT'),
        ('real + GPT-4.1-mini graph-first', '+GPT-G'), ('Mistral 7B', 'Mis.'), ('Qwen 2.5 7B', 'Qwen'),
        ('GPT-4.1-mini', 'GPT'), ('GPT-4.1-mini graph-first', 'GPT-G')]
ROWS = [('AUROC', 'ROC-AUC'), ('AUPRC', 'AUPRC'), ('recall_at_1pct_FPR', 'Recall @ 1\\% FPR'),
        ('recall_at_0.1pct_FPR', 'Recall @ 0.1\\% FPR'), ('FPR_at_90pct_recall', 'FPR @ 90\\% recall $\\downarrow$'),
        ('brier', 'Brier score $\\downarrow$'), ('log_loss', 'Log loss $\\downarrow$'),
        ('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced accuracy'), ('precision', 'Precision'),
        ('recall', 'Recall'), ('specificity', 'Specificity'), ('NPV', 'NPV'), ('F1', 'F1'), ('F2', 'F2'),
        ('MCC', 'MCC'), ('kappa', "Cohen's $\\kappa$"), ('G_mean', 'G-mean'), ('FPR', 'FPR $\\downarrow$'),
        ('FNR', 'FNR $\\downarrow$'), ('attacks_caught', 'Attacks caught'),
        ('ad_AUPRC', 'AUPRC, attack days'), ('ad_F1', 'F1, attack days'), ('ad_MCC', 'MCC, attack days')]


def cell(v):
    return '--' if pd.isna(v) else f'{v:.3f}'


SHORT = ['Real', '+Mis', '+Qwen', '+GPT', '+G-f', 'Mis', 'Qwen', 'GPT', 'G-f']


def table():
    """One full-width table: word-based detectors on the left, graph detector on the right."""
    head = ' & '.join(SHORT)
    out = ['\\begin{table*}[!tp]',
           '\\caption{Every metric for every training set (mean of six rounds). Left: logistic regression, random forest and XGBoost pooled. '
           'Right: graph detector (ten seeds per round; three for the graph-first twins). Real = real logs only; +X = real logs plus X\'s twins; '
           'X alone = twins only. Mis = Mistral, G-f = graph-first GPT. $\\downarrow$ = lower is better. '
           '-- = not saved for the graph-first run (needs the raw scores).}',
           '\\label{tab:metrics}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.1pt}',
           '\\begin{tabular}{@{}l' + 'c' * 5 + '|' + 'c' * 4 + '||' + 'c' * 5 + '|' + 'c' * 4 + '@{}}', '\\toprule',
           ' & \\multicolumn{9}{c||}{Word-based detectors (LR / RF / XGBoost)} & \\multicolumn{9}{c}{Graph detector (GraphSAGE)} \\\\',
           ' & \\multicolumn{5}{c|}{Real + twins} & \\multicolumn{4}{c||}{Twins only} & \\multicolumn{5}{c|}{Real + twins} & \\multicolumn{4}{c}{Twins only} \\\\',
           'Metric & ' + head + ' & ' + head + ' \\\\', '\\midrule']
    for key, name in ROWS:
        vals = []
        for det in ('LR/RF/XGB', 'graph'):
            vals += [S.loc[(det, c), key] if (det, c) in S.index and key in S else np.nan for c, _ in COLS]
        out.append(f'{name} & ' + ' & '.join(cell(v) for v in vals) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(out)


print(table())
