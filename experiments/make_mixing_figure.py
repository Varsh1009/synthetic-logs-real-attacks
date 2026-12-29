#!/usr/bin/env python3
"""Summarise experiments/mixing_ratio.py and draw its figure.

Runs are averaged inside a round, then over the six rounds. Every mixing level is compared with f = 0 (real logs
only) round by round: mean difference, 95% t-interval, rounds won, Wilcoxon p and Benjamini-Hochberg p (one family
per generator: its five non-zero mixing levels).
Writes final_results/ablation/mixing_summary.csv and paper_esorics/figures/mixing_ratio.pdf

    python experiments/make_mixing_figure.py
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'evaluation'))
from summarize import bh_adjust, ci_half

A = os.path.join(ROOT, 'final_results', 'ablation')
d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(A, 'mixing_rows_*.csv'))], ignore_index=True)
key = ['generator', 'factor', 'fold', 'detector', 'seed']
assert not d.duplicated(key).any(), 'duplicate rows'
n = d.groupby(['generator', 'factor']).size()
assert (n == 30).all(), f'incomplete sweep:\n{n[n != 30]}'          # 6 rounds x 5 runs

r = d.groupby(['generator', 'factor', 'fold', 'detector'])[['AUPRC', 'FPR', 'recall_at_1pct_FPR', 'MCC', 'synthetic_share']].mean() \
     .groupby(['generator', 'factor', 'fold']).mean()        # seeds first, then the three classifiers with equal weight
rows = []
for g in r.index.get_level_values(0).unique():
    base = r.loc[(g, 0.0)]
    for f in sorted(r.loc[g].index.get_level_values(0).unique()):
        x = r.loc[(g, f)]; diff = x.AUPRC - base.AUPRC
        row = dict(generator=g, factor=f, synthetic_share=x.synthetic_share.mean(), AUPRC=x.AUPRC.mean(), FPR=x.FPR.mean(),
                   recall_at_1pct_FPR=x.recall_at_1pct_FPR.mean(), MCC=x.MCC.mean(), diff_vs_real=diff.mean())
        if f > 0:
            h = ci_half(diff)
            row.update(ci_low=diff.mean() - h, ci_high=diff.mean() + h, rounds_better=int((diff > 0).sum()), p_wilcoxon=wilcoxon(diff).pvalue)
        rows.append(row)
s = pd.DataFrame(rows)
s['p_bh'] = np.nan
for g, i in s[s.factor > 0].groupby('generator').groups.items():
    s.loc[i, 'p_bh'] = bh_adjust(s.loc[i, 'p_wilcoxon'].values)
s.to_csv(os.path.join(A, 'mixing_summary.csv'), index=False)
pd.set_option('display.width', 220); print(s.round(3).to_string(index=False))

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 0.6, 'axes.grid': False,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'axes.grid.axis': 'y',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
ST = {'Mistral 7B': ('#ff7f0e', 'D', '-'), 'Qwen 2.5 7B': ('#2ca02c', 's', '-'), 'Qwen 2.5 72B': ('#2ca02c', 's', '--'),
      'GPT-4.1-mini': ('#d62728', '^', '-'), 'GPT-4.1': ('#d62728', '^', '--'), 'GPT-5-mini': ('#d62728', '*', ':')}
fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.75), gridspec_kw={'wspace': 0.38})
for ax, col, k, lab, tag in [(axes[0], 'AUPRC', 1, 'AUPRC', '(a)'), (axes[1], 'FPR', 100, 'False alarms, real normal (%)', '(b)')]:
    for g, (c, mk, ls) in ST.items():
        x = s[s.generator == g]
        ax.plot(100 * x.synthetic_share, k * x[col], color=c, marker=mk, ls=ls, ms=3, lw=1, label=g.replace(' 2.5', ''),
                mfc=c if ls == '-' else 'white', mew=0.8)
    ax.set_xlabel('Twins in the training set (%)'); ax.set_ylabel(lab)
    ax.text(-0.02, 1.03, tag, transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
axes[0].set_ylim(0, 1); axes[1].set_ylim(0, None)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 0.97), handlelength=1.8, columnspacing=0.9)
fig.savefig(os.path.join(ROOT, 'paper_esorics', 'figures', 'mixing_ratio.pdf'))
