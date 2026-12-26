"""Figure: smaller vs larger generator of the same family (GPT-4.1-mini -> GPT-4.1, Qwen 2.5 7B -> 72B).

Usage: python make_bigger_figure.py --results ../../final_results --out ../figures
Reads final_results/bigger_models_rq12.json (checker) and final_results/full_metrics/summary.csv
(AUPRC and false alarms on real normal windows). No number is typed in by hand.
"""
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); RES = Path(a.results); OUT = Path(a.out)

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7.5, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'axes.axisbelow': True, 'axes.grid.axis': 'y', 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
C = {'real': '#1f5fbf', 'qwen': '#2a9d6a', 'gpt': '#8a4fbf'}
FAM = {'gpt': ('GPT-4.1-mini', 'GPT-4.1'), 'qwen': ('Qwen 2.5 7B', 'Qwen 2.5 72B')}
NAME = {'gpt': 'GPT', 'qwen': 'Qwen'}

rq = json.load(open(RES / 'bigger_models_rq12.json'))
sm = pd.read_csv(RES / 'full_metrics' / 'summary.csv').set_index(['detector', 'train_on'])
DET = {'words': 'LR/RF/XGB', 'graph': 'graph'}
STYLE = {'words': dict(ls='-', marker='o'), 'graph': dict(ls='--', marker='s')}

fig, axes = plt.subplots(1, 3, figsize=(4.8, 1.75), gridspec_kw={'wspace': 0.55})
X = [0, 1]

def tag(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, ha='right', va='bottom', fontsize=7, fontweight='bold')

def endlabel(ax, y, s, col, dy=0):
    ax.text(1.08, y + dy, s, color=col, fontsize=6.2, va='center', ha='left', clip_on=False)

# (a) share of twins the checker passes
ax = axes[0]
for f, (s, l) in FAM.items():
    v = [100 * rq[s]['checker_clean'], 100 * rq[l]['checker_clean']]
    ax.plot(X, v, color=C[f], lw=1.1, ms=3.4, marker='o', mfc='white', mew=1)
    ax.plot([1], [v[1]], 'o', color=C[f], ms=3.4)
    endlabel(ax, v[1], NAME[f], C[f], dy=3 if f == 'gpt' else -3)
ax.set_ylim(0, 80); ax.set_ylabel('Twins passing checker (%)')
tag(ax, '(a)')

# (b) AUPRC on real test windows
ax = axes[1]
for d in DET:
    r = sm.loc[(DET[d], 'real'), 'AUPRC']
    ax.axhline(r, color=C['real'], lw=0.8, ls=STYLE[d]['ls'], zorder=1)
ax.text(0.5, sm.loc[('graph', 'real'), 'AUPRC'] + 0.03, 'trained on real logs', color=C['real'],
        fontsize=6.2, ha='center', va='bottom')
for f, (s, l) in FAM.items():
    for d in DET:
        v = [sm.loc[(DET[d], s), 'AUPRC'], sm.loc[(DET[d], l), 'AUPRC']]
        ax.plot(X, v, color=C[f], lw=1.1, ms=3.2, mfc='white', mew=1, **STYLE[d])
        ax.plot([1], [v[1]], STYLE[d]['marker'], color=C[f], ms=3.2)
ax.set_ylim(0, 1); ax.set_ylabel('AUPRC')
tag(ax, '(b)')

# (c) false alarms on real normal windows
ax = axes[2]
for f, (s, l) in FAM.items():
    for d in DET:
        v = [100 * sm.loc[(DET[d], s), 'FPR'], 100 * sm.loc[(DET[d], l), 'FPR']]
        ax.plot(X, v, color=C[f], lw=1.1, ms=3.2, mfc='white', mew=1, **STYLE[d])
        ax.plot([1], [v[1]], STYLE[d]['marker'], color=C[f], ms=3.2)
        if f == 'gpt':
            endlabel(ax, v[1], f'{v[1]:.0f}%' if v[1] >= 10 else f'{v[1]:.1f}%', C[f])
ax.set_ylim(0, 70); ax.set_ylabel('False alarms, real normal (%)')
tag(ax, '(c)')

for ax in axes:
    ax.set_xticks(X, ['smaller', 'larger']); ax.set_xlim(-0.25, 1.25)

from matplotlib.lines import Line2D
h = [Line2D([], [], color=C['gpt'], lw=1.1, label='GPT-4.1-mini \u2192 GPT-4.1'),
     Line2D([], [], color=C['qwen'], lw=1.1, label='Qwen 2.5 7B \u2192 72B'),
     Line2D([], [], color='#555555', lw=1.1, marker='o', ms=3, label='word-based detector'),
     Line2D([], [], color='#555555', lw=1.1, ls='--', marker='s', ms=3, label='graph detector')]
fig.legend(handles=h, ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 0.98),
           handlelength=2.2, columnspacing=1.0, fontsize=6.2)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / 'bigger_models.pdf')
print('wrote', OUT / 'bigger_models.pdf')
