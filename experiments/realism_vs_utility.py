#!/usr/bin/env python3
"""Experiment: do the usual realism scores predict whether twins make good training data?

For every generator we have (a) realism scores of the kind other work reports (share of twins that pass
a consistency checker, overlap with real normal windows, parent-child chain overlap, how well a classifier
separates twins from real windows) and (b) what a detector trained on the twins does on real test data
(AUPRC and false alarms on real normal windows). We report Spearman rank correlations with an exact
permutation p-value (all orderings; n is 8 or 9, so this is descriptive, not a strong test).

Writes final_results/realism_vs_utility.json and paper_esorics/figures/realism_utility.pdf

    python experiments/realism_vs_utility.py
"""
import itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'final_results')
rq = json.load(open(os.path.join(RES, 'bigger_models_rq12.json')))
sa = json.load(open(os.path.join(RES, 'structure_aware', 'structured_results.json')))
sm = pd.read_csv(os.path.join(RES, 'full_metrics', 'summary.csv')).set_index(['detector', 'train_on'])

GENS = ['Mistral 7B', 'Qwen 2.5 7B', 'Qwen 2.5 72B', 'GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini', 'GPT-4.1-mini + judge', 'GPT-5-mini + agents 2', 'Foundation-Sec 8B']
rows = []
for g in GENS:
    r = rq[g]
    rows.append(dict(generator=g, checker_pass=r['checker_clean'], overlap=r['jaccard_normal'],
                     chain=r['chain_overlap'], c2st_attack_only=r['c2st_auc']['attack only'],
                     words_AUPRC=sm.loc[('LR/RF/XGB', g), 'AUPRC'], graph_AUPRC=sm.loc[('graph', g), 'AUPRC'],
                     words_FPR=sm.loc[('LR/RF/XGB', g), 'FPR']))
# graph-first GPT-4.1-mini twins: realism scores from the structure-aware run, detector scores from the rerun
gf = 'GPT-4.1-mini graph-first'
ck = {c['model']: c for c in sa['checker']}['GPT-4.1-mini + graph']
ch = {c['model']: c for c in sa['chain']}['GPT-4.1-mini + graph']
rows.append(dict(generator=gf, checker_pass=ck['clean'] / ck['n'], overlap=np.nan, chain=ch['chain_jaccard'],
                 c2st_attack_only=sa['c2st']['GPT-4.1-mini + graph']['attack_only'],
                 words_AUPRC=sm.loc[('LR/RF/XGB', gf), 'AUPRC'], graph_AUPRC=sm.loc[('graph', gf), 'AUPRC'],
                 words_FPR=sm.loc[('LR/RF/XGB', gf), 'FPR']))
df = pd.DataFrame(rows)


def exact_spearman(x, y):
    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
    rho = spearmanr(x, y).statistic
    # Spearman = Pearson on ranks, so all orderings can be scored with one matrix product
    rx, ry = rankdata(x), rankdata(y); rx = (rx - rx.mean()) / rx.std(); ry = (ry - ry.mean()) / ry.std()
    perms = np.array(list(itertools.permutations(ry))) @ rx / len(rx)
    return float(rho), float(np.mean(np.abs(perms) >= abs(rho) - 1e-9)), int(ok.sum())


out = {'per_generator': df.to_dict(orient='records'), 'spearman': {}}
for real_m in ['checker_pass', 'overlap', 'chain', 'c2st_attack_only']:
    for use_m in ['words_AUPRC', 'graph_AUPRC', 'words_FPR']:
        rho, p, n = exact_spearman(df[real_m].values.astype(float), df[use_m].values.astype(float))
        out['spearman'][f'{real_m} vs {use_m}'] = dict(rho=rho, p_exact=p, n=n)
json.dump(out, open(os.path.join(RES, 'realism_vs_utility.json'), 'w'), indent=1)
for k, v in out['spearman'].items():
    print(f"{k:38s} rho {v['rho']:+.2f}  p {v['p_exact']:.2f}  n {v['n']}")

# ---------- figure: realism score (x) vs detector AUPRC on real attacks (y) ----------
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 0.6,
                     'axes.grid': False, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
COL = {'Mistral 7B': '#ff7f0e', 'Qwen 2.5 7B': '#2ca02c', 'Qwen 2.5 72B': '#2ca02c', 'GPT-4.1-mini': '#d62728',
       'GPT-4.1': '#d62728', 'GPT-5-mini': '#d62728', gf: '#d62728', 'Foundation-Sec 8B': '#9467bd', 'GPT-4.1-mini + judge': '#d62728', 'GPT-5-mini + agents 2': '#d62728'}
SHORT = {'Mistral 7B': 'Mistral', 'Qwen 2.5 7B': 'Qwen 7B', 'Qwen 2.5 72B': 'Qwen 72B', 'GPT-4.1-mini': '4.1-mini',
         'GPT-4.1': 'GPT-4.1', 'GPT-5-mini': 'GPT-5-mini', gf: 'graph-first', 'Foundation-Sec 8B': 'Found.-Sec', 'GPT-4.1-mini + judge': '+ judge', 'GPT-5-mini + agents 2': '+ agents'}
OFF = {'Qwen 2.5 72B': (0, 9, 'center'), 'GPT-4.1': (0, -9, 'center'), 'GPT-4.1-mini': (0, -9, 'center'),
       'Qwen 2.5 7B': (-3, 1, 'right'), 'GPT-5-mini': (3, -1, 'left'), 'Mistral 7B': (0, -13, 'center'), gf: (0, 5, 'center'), 'GPT-4.1-mini + judge': (4, -1, 'left'), 'Foundation-Sec 8B': (5, 5, 'center')}
REAL = {'words': sm.loc[('LR/RF/XGB', 'real'), 'AUPRC'], 'graph': sm.loc[('graph', 'real'), 'AUPRC']}
# same real windows as the twins (size and attack share matched)
CTRL = {'words': sm.loc[('LR/RF/XGB', 'Real seeds'), 'AUPRC'], 'graph': sm.loc[('graph', 'Real seeds'), 'AUPRC']}
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.15), gridspec_kw={'wspace': 0.3})
for ax, (xm, xl), tag in zip(axes, [('checker_pass', 'Twins passing the checker (%)'),
                                    ('chain', 'Attack-chain overlap with real')], ['(a', '(b']):
    for r in df.itertuples():
        x = getattr(r, xm) * (100 if xm == 'checker_pass' else 1)
        ax.plot([x, x], [r.words_AUPRC, r.graph_AUPRC], color='#cccccc', lw=0.8, zorder=1)
        ax.scatter([x], [r.words_AUPRC], s=16, color=COL[r.generator], zorder=3)
        ax.scatter([x], [r.graph_AUPRC], s=16, facecolor='white', edgecolor=COL[r.generator], lw=1, zorder=3)
        if xm == 'checker_pass' or r.generator == gf:
            dx, dy, ha = OFF.get(r.generator, (3, 3, 'left')) if xm == 'checker_pass' else (-3, 4, 'right')
            ax.annotate(SHORT[r.generator], (x, r.words_AUPRC if dy < -5 else r.graph_AUPRC), xytext=(dx, dy), textcoords='offset points',
                        fontsize=5.6, color='#444444', ha=ha)
    ax.axhline(REAL['words'], color='#1f77b4', lw=0.8); ax.axhline(REAL['graph'], color='#1f77b4', lw=0.8, ls='--')
    ax.axhline(CTRL['words'], color='#aec7e8', lw=0.8); ax.axhline(CTRL['graph'], color='#aec7e8', lw=0.8, ls='--')
    ax.set_ylim(0, 1); ax.set_xlabel(xl)
    if xm == 'checker_pass': ax.set_xlim(4, 88)
    ax.text(-0.02, 1.03, tag + ')', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
axes[0].set_ylabel('AUPRC on real attacks')
axes[0].text(6, REAL['graph'] + 0.03, 'all real logs', color='#1f77b4', fontsize=6)
axes[0].text(6, CTRL['graph'] + 0.02, 'same real windows', color='#5b8db8', fontsize=6)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker='o', ls='', color='#555555', ms=4, label='word-based detector'),
                    Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', ms=4, label='graph detector')],
           ncol=2, fancybox=False, edgecolor='0.6', framealpha=1, loc='lower center', bbox_to_anchor=(0.5, 0.97), fontsize=6.3)
fig.savefig(os.path.join(ROOT, 'paper_esorics', 'figures', 'realism_utility.pdf'))
print('wrote figure')
