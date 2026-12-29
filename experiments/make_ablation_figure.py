#!/usr/bin/env python3
"""Summarise experiments/shortcut_ablation.py and draw its figure.

Averaging as everywhere else: seeds first, then the three classifiers with equal weight, then the six rounds.
Writes final_results/ablation/shortcut_summary.json and paper_esorics/figures/shortcut_ablation.pdf

    python experiments/make_ablation_figure.py
"""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'final_results', 'ablation')
d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(A, 'shortcut_rows*.csv'))], ignore_index=True)
m = d.groupby(['generator', 'variant', 'detector', 'fold'])[['AUPRC', 'FPR', 'recall_at_1pct_FPR', 'FAR_own_twins']].mean() \
     .groupby(['generator', 'variant', 'fold']).mean() \
     .groupby(['generator', 'variant']).mean()
runs = d.groupby(['generator', 'variant']).size()
json.dump({'per_generator_variant': {f'{g} | {v}': {**m.loc[(g, v)].to_dict(), 'runs': int(runs[(g, v)])} for g, v in m.index}},
          open(os.path.join(A, 'shortcut_summary.json'), 'w'), indent=1)

GENS = ['real', 'Real seeds', 'Mistral 7B', 'Foundation-Sec 8B', 'Qwen 2.5 7B', 'Qwen 2.5 72B', 'GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini']
GLAB = ['Real, all', 'Real seeds', 'Mistral 7B', 'Foundation-Sec', 'Qwen 7B', 'Qwen 72B', 'GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini']
VARS = [('original', 'as\nis'), ('muuid_fixed', 'muuid\nadded'), ('no_placeholders', 'no\nplaceh.'),
        ('no_cmd_words', 'no cmd\nwords'), ('real_vocab', 'real\nwords'), ('only_proc', 'pro-\ngrams'),
        ('only_cmd', 'cmd\nwords'), ('only_file', 'files'), ('only_net', 'net-\nwork')]
F = np.array([[100 * m.loc[(g, v), 'FPR'] if (g, v) in m.index else np.nan for v, _ in VARS] for g in GENS])

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7, 'xtick.labelsize': 5.9, 'ytick.labelsize': 6.8,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.8, 2.45), gridspec_kw={'width_ratios': [3.4, 1], 'wspace': 0.08})
ax.imshow(np.nan_to_num(F), cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(F.shape[0]):
    for j in range(F.shape[1]):
        if np.isnan(F[i, j]):                 # twin-side fixes do not apply to real logs
            ax.text(j, i, '\u2013', ha='center', va='center', fontsize=6, color='#888888'); continue
        ax.text(j, i, f'{F[i, j]:.0f}' if F[i, j] >= 1 else f'{F[i, j]:.1f}', ha='center', va='center', fontsize=6,
                color='white' if F[i, j] > 55 else '#222222')
ax.set_xticks(range(len(VARS)), [l for _, l in VARS]); ax.set_yticks(range(len(GENS)), GLAB)
ax.text(6.5, 10.1, 'only this part of the log', ha='center', fontsize=6.2, color='#555555')
ax.axhline(1.5, color='#888888', lw=0.6); ax.axvline(0.5, color='white', lw=2); ax.axvline(2.5, color='white', lw=2)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.text(-0.02, 1.03, '(a)', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
ax.text(1.5, -0.8, 'twins edited', ha='center', fontsize=6, color='#555555')
ax.text(5.5, -0.8, 'detector limited', ha='center', fontsize=6, color='#555555')

# (b) twins supply only attacks, normal windows are real: false alarms on real normal vs on the twins' own normal windows
y = np.arange(len(GENS))
own = [100 * m.loc[(g, 'real_normal'), 'FAR_own_twins'] if g not in ('real', 'Real seeds') else np.nan for g in GENS]
real = [100 * m.loc[(g, 'real_normal'), 'FPR'] if g not in ('real', 'Real seeds') else np.nan for g in GENS]
bx.barh(y, own, height=0.6, color='#1f77b4')
for yi, v, r in zip(y, own, real):
    if not np.isnan(v): bx.text(v + 2, yi, f'{v:.0f}', va='center', fontsize=6)
bx.set_ylim(len(GENS) - 0.5, -0.5); bx.set_yticks([]); bx.set_xlim(0, 115); bx.set_xticks([0, 50, 100])
bx.spines[['top', 'right']].set_linewidth(0.6); bx.spines['left'].set_linewidth(0.6); bx.spines['bottom'].set_linewidth(0.6)
bx.set_xlabel('Own normal twins\nflagged (%)', fontsize=6.6)
bx.text(-0.02, 1.03, '(b)', transform=bx.transAxes, ha='right', va='bottom', fontsize=7)
fig.savefig(os.path.join(ROOT, 'paper_esorics', 'figures', 'shortcut_ablation.pdf'))
print(pd.DataFrame(F, index=GLAB, columns=[v for v, _ in VARS]).round(1).to_string())
print('real_normal: real FPR', np.round(real, 2), 'own-twin flags', np.round(own, 1))
