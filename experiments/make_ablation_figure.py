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
GLAB = ['All real windows', 'Real seed windows', 'Mistral 7B', 'Foundation-Sec 8B', 'Qwen 2.5 7B',
        'Qwen 2.5 72B', 'GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini']
# only the changes the text discusses; the others stay in shortcut_summary.json
VARS = [('original', 'As\nwritten'), ('muuid_fixed', '"muuid"\nadded'), ('no_placeholders', 'Place-\nholders\nremoved'),
        ('real_vocab', 'Only\nwords of\nreal logs'), ('only_proc', 'Only\nprogram\nnames')]
F = np.array([[100 * m.loc[(g, v), 'FPR'] if (g, v) in m.index else np.nan for v, _ in VARS] for g in GENS])

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 6.6, 'xtick.labelsize': 5.9, 'ytick.labelsize': 6.4,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
fig, ax = plt.subplots(figsize=(2.75, 2.05))
ax.imshow(np.nan_to_num(F), cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(F.shape[0]):
    for j in range(F.shape[1]):
        if np.isnan(F[i, j]):                 # twin-side changes do not apply to real logs
            ax.text(j, i, '\u2013', ha='center', va='center', fontsize=6.5, color='#888888'); continue
        ax.text(j, i, f'{F[i, j]:.0f}%' if F[i, j] >= 1 else f'{F[i, j]:.2f}%', ha='center', va='center', fontsize=5.9,
                color='white' if F[i, j] > 55 else '#222222')
ax.set_xticks(range(len(VARS)), [l for _, l in VARS]); ax.set_yticks(range(len(GENS)), GLAB)
ax.xaxis.tick_top()
ax.axhline(1.5, color='#555555', lw=0.8); ax.axvline(0.5, color='white', lw=2.5); ax.axvline(2.5, color='white', lw=2.5)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.text(1.5, -2.55, 'Change to twins', ha='center', fontsize=6.1, color='#333333')
ax.text(3.5, -2.55, 'Change to detector', ha='center', fontsize=6.1, color='#333333')
ax.set_ylabel('Detector trained on', fontsize=6.4)
fig.savefig(os.path.join(ROOT, 'paper_esorics', 'figures', 'shortcut_ablation.pdf'))
fig.savefig('/private/tmp/claude-501/s/047381541850/scratchpad/shortcut_preview.png', dpi=220)
print(pd.DataFrame(F, index=GLAB, columns=[v for v, _ in VARS]).round(1).to_string())
own = [100 * m.loc[(g, 'real_normal'), 'FAR_own_twins'] for g in GENS[2:]]
print('real_normal: own-twin flags', np.round(own, 1))
