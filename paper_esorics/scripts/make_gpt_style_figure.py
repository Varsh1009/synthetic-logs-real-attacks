"""Draw the 'why GPT's twins differ' figure from saved results.

Usage: python make_gpt_style_figure.py --results ../../final_results --out ../figures [--font-dir DIR]
Reads structure_aware/why_gpt_output.txt (empty command lines), structure_aware/structured_results.json
(placeholders) and recomputed_rq1_overlap_and_bias.json (muuid command word).
"""
import argparse, io, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--out', required=True); ap.add_argument('--font-dir')
a = ap.parse_args(); RES, OUT = Path(a.results), Path(a.out)
family = 'sans-serif'
if a.font_dir:
    for fp in Path(a.font_dir).glob('texgyreheros-*.otf'): font_manager.fontManager.addfont(str(fp))
    family = 'TeX Gyre Heros'
plt.rcParams.update({'font.family': family, 'font.size': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 6.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'axes.grid.axis': 'y',
                     'axes.titleweight': 'bold', 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
C = {'Real': '#1f5fbf', 'Mistral': '#e07b28', 'Qwen': '#2a9d6a', 'GPT': '#8a4fbf'}
NAMES = ['Real', 'Mistral', 'Qwen', 'GPT']

txt = (RES / 'structure_aware' / 'why_gpt_output.txt').read_text().splitlines()[:9]
st = pd.read_csv(io.StringIO('\n'.join(' '.join(l.split()) for l in txt)), sep=' ')
st = st.set_index(['source', 'part'])
empty = [100 * st.loc[(n.lower() if n == 'Real' else n, 'benign'), 'empty_cmd'] for n in NAMES]
fpr = json.load(open(RES / 'structure_aware' / 'structured_results.json'))['fingerprints']
plc = [0.0] + [100 * fpr[k] for k in ['Mistral 7B', 'Qwen 2.5 7B', 'GPT-4.1-mini']]
cw = json.load(open(RES / 'recomputed_rq1_overlap_and_bias.json'))['command_words']
key = {'Real': 'Real', 'Mistral': 'Mistral 7B', 'Qwen': 'Qwen 2.5 7B', 'GPT': 'GPT-4.1-mini'}
mu_n = [100 * cw[f'{key[n]} normal']['muuid'] for n in NAMES]
mu_a = [100 * cw[f'{key[n]} attack']['muuid'] for n in NAMES]

fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.55), gridspec_kw={'width_ratios': [1, 1, 1.6]})
def bars(axis, vals, title):
    b = axis.bar(range(4), vals, color=[C[n] for n in NAMES], width=.66)
    for r, v in zip(b, vals):
        axis.text(r.get_x() + r.get_width() / 2, v + 2, f'{v:.0f}' if v >= 1 or v == 0 else f'{v:.1f}', ha='center', va='bottom', fontsize=6.3)
    axis.set_xticks(range(4), ['Real', 'Mis.', 'Qwen', 'GPT']); axis.set_ylim(0, 112); axis.text(-0.02, 1.02, title[:3], transform=axis.transAxes, ha='right', va='bottom', fontsize=7, fontweight='bold')
bars(ax[0], empty, '(a) Empty command lines (normal)'); ax[0].set_ylabel('% of windows', fontsize=6.5)
bars(ax[1], plc, '(b) Placeholders (normal)')
x = range(4); wd = .38
b1 = ax[2].bar([i - wd / 2 for i in x], mu_n, wd, color=[C[n] for n in NAMES], alpha=.45, label='normal')
b2 = ax[2].bar([i + wd / 2 for i in x], mu_a, wd, color=[C[n] for n in NAMES], label='attack')
for r, v in list(zip(b1, mu_n)) + list(zip(b2, mu_a)):
    ax[2].text(r.get_x() + r.get_width() / 2, v + 2, f'{v:.0f}', ha='center', va='bottom', fontsize=5)
ax[2].set_xticks(list(x), ['Real', 'Mis.', 'Qwen', 'GPT']); ax[2].set_ylim(0, 112)
ax[2].text(3.55, 104, 'light: normal\ndark: attack', fontsize=6.3, ha='right', va='top')
ax[2].text(-0.02, 1.02, '(c)', transform=ax[2].transAxes, ha='right', va='bottom', fontsize=7, fontweight='bold')
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / 'gpt_style.pdf'); print(dict(empty=empty, placeholders=plc, muuid_normal=mu_n, muuid_attack=mu_a))
