#!/usr/bin/env python3
"""Figure 1 (compact version): one real attack row, its twin, and how both are used.

The two log lines are copied from the data, not invented:
  real : seed window h1_m4_0719_2250 (ATLASv2), proc_json, t = 78.3
  twin : Qwen 2.5 72B twin of that seed (condition BM), proc, t = 3.2

    python paper_esorics/scripts/make_pipeline_strip.py --out paper_esorics/figures
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'figures'))
a = ap.parse_args()
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01})

REAL, TWIN, DET, TEST = '#3a3a3a', '#2f6db3', '#6b5b9a', '#3a3a3a'
BAD = '#c0392b'
W, H = 4.8, 1.05
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')


def panel(x, w, step, title, edge, fill):
    ax.add_patch(FancyBboxPatch((x, 0.06), w, 0.86, boxstyle='round,pad=0,rounding_size=0.04',
                                fc=fill, ec=edge, lw=0.7))
    ax.text(x + 0.07, 0.83, f'{step}', fontsize=6.4, weight='bold', color='white', va='center', ha='center',
            bbox=dict(boxstyle='circle,pad=0.18', fc=edge, ec='none'))
    ax.text(x + 0.16, 0.83, title, fontsize=6.4, weight='bold', color=edge, va='center')


def arrow(x0, x1, y=0.49, label=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=7, lw=0.8, color='#555555'))
    if label:
        ax.text((x0 + x1) / 2, y + 0.06, label, fontsize=5, color='#555555', ha='center', va='bottom')


MONO = dict(family='DejaVu Sans Mono', fontsize=4.9, va='center')

# 1 real window
panel(0.02, 1.62, 1, 'Real window (ATLASv2)', REAL, '#f3f3f3')
ax.text(0.10, 0.64, 'parent  -', color=REAL, **MONO)
ax.text(0.10, 0.52, 'process winword.exe', color=REAL, **MONO)
ax.text(0.10, 0.40, 'cmd     /n downloads\\m4\\msf.rtf', color=REAL, **MONO)
ax.text(0.10, 0.18, '2-minute window, label: attack', fontsize=5, color='#555555', va='center')

arrow(1.66, 1.92, label='LLM')

# 2 twin
panel(1.94, 1.62, 2, 'Twin (Qwen 2.5 72B)', TWIN, '#e8f0fa')
ax.text(2.02, 0.64, 'parent', color=TWIN, **MONO)
ax.text(2.02 + 0.32, 0.64, 'malicious_document.docx', color=BAD, weight='bold', **MONO)
ax.text(2.02, 0.52, 'process winword.exe', color=TWIN, **MONO)
ax.text(2.02, 0.40, 'cmd     (empty)', color=TWIN, **MONO)
ax.text(2.02, 0.18, 'same seed, same label', fontsize=5, color='#555555', va='center')

arrow(3.58, 3.76, label='train')

# 3 detector + 4 real test
x = 3.78
panel(x, 1.0, 3, 'Detector', DET, '#efebf7')
ax.text(x + 0.08, 0.62, 'TF-IDF (LR, RF, XGB)', fontsize=5, color=DET, va='center')
ax.text(x + 0.08, 0.51, 'or GraphSAGE', fontsize=5, color=DET, va='center')
ax.text(x + 0.08, 0.36, 'tested on real logs', fontsize=5, color='#222222', va='center', weight='bold')
ax.text(x + 0.08, 0.26, 'of an exploit it', fontsize=5, color='#222222', va='center')
ax.text(x + 0.08, 0.16, 'has not seen', fontsize=5, color='#222222', va='center')

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'pipeline_strip.pdf'); fig.savefig(out / 'pipeline_strip.png', dpi=300)
print('wrote', out / 'pipeline_strip.pdf')
