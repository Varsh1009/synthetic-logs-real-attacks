#!/usr/bin/env python3
"""Figure 1: workflow of one test round (real logs -> twins -> training and test sets -> analysis).

Drawn with matplotlib boxes and arrows so the figure can be changed and rebuilt like the other figures.
Numbers in the boxes come from Sect. 4 and 5 of the paper (and final_results/); change them here if those change.

    python paper_esorics/scripts/make_pipeline_figure.py --out paper_esorics/figures
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'figures'))
a = ap.parse_args()
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

# one colour pair (fill, edge) per stage, as in the column headers
PURPLE, YELLOW, BLUE, PEACH, GREY = ('#ece6f6', '#6b5b9a'), ('#fbf1c7', '#9c8526'), ('#e3edf8', '#3d6c9c'), ('#fae3d6', '#a35d3c'), ('#f1f1f1', '#777777')
INK, LINE = '#222222', '#555555'
TS, LS, DY = 5.3, 4.7, 0.078         # title size, line size (pt), line spacing (inch)

W, H = 4.85, 2.30
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')


def box(x, y, w, h, title, lines=(), col=BLUE, stack=False, dashed=False):
    """Rounded box centred at (x, y); a stacked box (two sheets) marks a set of windows."""
    fill, edge = col
    if stack:
        ax.add_patch(FancyBboxPatch((x - w / 2 + 0.03, y - h / 2 - 0.03), w, h, boxstyle='round,pad=0,rounding_size=0.025',
                                    fc=fill, ec=edge, lw=0.5, zorder=1))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.025', fc=fill, ec=edge,
                                lw=0.5, ls=(0, (3, 2)) if dashed else '-', zorder=2))
    n = len(lines) + 1; top = y + (n - 1) * DY / 2
    ax.text(x, top, title, ha='center', va='center', fontsize=TS, weight='bold', color=INK, zorder=3)
    for i, t in enumerate(lines):
        ax.text(x, top - (i + 1) * DY, t, ha='center', va='center', fontsize=LS, color=INK, zorder=3)


def note(x, y, t, ha='center'):
    ax.text(x, y, t, ha=ha, va='center', fontsize=LS - 0.2, color='#555555', zorder=4)


def path(pts, dashed=False):
    """Polyline through pts with an arrow head at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=LINE, lw=0.5, ls=(0, (3, 2)) if dashed else '-', zorder=0, solid_capstyle='butt')
    ax.annotate('', xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle='-|>,head_length=0.3,head_width=0.15', color=LINE, lw=0.5,
                                                              shrinkA=0, shrinkB=0), zorder=0)


X1, X2, X3, X4, BW = 0.62, 1.78, 2.96, 4.30, 0.80
for x, t in [(X1, '1 Real logs'), (X2, '2 Twin generation'), (X3, '3 Training and testing'), (X4, '4 Analysis')]:
    ax.text(x, 2.22, t, ha='center', va='center', fontsize=5.9, weight='bold', color=INK)

# 1 real logs
box(X1, 1.92, BW, 0.30, 'ATLASv2', ['Sysmon + Security', '2 hosts, 6 days'], PURPLE)
box(X1, 1.42, BW, 0.30, 'Two-minute windows', ['6,139 windows', 'names masked'], PURPLE, stack=True)
box(X1, 0.92, BW, 0.30, 'Labels by code', ['68 attack', '6,032 normal'], PURPLE)
path([(X1, 1.77), (X1, 1.57)]); path([(X1, 1.27), (X1, 1.07)])

# 2 twin generation
box(X2, 1.92, BW, 0.30, 'Seed windows', ['582 seeds from', '516 windows'], YELLOW, stack=True)
box(X2, 1.45, BW, 0.30, 'Prompt', ['one real window', 'label, exploit, stage'], YELLOW)
ax.add_patch(Polygon([(X2, 1.18), (X2 + 0.44, 0.98), (X2, 0.78), (X2 - 0.44, 0.98)], closed=True, fc=YELLOW[0], ec=YELLOW[1], lw=0.5, zorder=2))
ax.text(X2, 1.02, '7 LLMs', ha='center', va='center', fontsize=TS, weight='bold', color=INK, zorder=3)
ax.text(X2, 0.94, '+ judge, agents, graph', ha='center', va='center', fontsize=LS - 0.9, color=INK, zorder=3)
box(X2, 0.50, BW, 0.30, 'Twins', ['582 per generator', 'same label as seed'], YELLOW, stack=True)
path([(X2, 1.77), (X2, 1.60)]); path([(X2, 1.30), (X2, 1.18)]); path([(X2, 0.78), (X2, 0.65)])
path([(X1 + BW / 2, 0.92), (1.17, 0.92), (1.17, 1.92), (X2 - BW / 2, 1.92)]); note(1.20, 1.60, 'sample', ha='left')

# 3 training and testing
box(X3, 1.88, BW + 0.08, 0.38, 'Training sets', ['All real · Real seeds', 'Twins · Real + twins', 'Real + copies of seeds'], BLUE, stack=True)
box(X3, 1.25, BW + 0.08, 0.30, 'Detectors', ['TF-IDF: LR, RF, XGBoost', 'GraphSAGE'], BLUE)
box(X3, 0.62, BW + 0.08, 0.30, 'Test set (real only)', ['held-out exploit group', '6–18 attack windows'], GREY, dashed=True)
path([(X3, 1.66), (X3, 1.40)]); path([(X3, 0.77), (X3, 1.10)])
path([(X2 + BW / 2 + 0.03, 0.50), (2.38, 0.50), (2.38, 1.95), (X3 - 0.44, 1.95)]); note(2.35, 1.20, 'twins', ha='right')
path([(X1, 0.77), (X1, 0.14), (X3, 0.14), (X3, 0.47)]); note(1.78, 0.08, 'real windows')
path([(2.46, 0.14), (2.46, 1.80), (X3 - 0.44, 1.80)]); note(2.49, 1.05, 'other five', ha='left'); note(2.49, 0.98, 'groups', ha='left')
note(X3 + 0.04, 0.30, 'held-out group', ha='left')

# 4 analysis
rq = [('RQ1 Fidelity', ['real or twin?', 'classifier']), ('RQ2 Structure', ['parent–child links', 'checker']),
      ('RQ3 Detection', ['AUPRC on', 'real attacks']), ('RQ4 False alarms', ['real vs own', 'normal twins']),
      ('RQ5 Generators', ['larger models', 'judge, agents, graph'])]
ys = [1.92 - i * 0.36 for i in range(len(rq))]
for y, (t, ls) in zip(ys, rq):
    box(X4, y, BW, 0.29, t, ls, PEACH)
BX = 3.70
ax.plot([BX, BX], [ys[-1], ys[0]], color=LINE, lw=0.5, zorder=0)
for y in ys:
    path([(BX, y), (X4 - BW / 2, y)])
ax.plot([X3 + 0.44, BX], [1.25, 1.25], color=LINE, lw=0.5, zorder=0)
ax.plot([X3 + 0.47, BX], [1.88, 1.88], color=LINE, lw=0.5, zorder=0)
note(3.58, 1.32, 'scores')

Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / 'pipeline.pdf')
print('wrote', Path(a.out) / 'pipeline.pdf')
