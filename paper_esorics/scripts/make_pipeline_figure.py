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
TS, LS, DY = 6.0, 5.1, 0.088          # title size, line size (pt), line spacing (inch)

W, H = 4.85, 2.55
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')


def box(x, y, w, h, title, lines=(), col=BLUE, stack=False, dashed=False, align='center'):
    """Rounded box centred at (x, y); a stacked box (two sheets) marks a set of windows."""
    fill, edge = col
    if stack:
        ax.add_patch(FancyBboxPatch((x - w / 2 + 0.035, y - h / 2 - 0.035), w, h, boxstyle='round,pad=0,rounding_size=0.03',
                                    fc=fill, ec=edge, lw=0.6, zorder=1))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.03', fc=fill, ec=edge,
                                lw=0.6, ls=(0, (3, 2)) if dashed else '-', zorder=2))
    n = len(lines) + 1; top = y + (n - 1) * DY / 2
    tx = x if align == 'center' else x - w / 2 + 0.06
    ax.text(tx, top, title, ha=align, va='center', fontsize=TS, weight='bold', color=INK, zorder=3)
    for i, s in enumerate(lines):
        ax.text(tx, top - (i + 1) * DY, s, ha=align, va='center', fontsize=LS, color=INK, zorder=3)


def note(x, y, s, ha='center'):
    ax.text(x, y, s, ha=ha, va='center', fontsize=LS - 0.3, color='#444444', zorder=4)


def path(pts, label=None, at=0, dx=0.0, dy=0.04, dashed=False, ha='center'):
    """Polyline through pts with an arrow head at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color=LINE, lw=0.6, ls=(0, (3, 2)) if dashed else '-', zorder=0, solid_capstyle='butt')
    ax.annotate('', xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle='-|>,head_length=0.35,head_width=0.18', color=LINE, lw=0.6,
                                                              shrinkA=0, shrinkB=0), zorder=0)
    if label:
        (x0, y0), (x1, y1) = pts[at], pts[at + 1]
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, ha=ha, va='center', fontsize=LS - 0.3, color='#444444')


# column headers
for x, t in [(0.55, '1  Real logs'), (1.78, '2  Twins'), (3.01, '3  One test round'), (4.24, '4  Analysis')]:
    ax.text(x, 2.45, t, ha='center', va='center', fontsize=6.6, weight='bold', color=INK)

# 1 real logs
box(0.55, 2.08, 0.98, 0.36, 'ATLASv2', ['Sysmon + Security logs', '2 hosts, Jul 15–20, 2022'], PURPLE)
box(0.55, 1.50, 0.98, 0.36, 'Two-minute windows', ['6,139 windows', 'names masked'], PURPLE, stack=True)
box(0.55, 0.92, 0.98, 0.36, 'Labels by code', ['68 attack windows', '6,032 normal windows'], PURPLE)
path([(0.55, 1.90), (0.55, 1.68)]); path([(0.55, 1.32), (0.55, 1.10)])

# 2 twins
box(1.78, 2.08, 0.98, 0.36, 'Seed windows', ['582 seeds from', '516 real windows'], YELLOW, stack=True)
box(1.78, 1.55, 0.98, 0.36, 'Prompt', ['format + one real example', 'programs, label, exploit'], YELLOW)
ax.add_patch(Polygon([(1.78, 1.25), (2.24, 1.00), (1.78, 0.75), (1.32, 1.00)], closed=True, fc=YELLOW[0], ec=YELLOW[1], lw=0.6, zorder=2))
ax.text(1.78, 1.045, '7 LLMs', ha='center', va='center', fontsize=TS, weight='bold', color=INK, zorder=3)
ax.text(1.78, 0.955, '+ judge, agents, graph', ha='center', va='center', fontsize=LS - 0.4, color=INK, zorder=3)
box(1.78, 0.45, 0.98, 0.36, 'Twins', ['582 per generator', 'label kept from seed'], YELLOW, stack=True)
path([(1.78, 1.90), (1.78, 1.73)]); path([(1.78, 1.37), (1.78, 1.25)]); path([(1.78, 0.75), (1.78, 0.63)])
path([(1.04, 0.92), (1.17, 0.92), (1.17, 2.08), (1.29, 2.08)]); note(1.20, 1.50, 'seeds', ha='left')

# 3 one test round: training sets and test set
box(3.01, 1.62, 0.98, 0.86, 'Training sets', ['All real (≈3,750)', 'Real seeds (449–496)', 'Twins (449–496)', 'Real + twins', 'Real + copies of seeds',
                                               '(other five exploit groups)'], BLUE, stack=True)
box(3.01, 0.45, 0.98, 0.42, 'Test set (real only)', ['held-out group: 6–18 attacks', '≈2,330 normal windows'], GREY, dashed=True)
path([(2.27, 0.45), (2.38, 0.45), (2.38, 1.45), (2.52, 1.45)]); note(2.35, 0.80, 'twins', ha='right')
path([(0.55, 0.74), (0.55, 0.12), (3.01, 0.12), (3.01, 0.24)]); note(1.78, 0.06, 'real windows'); note(3.05, 0.18, 'held-out group', ha='left')
path([(2.46, 0.12), (2.46, 1.85), (2.52, 1.85)]); note(2.43, 1.20, 'real', ha='right')

# 4 analysis
box(4.24, 2.08, 0.98, 0.36, 'Detectors', ['TF-IDF: LR, RF, XGBoost', 'GraphSAGE'], PEACH)
path([(3.50, 2.00), (3.62, 2.00), (3.62, 2.08), (3.75, 2.08)])
path([(3.50, 0.45), (3.66, 0.45), (3.66, 1.98), (3.75, 1.98)]); note(3.63, 0.80, 'test', ha='right'); note(3.56, 2.15, 'train')
rq = [('RQ1  Real or twin?', 'classifier, twins vs seeds'), ('RQ2  Process links', 'parent–child links, checker'),
      ('RQ3  Detection', 'AUPRC on real attacks'), ('RQ4  False alarms', 'real vs own normal twins'),
      ('RQ5  Better generators', 'larger models, loops')]
for i, (t, s) in enumerate(rq):
    box(4.26, 1.62 - i * 0.31, 1.02, 0.25, t, [s], PEACH, align='left')
ax.plot([4.24, 4.24], [1.90, 1.75], color=LINE, lw=0.6, zorder=0)

Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / 'pipeline.pdf'); fig.savefig(Path(a.out) / 'pipeline.png', dpi=220)
print('wrote', Path(a.out) / 'pipeline.pdf')
