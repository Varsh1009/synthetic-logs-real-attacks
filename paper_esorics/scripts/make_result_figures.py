"""Result figures of the ESORICS paper, one message per figure, each with its own axes.

Usage (from the repo root):
    .venv/bin/python paper_esorics/scripts/make_result_figures.py --results final_results \
        --twins ~/Desktop/synthlogs_twins --out paper_esorics/figures

Writes fig_overlap, fig_links, fig_problems, fig_scarcity, fig_rq5_auprc and fig_rq5_far (.pdf).
Every number is read from a saved result file; nothing is typed in by hand.
Colours: real logs dark grey, twins blue, published datasets light grey, so the same colour
means the same kind of data in every figure.
"""
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--twins', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); RES = Path(a.results); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7.5, 'axes.titlesize': 7.8, 'axes.titleweight': 'normal',
                     'axes.labelsize': 7.3, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
REAL, TWIN, PUB, GRID = '#3a3a3a', '#2f6db3', '#b5b5b5', '#e4e4e4'

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)

def hbars(ax, labels, values, colors, fmt, xmax, xlabel, title):
    y = range(len(labels))
    ax.barh(y, values, color=colors, height=0.62)
    for i, v in enumerate(values):
        ax.text(v + xmax * 0.015, i, fmt.format(v), va='center', fontsize=6.6)
    ax.set_yticks(list(y), labels); ax.invert_yaxis(); ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel); ax.set_title(title, loc='left', pad=4)
    ax.tick_params(axis='y', length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)

BIG = json.load(open(RES / 'bigger_models_rq12.json'))
MODELS = ['Qwen 2.5 72B', 'GPT-4.1', 'GPT-4.1-mini', 'Qwen 2.5 7B', 'GPT-5-mini', 'Foundation-Sec 8B', 'Mistral 7B']

# ---------- RQ1: content shared with real normal windows ----------
rc = json.load(open(RES / 'recomputed_rq1_overlap_and_bias.json'))['jaccard']
real_real = [r['J_mean'] for r in rc if r['group'] == 'benign' and r['source'] == 'real vs real'][0]
pub = json.load(open(RES / 'published_datasets' / 'published_results.json'))['datasets']
rows = [('Other real windows', real_real, REAL)]
rows += sorted([(f'{m} twins', BIG[m]['jaccard_normal'], TWIN) for m in MODELS], key=lambda r: -r[1])
rows += [(k, pub[k]['jaccard']['benign']['J_mean'], PUB) for k in ('EvidenceForge', 'Mordor', 'AIT-LDS')]
fig, ax = plt.subplots(figsize=(2.75, 1.75))
hbars(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], '{:.2f}', 0.42,
      'Overlap (0 = none, 1 = identical)', 'Content shared with real normal logs')
for yline in (0.5, 7.5):
    ax.axhline(yline, color='#888888', lw=0.5, ls=':')
save(fig, 'fig_overlap')

# ---------- RQ2a: parent-child links kept from the seed ----------
rows = sorted([(m, BIG[m]['chain_overlap']) for m in MODELS], key=lambda r: -r[1])
fig, ax = plt.subplots(figsize=(2.25, 1.45))
hbars(ax, [r[0] for r in rows], [r[1] for r in rows], [TWIN] * len(rows), '{:.2f}', 0.12,
      'Links shared with the seed\n(0 = none, 1 = all)', 'Process links kept in attack twins')
save(fig, 'fig_links')

# ---------- RQ2b: problems the checker finds ----------
twin_files = {'GPT-4.1-mini': 'gpt-4.1-mini/twins.jsonl', 'Qwen 2.5 7B': 'qwen2.5_7b/twins.jsonl', 'Mistral 7B': 'mistral_7b/twins.jsonl'}
groups = {'child before parent': ['child starts before its parent', 'process stops before it starts'],
          'odd user name': ['unmasked or odd user'],
          'bad address': ['bad network destination'],
          'wrong times': ['time outside 0-120', 'times out of order', 'bad time values'],
          'other': None}
def issue_counts(rows_):
    c = {}
    for r_ in rows_:
        for i in r_['issues'].split(';'):
            i = i.strip().split(':')[0]
            if i: c[i] = c.get(i, 0) + 1
    return c
counts = {m: issue_counts([json.loads(x) for x in open(Path(a.twins).expanduser() / f)]) for m, f in twin_files.items()}
pal = ['#2f6db3', '#e08a1e', '#3a9a5b', '#b0457b', '#9a9a9a']   # Okabe-Ito-like, colour-blind safe
fig, ax = plt.subplots(figsize=(2.5, 1.2)); left = [0] * 3; ms = list(twin_files)
for gi, (g, keys) in enumerate(groups.items()):
    vals = []
    for m in ms:
        c = counts[m]; named = sum(c.get(x, 0) for ks in groups.values() if ks for x in ks)
        vals.append(sum(c.get(x, 0) for x in keys) if keys else sum(c.values()) - named)
    ax.barh(range(3), vals, left=left, color=pal[gi], label=g, height=0.6, edgecolor='white', lw=0.6)
    left = [p + q for p, q in zip(left, vals)]
for i, t in enumerate(left):
    ax.text(t + 10, i, f'{t}', va='center', fontsize=6.6)
ax.set_yticks(range(3), ms); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 820); ax.set_xlabel('Problems found in the 582 twins'); ax.set_title('Problems the checker finds', loc='left', pad=4)
ax.legend(fancybox=False, edgecolor='0.7', framealpha=1, fontsize=5.9, loc='upper center', bbox_to_anchor=(0.4, -0.42),
          ncol=3, handlelength=1, columnspacing=0.8)
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, 'fig_problems')

# ---------- RQ3: few real attacks ----------
s = pd.read_csv(RES / 'gnn_scarcity_final.csv'); s = s[(s.detector == 'gnn') & (~s.masked)]
m = s.groupby(['train_on', 'k']).AUPRC.mean().unstack(); m = m[[k for k in m.columns if k <= 5]]
own = m.loc[[i for i in m.index if 'own twins' in i and 'prompt' not in i]]
ks = list(m.columns); x = range(len(ks))
fig, ax = plt.subplots(figsize=(2.5, 1.62))
ax.plot(x, m.loc['real k'], color=REAL, marker='o', ms=3.4, lw=1.2, label='only these real attacks')
ax.plot(x, m.loc['real k + copies (oversample)'], color='#7fb2e5', marker='s', ms=3.4, lw=1.2, label='+ copies of them')
ax.plot(x, own.mean(), color=TWIN, marker='^', ms=3.6, lw=1.2, label='+ their twins (mean of 3 LLMs)')
ax.fill_between(x, own.min(), own.max(), color=TWIN, alpha=0.15, lw=0)
ax.set_xticks(list(x), [str(k) for k in ks]); ax.set_xlim(-0.2, len(ks) - 0.8)
ax.set_xlabel('Real attack windows in training'); ax.set_ylabel('AUPRC on real test attacks')
ax.set_ylim(0, 0.7); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title('Training with few real attacks (GraphSAGE)', loc='left', pad=4)
ax.legend(fancybox=False, edgecolor='0.7', framealpha=1, fontsize=6.1, loc='upper left', handlelength=1.6)
save(fig, 'fig_scarcity')

# ---------- RQ5: looking real vs training well ----------
sm = pd.read_csv(RES / 'full_metrics' / 'summary.csv').query("detector == 'LR/RF/XGB'").set_index('train_on')
sa = {c['model']: c['clean'] / c['n'] for c in json.load(open(RES / 'structure_aware' / 'structured_results.json'))['checker']}
pts = {k: 100 * BIG[k]['checker_clean'] for k in ['GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini', 'Qwen 2.5 7B', 'Qwen 2.5 72B',
                                                 'GPT-4.1-mini + judge', 'GPT-5-mini + agents 2']}
pts['GPT-4.1-mini graph-first'] = 100 * sa['GPT-4.1-mini + graph']
LAB = {'GPT-4.1-mini': 'GPT-4.1-mini', 'GPT-4.1': 'GPT-4.1', 'GPT-5-mini': 'GPT-5-mini', 'Qwen 2.5 7B': 'Qwen 7B',
       'Qwen 2.5 72B': 'Qwen 72B', 'GPT-4.1-mini + judge': '+ judge', 'GPT-5-mini + agents 2': '+ agents',
       'GPT-4.1-mini graph-first': 'graph-first'}
ARROWS = [('GPT-4.1-mini', 'GPT-4.1'), ('Qwen 2.5 7B', 'Qwen 2.5 72B'), ('GPT-4.1-mini', 'GPT-4.1-mini + judge'),
          ('GPT-5-mini', 'GPT-5-mini + agents 2'), ('GPT-4.1-mini', 'GPT-4.1-mini graph-first')]
def rq5(metric, scale, ylabel, title, ylim, ref, ref_label, offs, name, refx=21):
    fig, ax = plt.subplots(figsize=(2.4, 1.58))
    ax.axhline(scale * sm.loc['Real seeds', metric], color=REAL, lw=0.9, ls='--')
    ax.text(refx, scale * sm.loc['Real seeds', metric] + ref, ref_label, fontsize=6.1, color=REAL, va='bottom' if ref > 0 else 'top')
    for s_, t_ in ARROWS:
        ax.annotate('', xy=(pts[t_], scale * sm.loc[t_, metric]), xytext=(pts[s_], scale * sm.loc[s_, metric]),
                    arrowprops=dict(arrowstyle='->', color='#8aa9cf', lw=0.8, shrinkA=3, shrinkB=3))
    for k, xv in pts.items():
        yv = scale * sm.loc[k, metric]
        ax.plot(xv, yv, 'o', color=TWIN, ms=4, zorder=3)
        dx, dy, ha = offs.get(k, (2, 0, 'left'))
        ax.text(xv + dx, yv + dy, LAB[k], fontsize=6.1, va='center', ha=ha)
    ax.set_xlim(20, 82); ax.set_ylim(*ylim)
    ax.set_xlabel('Twins passing the checker (%)'); ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left', pad=4); ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    save(fig, name)

rq5('AUPRC', 1, 'AUPRC on real\ntest attacks', 'Finding attacks', (0.1, 0.6), 0.012, 'real seed windows',
    {'GPT-4.1-mini': (-2, 0.018, 'right'), 'GPT-4.1': (-1, -0.034, 'right'), 'GPT-5-mini': (1.5, -0.03, 'left'),
     'Qwen 2.5 7B': (0, 0.032, 'center'), 'Qwen 2.5 72B': (2, 0.03, 'left'), 'GPT-4.1-mini + judge': (2, 0.018, 'left'),
     'GPT-5-mini + agents 2': (2, -0.022, 'left'), 'GPT-4.1-mini graph-first': (0, -0.034, 'center')}, 'fig_rq5_auprc')
rq5('FPR', 100, 'Real normal flagged (%)', 'False alarms on real normal logs', (0, 65), 1.2, 'real seed windows',
    {'GPT-4.1-mini': (-2, 2.5, 'right'), 'GPT-4.1': (2, 2.5, 'left'), 'GPT-5-mini': (2, 3, 'left'),
     'Qwen 2.5 7B': (0, 3.5, 'center'), 'Qwen 2.5 72B': (-2, 3.4, 'right'), 'GPT-4.1-mini + judge': (2.5, 1.5, 'left'),
     'GPT-5-mini + agents 2': (2, 2.5, 'left'), 'GPT-4.1-mini graph-first': (0, -4, 'center')}, 'fig_rq5_far', refx=33)
print('wrote', sorted(p.name for p in OUT.glob('fig_*.pdf')))
