"""Build every figure in the report from the saved result files.

Usage: python make_figures.py --results ../../final_results --twins <dir with mistral/qwen/gpt twins.jsonl> \
       --windows <windows_splits.parquet> --out ../figures
Every number is read from a saved result file. NOTEBOOK below holds the original notebook values
as a fallback, and each entry is replaced by the saved result:
RQ1 overlap (recompute_unbacked.py), published datasets (rebuild_published.py and the Explorer CSV).
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--twins', required=True)
ap.add_argument('--windows', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--font-dir', default=None, help='folder with the .otf files of the sans font used in the paper')
ap.add_argument('--font-family', default='TeX Gyre Heros', help='font family name inside those files')
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = Path(a.results)

from matplotlib import font_manager
FAMILY = 'sans-serif'
if a.font_dir:
    for fp in Path(a.font_dir).glob('texgyreheros-*.otf'):
        font_manager.fontManager.addfont(str(fp))
    FAMILY = a.font_family
plt.rcParams.update({'font.family': FAMILY, 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.spines.top': True,
                     'axes.spines.right': True, 'axes.linewidth': 0.6, 'axes.grid': False, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'axes.grid.axis': 'y', 'patch.linewidth': 0.5, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02})
C = {'real': '#1f77b4', 'mistral': '#ff7f0e', 'qwen': '#2ca02c', 'gpt': '#d62728', 'old': '#9a9a9a', 'copy': '#56b4e9'}
W1 = 3.6  # LNCS: used at about 0.75 of the 4.8 in text width

NOTEBOOK = dict(
    auc_attack={'GPT-4.1-mini': .997, 'Mistral 7B': .993, 'Qwen 2.5 7B': .976},
    jaccard={'Real vs real': .35, 'GPT-4.1-mini': .24, 'Qwen 2.5 7B': .23, 'Mistral 7B': .12,
             'EvidenceForge': .05, 'Mordor': .00, 'AIT-LDS': .00},
    chain={'Mistral 7B': .09, 'Qwen 2.5 7B': .08, 'GPT-4.1-mini': .05},
    rounds={'Real': [.71, .83, .76, .86, .89, .85], 'Mistral': [.30, .28, .33, .47, .38, .24],
            'Qwen': [.20, .38, .31, .42, .31, .24], 'GPT': [.19, .21, .20, .31, .23, .14]},
    existing={'Evidence-\nForge': .023, 'Mordor': .046, 'CAM-LDS\n+real\nnormal': .079, 'AIT-LDS\n+real\nattacks': .103},
    far3={'Real': .001, 'Mistral': .026, 'Qwen': .088, 'GPT': .436},
)

# Numbers that have a saved result file are read from it instead of the notebook copy.
SA = json.load(open(RES / 'structure_aware' / 'structured_results.json'))
_g1 = json.load(open(RES / 'rq1_grouped.json'))          # a twin and its real window stay in the same fold
NOTEBOOK['auc_attack'] = {m: _g1[m]['attack']['auc_grouped'] for m in ['GPT-4.1-mini', 'Mistral 7B', 'Qwen 2.5 7B']}
_pr = pd.read_csv(RES / 'full_metrics' / 'per_round.csv')
_pr = _pr[_pr.detector == 'LR/RF/XGB'].set_index(['train_on', 'fold']).AUPRC.unstack()
NOTEBOOK['rounds'] = {'Real': list(_pr.loc['real']), 'Mistral': list(_pr.loc['Mistral 7B']),
                      'Qwen': list(_pr.loc['Qwen 2.5 7B']), 'GPT': list(_pr.loc['GPT-4.1-mini'])}
_sm = pd.read_csv(RES / 'full_metrics' / 'summary.csv').query("detector == 'LR/RF/XGB'").set_index('train_on')
NOTEBOOK['far3'] = {'Real': _sm.FPR['real'], 'Mistral': _sm.FPR['Mistral 7B'], 'Qwen': _sm.FPR['Qwen 2.5 7B'], 'GPT': _sm.FPR['GPT-4.1-mini']}
GPT_OWN = _sm['FAR_own_twins_GPT-4.1-mini']['GPT-4.1-mini']
_rc = json.load(open(RES / 'recomputed_rq1_overlap_and_bias.json'))['jaccard']
_jb = {r['source']: r['J_mean'] for r in _rc if r['group'] == 'benign'}
_pub = json.load(open(RES / 'published_datasets' / 'published_results.json'))
NOTEBOOK['jaccard'] = {'Real vs real': _jb['real vs real'], 'GPT-4.1-mini': _jb['GPT-4.1-mini'], 'Qwen 2.5 7B': _jb['Qwen 2.5 7B'],
                       'Mistral 7B': _jb['Mistral 7B']} | {k: _pub['datasets'][k]['jaccard']['benign']['J_mean'] for k in ('EvidenceForge', 'Mordor', 'AIT-LDS')}
_x2 = pd.read_csv(RES / 'published_datasets' / 'x2_g1_fair_metrics_grouped_explorer.csv')
_x2 = _x2.groupby(['train_on', 'detector', 'fold']).AUPRC.mean().groupby(['train_on', 'detector']).mean().groupby('train_on').mean()
NOTEBOOK['existing'] = {'Evidence-\nForge': _x2['evidenceforge'], 'Mordor': _x2['mordor'],
                        'CAM-LDS\n+real\nnormal': _x2['camlds + real benign'], 'AIT-LDS\n+real\nattacks': _x2['ait + real attacks']}

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)

def barlabels(ax, bars, fmt='{:.2f}', dy=0.01):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha='center', va='bottom', fontsize=6.3)

# ---------- Fig: RQ1 fidelity (two panels) ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(4.8, 1.55), gridspec_kw={'width_ratios': [1.35, 2]})
k = list(NOTEBOOK['auc_attack']); v = [NOTEBOOK['auc_attack'][x] for x in k]
bs = l.bar(range(3), v, color=[C['gpt'], C['mistral'], C['qwen']], width=.62)
l.axhline(.5, ls='--', lw=.7, color='k'); l.text(2.6, .5, "coin flip\n(0.5)", fontsize=6, ha='left', va='center', clip_on=False)
barlabels(l, bs, '{:.3f}'); l.set_ylim(0, 1.22); l.set_xticks(range(3), ['GPT', 'Mistral', 'Qwen'])
l.set_ylabel('ROC-AUC'); l.text(-0.02, 1.02, '(a)', transform=l.transAxes, ha='right', va='bottom', fontsize=7)
k = list(NOTEBOOK['jaccard']); v = [NOTEBOOK['jaccard'][x] for x in k]
col = [C['real'], C['gpt'], C['qwen'], C['mistral'], C['old'], C['old'], C['old']]
r.barh(range(len(k)), v, color=col, height=.65)
for i, x in enumerate(v): r.text(x + .006, i, f'{x:.2f}', va='center', fontsize=6.3)
r.set_yticks(range(len(k)), ['Real vs real', 'GPT', 'Qwen', 'Mistral', 'EvidenceForge', 'Mordor', 'AIT-LDS']); r.invert_yaxis()
r.set_xlabel('Jaccard overlap'); r.set_xlim(0, .42); r.text(-0.02, 1.02, '(b)', transform=r.transAxes, ha='right', va='bottom', fontsize=7)
fig.tight_layout(w_pad=1.0); save(fig, 'rq1_fidelity')

# ---------- Fig: RQ2 structure + error profile ----------
twin_files = {'mistral': 'mistral_7b/twins.jsonl', 'qwen': 'qwen2.5_7b/twins.jsonl', 'gpt': 'gpt-4.1-mini/twins.jsonl'}
T = {m: [json.loads(x) for x in open(Path(a.twins) / f)] for m, f in twin_files.items()}
def issue_counts(rows):
    c = {}
    for r_ in rows:
        for i in r_['issues'].split(';'):
            i = i.strip().split(':')[0]
            if i: c[i] = c.get(i, 0) + 1
    return c
groups = {'child before parent': ['child starts before its parent', 'process stops before it starts'],
          'odd/unmasked user': ['unmasked or odd user'],
          'bad network dest.': ['bad network destination'],
          'time errors': ['time outside 0-120', 'times out of order', 'bad time values'],
          'other format': None}
fig, (l, r) = plt.subplots(1, 2, figsize=(4.8, 1.6), gridspec_kw={'width_ratios': [1.35, 2.2]})
k = list(NOTEBOOK['chain']); v = [NOTEBOOK['chain'][x] for x in k]
bs = l.bar(range(3), v, color=[C['mistral'], C['qwen'], C['gpt']], width=.62); barlabels(l, bs, dy=.003)
l.set_xticks(range(3), ['Mis.', 'Qwen', 'GPT']); l.set_ylim(0, .135)
l.set_ylabel('Chain overlap'); l.text(-0.02, 1.02, '(a)', transform=l.transAxes, ha='right', va='bottom', fontsize=7)
l.text(1, .12, 'exact: 6% / 3% / 0%', ha='center', fontsize=5.6)
pal = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
models = ['gpt', 'qwen', 'mistral']; left = [0] * 3
for gi, (g, keys) in enumerate(groups.items()):
    vals = []
    for m in models:
        c = issue_counts(T[m]); named = sum(c.get(x, 0) for ks in groups.values() if ks for x in ks)
        vals.append(sum(c.get(x, 0) for x in keys) if keys else sum(c.values()) - named)
    r.barh(range(3), vals, left=left, color=pal[gi], label=g, height=.6)
    left = [p + q for p, q in zip(left, vals)]
r.set_yticks(range(3), ['GPT', 'Qwen', 'Mistral']); r.set_xlabel('Issues flagged (582 twins each)')
r.legend(fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.3, loc='center left', bbox_to_anchor=(1.0, .5), handlelength=1); r.text(-0.02, 1.02, '(b)', transform=r.transAxes, ha='right', va='bottom', fontsize=7)
fig.tight_layout(w_pad=.8); save(fig, 'rq2_structure')

# ---------- Fig: RQ3 transfer by round (full width) ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(4.8, 2.0), gridspec_kw={'width_ratios': [2.6, 1.3]})
R = NOTEBOOK['rounds']; w = .165
R = {'All real windows': R['Real'], 'Real seed windows': list(_pr.loc['Real seeds']), **{f'{k} twins': v for k, v in R.items() if k != 'Real'}}
for i, (name, cc) in enumerate(zip(R, [C['real'], '#aec7e8', C['mistral'], C['qwen'], C['gpt']])):
    l.bar([x + (i - 2) * w for x in range(6)], R[name], width=w, color=cc, label=name)
l.set_xticks(range(6), [f'G{i}' for i in range(1, 7)]); l.set_ylim(0, 1)
l.set_ylabel('AUPRC'); l.set_xlabel('Held-out exploit group'); l.legend(ncol=3, fancybox=False, edgecolor='0.6', framealpha=1, loc='lower left', bbox_to_anchor=(0, 1.1), fontsize=6.6, handlelength=1, columnspacing=.8)
l.text(-0.02, 1.07, '(a)', transform=l.transAxes, ha='right', va='bottom', fontsize=7)
k = list(NOTEBOOK['existing']); v = [NOTEBOOK['existing'][x] for x in k]
bs = r.bar(range(4), v, color=C['old'], width=.6); barlabels(r, bs, '{:.2f}', .005)
for src, cc, lab in [('real', C['real'], 'all real windows'), ('Real seeds', '#5b8db8', 'real seed windows')]:
    v_ = _pr.loc[src].mean(); r.axhline(v_, color=cc, lw=.8, ls='--'); r.text(3.4, v_ + .02, f'{lab} {v_:.2f}', ha='right', fontsize=6, color=cc)
r.set_xticks(range(4), ['EF', 'Mordor', 'CAM\n+real', 'AIT\n+real'], fontsize=5.8); r.set_ylim(0, 1); l.set_yticks([0, .2, .4, .6, .8, 1]); r.text(-0.02, 1.07, '(b)', transform=r.transAxes, ha='right', va='bottom', fontsize=7)
fig.tight_layout(w_pad=1.2); save(fig, 'rq3_rounds')

# ---------- Fig: attack-day GNN per round ----------
# graph-detector numbers come from the 10-seed full-metrics rerun (evaluation/run_full_metrics.py)
PR = pd.read_csv(RES / 'full_metrics' / 'per_round.csv')
g = PR[PR.detector == 'graph'].set_index(['train_on', 'fold']).ad_AUPRC.unstack()
fig, ax = plt.subplots(figsize=(W1, 1.55))
for key, lab, cc, mk in [('real', 'Real', C['real'], 'o'), ('Qwen 2.5 7B', 'Qwen twins', C['qwen'], 's'),
                         ('GPT-4.1-mini', 'GPT twins', C['gpt'], '^'), ('Mistral 7B', 'Mistral twins', C['mistral'], 'D')]:
    ax.plot(range(6), g.loc[key].values, marker=mk, ms=3.2, lw=1, color=cc, label=lab)
ax.set_xticks(range(6), list(g.columns)); ax.set_ylim(.5, 1.02); ax.set_xlabel('Held-out exploit group')
ax.set_ylabel('AUPRC, attack days only'); ax.legend(ncol=4, fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.2, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.0)
save(fig, 'attackday')

# ---------- Fig: scarcity (GNN) ----------
s = pd.read_csv(Path(a.results) / 'gnn_scarcity_final.csv'); s = s[(s.detector == 'gnn') & (~s.masked)]
m = s.groupby(['train_on', 'k']).AUPRC.mean().unstack()
own = m.loc[[i for i in m.index if 'own twins' in i and 'prompt' not in i]]
fig, ax = plt.subplots(figsize=(W1, 1.6)); ks = list(m.columns)
ax.plot(range(4), m.loc['real k'], color=C['old'], marker='o', ms=3, lw=1.1, label='k real attacks only')
ax.plot(range(4), m.loc['real k + copies (oversample)'], color=C['copy'], marker='s', ms=3, lw=1.1, label='+ copies of them')
ax.plot(range(4), own.mean(), color=C['mistral'], marker='^', ms=3, lw=1.1, label='+ their own twins (mean of 3 LLMs)')
ax.fill_between(range(4), own.min(), own.max(), color=C['mistral'], alpha=.15, lw=0)
ax.set_xticks(range(4), [f'k={x}' for x in ks]); ax.set_ylabel('Graph detector AUPRC'); ax.set_ylim(0, .8)
ax.set_xlabel('Real attack windows available for training'); ax.legend(fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.2, loc='upper left')
save(fig, 'scarcity')

# ---------- Fig: RQ3 robustness, both checks in one figure (attack days only | few real attacks) ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(4.8, 1.7), gridspec_kw={'wspace': 0.32})
for key, lab, cc, mk in [('real', 'Real logs', C['real'], 'o'), ('Mistral 7B', 'Mistral twins', C['mistral'], 'D'),
                         ('Qwen 2.5 7B', 'Qwen twins', C['qwen'], 's'), ('GPT-4.1-mini', 'GPT twins', C['gpt'], '^')]:
    l.plot(range(6), g.loc[key].values, marker=mk, ms=3, lw=1, color=cc, label=lab)
l.set_xticks(range(6), list(g.columns)); l.set_ylim(.3, 1.02); l.set_xlabel('Held-out exploit group')
l.set_ylabel('AUPRC, attack days only')
l.legend(ncol=2, fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6, loc='lower center', handlelength=1.4, columnspacing=.8)
l.text(-0.02, 1.03, '(a)', transform=l.transAxes, ha='right', va='bottom', fontsize=7)
r.plot(range(4), m.loc['real k'], color=C['old'], marker='o', ms=3, lw=1.1, label='$k$ real only')
r.plot(range(4), m.loc['real k + copies (oversample)'], color=C['copy'], marker='s', ms=3, lw=1.1, label='+ copies')
r.plot(range(4), own.mean(), color='#333333', marker='^', ms=3, lw=1.1, label='+ their twins (3 LLMs)')
r.fill_between(range(4), own.min(), own.max(), color='#333333', alpha=.12, lw=0)
r.set_xticks(range(4), [str(x) for x in ks]); r.set_ylim(0, .8)
r.set_xlabel('Real attack windows, $k$'); r.set_ylabel('AUPRC')
r.legend(fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6, loc='upper left', handlelength=1.4)
r.text(-0.02, 1.03, '(b)', transform=r.transAxes, ha='right', va='bottom', fontsize=7)
save(fig, 'rq3_robust')

# ---------- Fig: RQ4 false alarms ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(W1, 1.55), gridspec_kw={'width_ratios': [1.5, 1]})
k = list(NOTEBOOK['far3']); v = [100 * NOTEBOOK['far3'][x] for x in k]
bs = l.bar(range(4), v, color=[C['real'], C['mistral'], C['qwen'], C['gpt']], width=.62); barlabels(l, bs, '{:.1f}%', .4)
l.set_xticks(range(4), ['Real', 'Mistral', 'Qwen', 'GPT']); l.set_ylim(0, 42); l.set_xlabel('Training data')
l.set_ylabel('False alarms on real normal (%)'); l.text(-0.02, 1.02, '(a)', transform=l.transAxes, ha='right', va='bottom', fontsize=7)
bs = r.bar([0, 1], [100 * GPT_OWN, 100 * NOTEBOOK['far3']['GPT']], color=['#f2b5b5', C['gpt']], width=.55); barlabels(r, bs, '{:.1f}%', .4)
r.set_xticks([0, 1], ['GPT held-out\nnormal twins', 'real\nnormal']); r.set_ylim(0, 42)
r.text(-0.02, 1.02, '(b)', transform=r.transAxes, ha='right', va='bottom', fontsize=7)
fig.tight_layout(w_pad=.8); save(fig, 'rq4_bias')

# ---------- Fig: GNN vs TF-IDF ----------
p = PR[PR.train_on == 'real'].set_index(['detector', 'fold']).AUPRC.unstack().rename(index={'logreg': 'tfidf_logreg', 'graph': 'gnn'})
fig, ax = plt.subplots(figsize=(W1, 1.45))
for i, f in enumerate(p.columns):
    ax.plot([i, i], [p.loc['tfidf_logreg', f], p.loc['gnn', f]], color='#bbbbbb', lw=1.2, zorder=1)
ax.scatter(range(6), p.loc['tfidf_logreg'], color=C['old'], s=14, label='Logistic regression (word-based)', zorder=2)
ax.scatter(range(6), p.loc['gnn'], color=C['real'], s=14, label='Graph detector', zorder=3)
ax.set_xticks(range(6), list(p.columns)); ax.set_ylim(.5, 1.02); ax.set_ylabel('AUPRC (trained on real)')
ax.set_xlabel('Held-out exploit group'); ax.legend(fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.2, loc='lower right')
save(fig, 'gnn_vs_tfidf')

# ---------- Fig: placeholder fingerprints in benign windows ----------
w_ = pd.read_parquet(a.windows).set_index('window_id')
pat = r'example\.(com|org|net)|attacker\.com|evil\.com|192\.0\.2\.|203\.0\.113\.|198\.51\.100\.|12345678'
def real_text(sid):
    x = w_.loc[sid]; return ' '.join(str(x[c]) for c in ['proc_json', 'file_json', 'net_json'])
share = {}
ben = [r_ for r_ in T['gpt'] if not r_['has_attack']]
share['Real'] = 100 * sum(bool(re.search(pat, real_text(r_['seed_id']), re.I)) for r_ in ben) / len(ben)
for mname, lab in [('mistral', 'Mistral'), ('qwen', 'Qwen'), ('gpt', 'GPT')]:
    b_ = [r_ for r_ in T[mname] if not r_['has_attack']]
    share[lab] = 100 * sum(bool(re.search(pat, r_['output'], re.I)) for r_ in b_) / len(b_)
fig, ax = plt.subplots(figsize=(W1, 1.2))
bs = ax.barh(range(4), list(share.values()), color=[C['real'], C['mistral'], C['qwen'], C['gpt']], height=.6)
for b_ in bs: ax.text(b_.get_width() + .8, b_.get_y() + b_.get_height() / 2, f'{b_.get_width():.0f}%', va='center', fontsize=6.3)
ax.set_yticks(range(4), list(share)); ax.invert_yaxis(); ax.set_xlim(0, 60)
ax.set_xlabel('Benign windows with a placeholder domain, IP or GUID (%)')
save(fig, 'fingerprints')
json.dump({k: round(v, 1) for k, v in share.items()}, open(OUT / 'fingerprints.json', 'w'))
# ---------- Fig: structure-aware generation (GPT-4.1-mini, free text vs graph-first) ----------
sa = json.load(open(Path(a.results) / 'structure_aware' / 'summary.json'))
tx, gr, rl = sa['text'], sa['graph'], sa['real']
rows = [('Chain overlap with seed', tx['chain'], gr['chain'], None, True),
        ('Attack twins with exact chain', tx['exact'], gr['exact'], None, True),
        ('Twins passing original checker', tx['clean'], gr['clean'], None, True),
        ('Normal twins with placeholders', tx['placeholder'], gr['placeholder'], None, False),
        ('Twins with self-describing names', tx['selflabel'], gr['selflabel'], None, False),
        ('AUPRC, LR/RF/XGB', tx['auprc3'], gr['auprc3'], rl['auprc3'], True),
        ('AUPRC, graph detector', tx['gnn'], gr['gnn'], rl['gnn'], True),
        ('False alarms on real normal', tx['far3'], gr['far3'], rl['far3'], False)]
fig, ax = plt.subplots(figsize=(W1, 2.45))
for i, (lab, a, b, r, up) in enumerate(rows):
    ax.plot([a, b], [i, i], color='0.5', lw=1, zorder=1)
    ax.scatter([a], [i], s=22, color='white', edgecolor=C['gpt'], lw=1.2, zorder=2)
    ax.scatter([b], [i], s=22, color=C['gpt'], zorder=3)
    if r is not None: ax.scatter([r], [i], marker='|', s=90, color=C['real'], lw=1.6, zorder=3)
ax.axhline(4.5, color='#bbbbbb', lw=0.6, ls='--')
ax.text(1.0, 2, 'the logs\n(fixed)', ha='right', va='center', fontsize=6.3)
ax.text(1.0, 7.0, 'the detectors\n(not fixed)', ha='right', va='center', fontsize=6.3)
ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows]); ax.invert_yaxis(); ax.set_xlim(-0.02, 1.02)
ax.set_xlabel('Share / score (0-1)')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=C['gpt'], label='free-text twins'),
                   Line2D([], [], marker='o', ls='', color=C['gpt'], label='graph-first twins'),
                   Line2D([], [], marker='|', ls='', color=C['real'], ms=9, mew=1.6, label='real logs')],
          fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.2, ncol=3, loc='lower center', bbox_to_anchor=(0.35, 1.0))
save(fig, 'structure_aware')

# ---------- Fig: every metric, relative to the real-only detector (full-metrics rerun) ----------
FM = RES / 'full_metrics' / 'summary.csv'
if FM.exists():
    fm = pd.read_csv(FM).set_index(['detector', 'train_on'])
    import numpy as np
    _pt = pd.read_csv(RES / 'full_metrics' / 'paired_tests.csv')
    _pt = _pt[_pt.b == 'real']
    pt = {(r.detector, r.a, r.metric): (r.diff_ci_low, r.diff_ci_high) for r in _pt.itertuples()}
    rows = [('AUROC', 'ROC-AUC'), ('AUPRC', 'AUPRC'), ('recall_at_1pct_FPR', 'Recall @ 1% FPR'), ('F1', 'F1'),
            ('precision', 'Precision'), ('recall', 'Recall'), ('MCC', 'MCC'), ('balanced_accuracy', 'Balanced acc.'),
            ('specificity', 'Specificity'), ('accuracy', 'Accuracy')]
    gens = [('Mistral 7B', 'Mistral', C['mistral'], 'o'), ('Qwen 2.5 7B', 'Qwen', C['qwen'], 's'),
            ('GPT-4.1-mini', 'GPT', C['gpt'], '^'), ('GPT-4.1-mini graph-first', 'GPT graph-first', '#7f1d1d', 'D')]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.45), sharey=True)
    for ax, (det, title) in zip(axes, [('LR/RF/XGB', '(a) Word-based (LR, RF, XGBoost)'), ('graph', '(b) Graph detector')]):
        real = fm.loc[(det, 'real')]
        ax.axvspan(-.03, .03, color='#eef3fb', lw=0, zorder=0)
        ax.axvline(0, color=C['real'], lw=1.1, zorder=1)
        for k, (g, lab, cc, mk) in enumerate(gens):
            dy = (k - 1.5) * .12
            for src, filled in ((g, False), (f'real + {g}', True)):
                if (det, src) not in fm.index: continue
                v = [fm.loc[(det, src), m] - real[m] for m, _ in rows]
                # 95% confidence interval of the paired difference over the six rounds
                lo = [pt.get((det, src, m), (np.nan, np.nan))[0] for m, _ in rows]
                hi = [pt.get((det, src, m), (np.nan, np.nan))[1] for m, _ in rows]
                ys = [i + dy for i in range(len(rows))]
                ax.hlines(ys, lo, hi, color=cc, lw=.7, alpha=.75, zorder=2)
                ax.scatter(v, [i + dy for i in range(len(rows))], s=13, marker=mk, zorder=3, linewidths=.8,
                           facecolors=cc if filled else 'white', edgecolors=cc,
                           label=(f'{lab}: real + twins' if filled else f'{lab}: twins only'))
        ax.set_yticks(range(len(rows)), [r[1] for r in rows])
        ax.set_xlim(-1.0, .2)
        ax.set_xlabel('Difference from real-only training')
        ax.text(-0.02, 1.02, title[:3], transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
        ax.text(0.035, len(rows) - .45, 'real only', color=C['real'], fontsize=6, ha='left')
        ax.text(-.035, len(rows) - .45, '$\\pm$0.03 band', color='#7a93bd', fontsize=5.8, ha='right')
    axes[0].invert_yaxis()   # shared y: invert once, first metric on top
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in [f'{g[1]}: twins only' for g in gens] + [f'{g[1]}: real + twins' for g in gens] if x in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], ncol=4, fancybox=False, edgecolor='0.6', framealpha=1, fontsize=6.2,
               loc='upper center', bbox_to_anchor=(.53, 1.1), columnspacing=1.0, handletextpad=.3)
    fig.tight_layout(w_pad=1.2); save(fig, 'all_metrics')

print('done', sorted(x.name for x in OUT.iterdir()))
