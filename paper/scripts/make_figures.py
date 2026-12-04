"""Build every figure in the report from the saved result files.

Usage: python make_figures.py --results ../../final_results --twins <dir with mistral/qwen/gpt twins.jsonl> \
       --windows <windows_splits.parquet> --out ../figures
Numbers that come from the classical-detector notebook runs (RQ1, RQ2 overlap, RQ3 LR/RF/XGB, RQ4)
are copied from the notebook output tables and listed in NOTEBOOK below.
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
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02})
C = {'real': '#1f5fbf', 'mistral': '#e07b28', 'qwen': '#2a9d6a', 'gpt': '#8a4fbf', 'old': '#9a9a9a', 'copy': '#56b4e9'}
W1 = 3.33  # one ACM column, inches

NOTEBOOK = dict(
    auc_attack={'GPT-4.1-mini': .997, 'Mistral 7B': .993, 'Qwen 2.5 7B': .976},
    jaccard={'Real vs real': .35, 'GPT-4.1-mini': .24, 'Qwen 2.5 7B': .23, 'Mistral 7B': .12,
             'EvidenceForge': .05, 'Mordor': .00, 'AIT-LDS': .00},
    chain={'Mistral 7B': .09, 'Qwen 2.5 7B': .08, 'GPT-4.1-mini': .05},
    rounds={'Real': [.71, .83, .76, .86, .89, .85], 'Mistral': [.30, .28, .33, .47, .38, .24],
            'Qwen': [.20, .38, .31, .42, .31, .24], 'GPT': [.19, .21, .20, .31, .23, .14]},
    existing={'Evidence-\nForge': .023, 'Mordor': .046, 'CAM-LDS\n+real\nbenign': .079, 'AIT-LDS\n+real\nattacks': .103},
    far5={'Real': .006, 'Mistral': .016, 'Qwen': .043, 'GPT': .266},
    far3={'Real': .001, 'Mistral': .026, 'Qwen': .088, 'GPT': .436},
)

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)

def barlabels(ax, bars, fmt='{:.2f}', dy=0.01):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha='center', va='bottom', fontsize=6.3)

# ---------- Fig: RQ1 fidelity (two panels) ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(7.0, 1.7), gridspec_kw={'width_ratios': [1, 2.2]})
k = list(NOTEBOOK['auc_attack']); v = [NOTEBOOK['auc_attack'][x] for x in k]
bs = l.bar(range(3), v, color=[C['gpt'], C['mistral'], C['qwen']], width=.62)
l.axhline(.5, ls='--', lw=.7, color='k'); l.text(-0.45, .53, "can't tell (0.5)", fontsize=6, ha='left')
barlabels(l, bs, '{:.3f}'); l.set_ylim(0, 1.12); l.set_xticks(range(3), ['GPT', 'Mistral', 'Qwen'])
l.set_ylabel('ROC-AUC, real vs. twin'); l.set_title('(a) Can a classifier tell?', loc='left')
k = list(NOTEBOOK['jaccard']); v = [NOTEBOOK['jaccard'][x] for x in k]
col = [C['real'], C['gpt'], C['qwen'], C['mistral'], C['old'], C['old'], C['old']]
bs = r.bar(range(len(k)), v, color=col, width=.65); barlabels(r, bs, dy=.005)
r.set_xticks(range(len(k)), ['Real vs real\n(ceiling)', 'GPT-4.1-mini', 'Qwen 2.5 7B', 'Mistral 7B', 'EvidenceForge', 'Mordor', 'AIT-LDS'], rotation=18, ha='right')
r.set_ylabel('Mean Jaccard overlap'); r.set_ylim(0, .42); r.set_title('(b) Overlap with real benign windows', loc='left')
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
fig, (l, r) = plt.subplots(1, 2, figsize=(7.0, 1.6), gridspec_kw={'width_ratios': [1, 2.4]})
k = list(NOTEBOOK['chain']); v = [NOTEBOOK['chain'][x] for x in k]
bs = l.bar(range(3), v, color=[C['mistral'], C['qwen'], C['gpt']], width=.62); barlabels(l, bs, dy=.003)
l.set_xticks(range(3), ['Mistral', 'Qwen', 'GPT']); l.set_ylim(0, .13)
l.set_ylabel('Chain overlap with its seed'); l.set_title('(a) Process chains', loc='left')
l.text(1, .118, 'exact match: 6% / 3% / 0%', ha='center', fontsize=6.2)
pal = ['#c0392b', '#f1c40f', '#5dade2', '#7f8c8d', '#d5d8dc']
models = ['gpt', 'qwen', 'mistral']; left = [0] * 3
for gi, (g, keys) in enumerate(groups.items()):
    vals = []
    for m in models:
        c = issue_counts(T[m]); named = sum(c.get(x, 0) for ks in groups.values() if ks for x in ks)
        vals.append(sum(c.get(x, 0) for x in keys) if keys else sum(c.values()) - named)
    r.barh(range(3), vals, left=left, color=pal[gi], label=g, height=.6)
    left = [p + q for p, q in zip(left, vals)]
r.set_yticks(range(3), ['GPT', 'Qwen', 'Mistral']); r.set_xlabel('Issues flagged (582 twins each)')
r.legend(frameon=False, fontsize=6.3, loc='center left', bbox_to_anchor=(1.0, .5), handlelength=1); r.set_title('(b) How each model breaks', loc='left')
fig.tight_layout(w_pad=.8); save(fig, 'rq2_structure')

# ---------- Fig: RQ3 transfer by round (full width) ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(7.0, 1.75), gridspec_kw={'width_ratios': [3, 1.1]})
R = NOTEBOOK['rounds']; w = .2
for i, (name, cc) in enumerate(zip(R, [C['real'], C['mistral'], C['qwen'], C['gpt']])):
    l.bar([x + (i - 1.5) * w for x in range(6)], R[name], width=w, color=cc, label=name + (' logs' if name == 'Real' else ' twins'))
l.set_xticks(range(6), [f'Round {i}\n(G{i} hidden)' for i in range(1, 7)]); l.set_ylim(0, 1)
l.set_ylabel('AUPRC on held-out real attacks'); l.legend(ncol=4, frameon=False, loc='upper left', fontsize=6.5)
l.set_title('(a) Mean of LR, RF and XGBoost, one bar per held-out CVE group', loc='left')
k = list(NOTEBOOK['existing']); v = [NOTEBOOK['existing'][x] for x in k]
bs = r.bar(range(4), v, color=C['old'], width=.6); barlabels(r, bs, '{:.2f}', .005)
r.axhline(.813, color=C['real'], lw=.8, ls='--'); r.text(3.4, .83, 'real logs 0.81', ha='right', fontsize=6, color=C['real'])
r.set_xticks(range(4), k, fontsize=6); r.set_ylim(0, 1); r.set_title('(b) Older synthetic datasets', loc='left')
fig.tight_layout(w_pad=1.2); save(fig, 'rq3_rounds')

# ---------- Fig: attack-day GNN per round ----------
t = pd.read_csv(Path(a.results) / 'gnn_transfer_final.csv')
g = t[t.detector == 'gnn'].groupby(['train_on', 'fold']).AUPRC_attackday.mean().unstack()
fig, ax = plt.subplots(figsize=(W1, 1.55))
for key, lab, cc, mk in [('real', 'Real', C['real'], 'o'), ('llm_qwen2.5:7b', 'Qwen twins', C['qwen'], 's'),
                         ('llm_gpt-4.1-mini', 'GPT twins', C['gpt'], '^'), ('llm_mistral:7b', 'Mistral twins', C['mistral'], 'D')]:
    ax.plot(range(6), g.loc[key].values, marker=mk, ms=3.2, lw=1, color=cc, label=lab)
ax.set_xticks(range(6), list(g.columns)); ax.set_ylim(.5, 1.02); ax.set_xlabel('Held-out CVE group')
ax.set_ylabel('AUPRC, attack days only'); ax.legend(ncol=2, frameon=False, fontsize=6.2, loc='lower right')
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
ax.set_xticks(range(4), [f'k={x}' for x in ks]); ax.set_ylabel('GNN AUPRC'); ax.set_ylim(0, .8)
ax.set_xlabel('Real attack windows available for training'); ax.legend(frameon=False, fontsize=6.2, loc='upper left')
save(fig, 'scarcity')

# ---------- Fig: RQ4 false alarms ----------
fig, (l, r) = plt.subplots(1, 2, figsize=(W1, 1.55), gridspec_kw={'width_ratios': [1.5, 1]})
k = list(NOTEBOOK['far5']); v = [100 * NOTEBOOK['far5'][x] for x in k]
bs = l.bar(range(4), v, color=[C['real'], C['mistral'], C['qwen'], C['gpt']], width=.62); barlabels(l, bs, '{:.1f}%', .4)
l.set_xticks(range(4), ['Real', 'Mistral', 'Qwen', 'GPT']); l.set_ylim(0, 32); l.set_xlabel('Training data')
l.set_ylabel('False alarms on real benign (%)'); l.set_title('(a) Mean of 5 detectors', loc='left')
bs = r.bar([0, 1], [0.0, 26.6], color=['#d7c6ea', C['gpt']], width=.55); barlabels(r, bs, '{:.1f}%', .4)
r.set_xticks([0, 1], ['GPT clean\nbenign twins', 'real\nbenign']); r.set_ylim(0, 32)
r.set_title('(b) GPT-trained detector', loc='left')
fig.tight_layout(w_pad=.8); save(fig, 'rq4_bias')

# ---------- Fig: GNN vs TF-IDF ----------
p = t[t.train_on == 'real'].groupby(['detector', 'fold']).AUPRC.mean().unstack()
fig, ax = plt.subplots(figsize=(W1, 1.45))
for i, f in enumerate(p.columns):
    ax.plot([i, i], [p.loc['tfidf_logreg', f], p.loc['gnn', f]], color='#bbbbbb', lw=1.2, zorder=1)
ax.scatter(range(6), p.loc['tfidf_logreg'], color=C['old'], s=14, label='TF-IDF + LR (bag of words)', zorder=2)
ax.scatter(range(6), p.loc['gnn'], color=C['real'], s=14, label='GraphSAGE on process graph', zorder=3)
ax.set_xticks(range(6), list(p.columns)); ax.set_ylim(.5, 1.02); ax.set_ylabel('AUPRC (trained on real)')
ax.set_xlabel('Held-out CVE group'); ax.legend(frameon=False, fontsize=6.2, loc='lower right')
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
print('done', sorted(x.name for x in OUT.iterdir()))
