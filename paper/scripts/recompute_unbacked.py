"""Recompute the paper numbers that were only in notebook output, and save them.

RQ1 overlap (Jaccard) for real-vs-real and the three LLMs, and the GPT bias statistics in the
discussion (repmgr>repwmiutils share, muuid share, share of process starts with a logged parent).
Same functions as finalproject.ipynb (Part F) and structure_aware/common.py.
Usage: python recompute_unbacked.py <twins dir> <out json>
"""
import json, re, sys
from collections import Counter
import numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'structure_aware'))
from common import load_real, load_twins, twins_to_windows, malicious_view, _rows, _exe, jac

TW, OUT = sys.argv[1], sys.argv[2]
MAX_C2ST = 2000
w = load_real()
M = {'GPT-4.1-mini': 'gpt-4.1-mini', 'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b'}
T = {m: load_twins(f'{TW}/{d}/twins.jsonl', m, w) for m, d in M.items()}
g = pd.read_json(f'{TW}/gpt-4.1-mini_graph/twins.jsonl', lines=True)
T['GPT-4.1-mini + graph'] = twins_to_windows(g[g.accepted.astype(bool)], 'GPT-4.1-mini + graph', w)

def jaccard_sets(df):
    S = dict(process=Counter(), parent_child=Counter(), seq3=Counter(), cmd_token=Counter())
    for r in df.itertuples():
        pr = sorted(_rows(r.proc_json), key=lambda x: float(x.get('t') or 0))
        seq = [f"{'c' if x.get('event') == 'process_create' else 't'}:{_exe(x.get('process'))}" for x in pr]
        for x in pr:
            p = _exe(x.get('process')); S['process'][p] += 1
            if x.get('event') == 'process_create':
                S['parent_child'][f"{_exe(x.get('parent')) or '-'}>{p}"] += 1
            if x.get('cmd'):
                S['cmd_token'].update(re.findall(r'[a-z][a-z0-9_.-]{2,}', str(x['cmd']).lower()))
        S['seq3'].update('|'.join(seq[i:i + 3]) for i in range(len(seq) - 2))
    return S

def jrow(src, group, s, r):
    A, B = jaccard_sets(s), jaccard_sets(r)
    row = dict(source=src, group=group, n_source=len(s), n_real=len(r))
    for k in A: row[f'J_{k}'] = jac(A[k], B[k])
    row['J_mean'] = float(np.mean([row[f'J_{k}'] for k in A]))
    return row

rows = []
btr, bte = w[w.in_B & (w.benign_split == 'train')], w[w.in_B & (w.benign_split == 'test')]
att = w[w.in_BM & (w.y == 1)].sample(frac=1, random_state=0)
rows.append(jrow('real vs real', 'benign', btr.sample(min(len(btr), MAX_C2ST), random_state=0), bte.sample(min(len(bte), MAX_C2ST), random_state=0)))
rows.append(jrow('real vs real', 'attack-day attack', att.iloc[::2], att.iloc[1::2]))
seeds = w.set_index('window_id')
for m, t in T.items():
    for grp, sel, mal in [('benign', t.in_B, False), ('attack-day attack', t.in_BM & (t.y == 1), False),
                          ('attack-day benign', t.in_BM & (t.y == 0), False), ('attack only (M)', t.in_M, True)]:
        s = t[sel]
        if len(s):
            r = seeds.loc[s.seed_id].reset_index()
            rows.append(jrow(m, grp, s, malicious_view(r) if mal else r))
J = pd.DataFrame(rows)
print(J.round(3).to_string(index=False))

# ---- GPT bias statistics (discussion) ----
def share(df, f): return float(np.mean([f(r) for r in df.itertuples()])) if len(df) else float('nan')
def has_link(a, b): return lambda r: any(_exe(x.get('parent')) == a and _exe(x.get('process')) == b
                                        for x in _rows(r.proc_json) if x.get('event') == 'process_create')
def has_cmd_word(word): return lambda r: any(word in str(x.get('cmd') or '').lower() for x in _rows(r.proc_json))
def logged_parent(df):
    n = k = 0
    for r in df.itertuples():
        pr = _rows(r.proc_json); started = {_exe(x.get('process')) for x in pr if x.get('event') == 'process_create'}
        for x in pr:
            if x.get('event') == 'process_create':
                n += 1; k += _exe(x.get('parent')) in started
    return k / n if n else float('nan')
def nonempty_parent(df):
    v = [(_exe(x.get('parent')) not in ('', '-')) for r in df.itertuples() for x in _rows(r.proc_json) if x.get('event') == 'process_create']
    return float(np.mean(v)) if v else float('nan')

real_norm = w[w.in_B | (w.in_BM & (w.y == 0))]
bias = {}
for name, df in [('real normal', real_norm), ('real normal (B only)', w[w.in_B]), ('real attack', w[w.in_BM & (w.y == 1)]), ('real all', w)] + \
        [(f'{m} normal', t[t.y == 0]) for m, t in T.items()] + [(f'{m} attack', t[t.y == 1]) for m, t in T.items()] + [(f'{m} all', t) for m, t in T.items()]:
    bias[name] = dict(n=len(df), repmgr_repwmiutils=share(df, has_link('repmgr.exe', 'repwmiutils.exe')),
                      muuid=share(df, has_cmd_word('muuid')), parent_started_in_window=logged_parent(df),
                      parent_field_nonempty=nonempty_parent(df))
B = pd.DataFrame(bias).T
print(B.round(3).to_string())
json.dump(dict(jaccard=J.to_dict('records'), gpt_bias=bias), open(OUT, 'w'), indent=1, default=float)

# ---- style of the twins (Discussion figure): command words as the detector sees them (window_doc tokens) ----
from common import add_docs
STYLE = {}
docs = {'Real': add_docs(w.copy())} | {m: add_docs(t.copy()) for m, t in T.items() if m != 'GPT-4.1-mini + graph'}
for m, d in docs.items():
    for part, sel in [('normal', d.y == 0), ('attack', d.y == 1)]:
        dd = d[sel]; toks = dd.doc.str.split().map(set)
        STYLE[f'{m} {part}'] = dict(n=int(len(dd)), muuid=float(toks.map(lambda s: 'c:muuid' in s).mean()),
                                    program=float(toks.map(lambda s: 'c:program' in s).mean()))
print(pd.DataFrame(STYLE).T.round(3).to_string())
res = json.load(open(OUT)); res['command_words'] = STYLE; json.dump(res, open(OUT, 'w'), indent=1, default=float)
