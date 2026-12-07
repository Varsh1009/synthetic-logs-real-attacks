"""Why do GPT's twins train the worst detectors? Side-by-side style statistics of the three generators.

Prints: share of whole-second timestamps, command-line length and how often it is empty, placeholder rate,
token overlap of each twin with its own seed, and what a logistic regression trained on each generator's
twins treats as the strongest attack / normal evidence (and how it scores real normal windows).

    python structure_aware/why_gpt.py [twins dir]     (default ~/Desktop/synthlogs_twins)
"""
import os, sys, json, re, numpy as np, pandas as pd
from collections import Counter
from common import *
from common import _rows, _exe
TW = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/Desktop/synthlogs_twins')
w = add_docs(load_real())
real_ben = w[w.in_B & (w.benign_split == 'train')]
real_test_ben = w[w.in_B & (w.benign_split == 'test')]
real_att = w[w.in_BM & (w.y == 1)]
VOC = set(' '.join(real_ben.doc).split())
M = {'Mistral': 'mistral_7b', 'Qwen': 'qwen2.5_7b', 'GPT': 'gpt-4.1-mini'}
T = {k: add_docs(load_twins(f'{TW}/{v}/twins.jsonl', v, w)) for k, v in M.items()}
FPAT = re.compile(r'example\.(com|org|net)|attacker\.com|evil\.com|192\.0\.2\.|203\.0\.113\.|198\.51\.100\.|12345678', re.I)

def style(df):
    ts, cl, empty, n = [], [], 0, 0
    for r in df.itertuples():
        for x in _rows(r.proc_json):
            t = float(x.get('t') or 0); ts.append(t)
            if x.get('event') == 'process_create':
                n += 1; c = x.get('cmd') or ''; cl.append(len(c)); empty += (c == '')
    ts = np.array(ts)
    return dict(round_seconds=float(np.mean(np.isclose(ts, np.round(ts)))), mult5=float(np.mean(np.isclose(ts % 5, 0) | np.isclose(ts % 5, 5))),
                cmd_len=float(np.median(cl)) if cl else 0, empty_cmd=empty / max(n, 1), rows=float(df.proc_json.map(lambda j: len(_rows(j))).mean()))
def in_vocab(df):
    toks = ' '.join(df.doc).split(); return float(np.mean([t in VOC for t in toks]))
def fp(df): return float(df.apply(lambda r: bool(FPAT.search(r.proc_json + r.file_json + r.net_json)), axis=1).mean())
rows = [dict(source='real', part='benign', **style(real_test_ben.sample(500, random_state=0)), in_real_vocab=in_vocab(real_test_ben), placeholder=fp(real_test_ben)),
        dict(source='real', part='attack', **style(real_att), in_real_vocab=in_vocab(real_att), placeholder=fp(real_att))]
for k, t in T.items():
    ben = t[t.y == 0]; att = t[t.y == 1]
    rows += [dict(source=k, part='benign', **style(ben), in_real_vocab=in_vocab(ben), placeholder=fp(ben)),
             dict(source=k, part='attack', **style(att), in_real_vocab=in_vocab(att), placeholder=fp(att))]
ST = pd.DataFrame(rows); print(ST.round(3).to_string(index=False))

# drift from the seed: token Jaccard twin vs its own seed (all twins)
seeds = w.set_index('window_id')
for k, t in T.items():
    j = [len(set(a.split()) & set(b.split())) / max(1, len(set(a.split()) | set(b.split()))) for a, b in zip(t.doc, seeds.loc[t.seed_id].doc)]
    print(k, 'token overlap with own seed', round(float(np.mean(j)), 3))

# what a detector trained on each model's twins learns
from sklearn.linear_model import LogisticRegression
for k, t in T.items():
    vec = g_vectorizer(); X = vec.fit_transform(t.doc); clf = LogisticRegression(class_weight='balanced', max_iter=3000).fit(X, t.y)
    names = np.array(vec.get_feature_names_out()); co = clf.coef_[0]; o = np.argsort(co)
    ben_top, att_top = names[o[:15]], names[o[::-1][:15]]
    print(f'\n{k}: top BENIGN features ->', list(ben_top))
    print(f'{k}: top ATTACK features ->', list(att_top))
    print(f'{k}: share of top-30 benign features that exist in real benign logs: {np.mean([x in VOC for x in names[o[:30]]]):.2f}; '
          f'top-30 attack features that exist in real benign logs: {np.mean([x in VOC for x in names[o[::-1][:30]]]):.2f}')
    s = clf.predict_proba(vec.transform(real_test_ben.doc))[:, 1]
    print(f'{k}: mean attack score on real benign test windows {s.mean():.3f}; share > 0.5: {(s > .5).mean():.3f}')
