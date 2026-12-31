#!/usr/bin/env python3
"""Review follow-up to RQ1 and RQ4.

(1) Is the near-perfect real-vs-twin separation (RQ1) only due to a few artifact words? We repeat the grouped RQ1 test
    (a twin and its seed always in the same fold) after removing
      'artifacts': every word with muuid, every placeholder word, and every word about the four background programs
                   (vmtoolsd.exe, repmgr.exe, tpautoconnect.exe, sysmon.exe) that GPT twins start;
      'top50':     in each fold, the 50 words with the largest absolute weight of a classifier fit on the training part
                   (so the test part never chooses which words go).
(2) Where do the background programs appear? In real windows they only touch files or the network (or are a parent);
    the prompt lists every program of the window, and twins write a process start for them. We count the share of
    normal windows that START each program, for real windows, one-example and three-example GPT-4.1-mini twins.

Writes final_results/rq1_artifacts.json.     python experiments/rq1_artifacts.py
"""
import json, os, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'structure_aware'))
import common as C
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
GEN = {'Mistral 7B': 'mistral_7b', 'Foundation-Sec 8B': 'foundation-sec-8b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
       'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini'}
BG = ('vmtoolsd.exe', 'repmgr.exe', 'tpautoconnect.exe', 'sysmon.exe')


def artifact(tok):
    return 'muuid' in tok or any(b in tok for b in BG) or bool(C.FP.search(tok.replace('_', ' ')))


def clean(doc):
    return ' '.join(t for t in doc.split() if not artifact(t)) or 'empty'


def vec():
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)


def auc_grouped(docs, y, grp, drop_top=0):
    out = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(docs, y, grp):
        dtr, dte = docs[tr], docs[te]
        if drop_top:
            v = vec(); c = LogisticRegression(max_iter=3000).fit(v.fit_transform(dtr), y[tr])
            top = set(v.get_feature_names_out()[np.argsort(-np.abs(c.coef_[0]))[:drop_top]])
            f = lambda d: ' '.join(t for t in d.split() if t not in top) or 'empty'
            dtr, dte = np.array([f(d) for d in dtr], dtype=object), np.array([f(d) for d in dte], dtype=object)
        v = vec(); c = LogisticRegression(max_iter=3000).fit(v.fit_transform(dtr), y[tr])
        out.append(roc_auc_score(y[te], c.predict_proba(v.transform(dte))[:, 1]))
    return float(np.mean(out))


w = C.load_real(); idx = w.set_index('window_id'); res = {'rq1': {}}
for g, d in GEN.items():
    t = C.load_twins(os.path.join(TW, d, 'twins.jsonl'), g, w); res['rq1'][g] = {}
    for name, sel in {'normal': t.in_B, 'attack': t.in_BM & (t.y == 1)}.items():
        s = t[sel]; r = idx.loc[s.seed_id].reset_index()
        docs = np.array([C.window_doc(x) for x in s.itertuples()] + [C.window_doc(x) for x in r.itertuples()], dtype=object)
        y = np.r_[np.ones(len(s)), np.zeros(len(r))]; grp = np.r_[s.seed_id.values, s.seed_id.values]
        res['rq1'][g][name] = dict(as_is=auc_grouped(docs, y, grp),
                                   artifacts_removed=auc_grouped(np.array([clean(x) for x in docs], dtype=object), y, grp),
                                   top50_removed=auc_grouped(docs, y, grp, drop_top=50))
    print(g, {k: {m: round(x, 3) for m, x in v.items()} for k, v in res['rq1'][g].items()}, flush=True)

# (2) background programs: where they appear in real normal windows, and how often normal twins start them
L = lambda j: json.loads(j) if isinstance(j, str) and j else []
n = w[w.in_B]
res['real_normal_where'] = {b: {k: float(100 * n[col].map(lambda j: any(b in str(x.get(key, '')).lower() for x in L(j))).mean())
                                for k, col, key in (('started', 'proc_json', 'process'), ('parent', 'proc_json', 'parent'),
                                                    ('file rows', 'file_json', 'process'), ('network rows', 'net_json', 'process'))}
                            for b in BG}
wd = C.add_docs(w)
for name, f in (('GPT-4.1-mini, one example', 'gpt-4.1-mini/twins.jsonl'), ('GPT-4.1-mini, three examples', 'gpt-4.1-mini_fewshot/twins.jsonl')):
    tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(TW, f), lines=True), 'x', wd)); nb = tw[(tw.y == 0) & tw.in_B]
    res[f'{name}: normal twins starting'] = {b: float(100 * nb.doc.str.split().apply(lambda d: f'p:{b}' in d).mean()) for b in BG}
json.dump(res, open(os.path.join(ROOT, 'final_results', 'rq1_artifacts.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'rq1'}, indent=1))
