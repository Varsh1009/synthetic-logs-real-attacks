#!/usr/bin/env python3
"""RQ1 check: keep a twin and the real window it was written from in the same fold. Also lists the words that separate them.
Writes final_results/rq1_grouped.json"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'structure_aware'))
import common as C
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
GEN = {'Mistral 7B': 'mistral_7b', 'Foundation-Sec 8B': 'foundation-sec-8b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
       'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini'}
w = C.load_real(); idx = w.set_index('window_id'); res = {}
def fit(docs, y):
    v = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True); X = v.fit_transform(docs)
    return v, LogisticRegression(max_iter=3000).fit(X, y)
for g, d in GEN.items():
    t = C.load_twins(os.path.join(TW, d, 'twins.jsonl'), g, w); res[g] = {}
    for name, sel in {'normal': t.in_B, 'attack': t.in_BM & (t.y == 1), 'attack only': t.in_M}.items():
        s = t[sel]; r = idx.loc[s.seed_id].reset_index()
        if name == 'attack only': r = C.malicious_view(r)
        docs = np.array([C.window_doc(x) for x in s.itertuples()] + [C.window_doc(x) for x in r.itertuples()], dtype=object)
        y = np.r_[np.ones(len(s)), np.zeros(len(r))]; grp = np.r_[s.seed_id.values, s.seed_id.values]; auc = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(docs, y, grp):
            assert not set(grp[tr]) & set(grp[te])
            v, c = fit(docs[tr], y[tr]); auc.append(roc_auc_score(y[te], c.predict_proba(v.transform(docs[te]))[:, 1]))
        v, c = fit(docs, y); n = np.array(v.get_feature_names_out()); o = np.argsort(c.coef_[0])
        res[g][name] = dict(auc_grouped=float(np.mean(auc)), auc_original=C.c2st(s, r), twin_words=list(n[o[::-1][:8]]), real_words=list(n[o[:8]]))
    print(g, {k: (round(x['auc_grouped'], 3), round(x['auc_original'], 3)) for k, x in res[g].items()}); print('   twin:', res[g]['normal']['twin_words'], '\n   real:', res[g]['normal']['real_words'])
json.dump(res, open(os.path.join(ROOT, 'final_results', 'rq1_grouped.json'), 'w'), indent=1)
