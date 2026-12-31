#!/usr/bin/env python3
"""Which words make twin-trained detectors flag real normal windows, and are they few or many?

For every generator and round, LR and XGBoost (seed 0, same settings and threshold rule as the main runs)
are trained on the twins of that round. For each real normal TEST window that a detector flags, we split its
score into per-word contributions (LR: weight x TF-IDF value; XGBoost: its built-in SHAP values, pred_contribs).
We then ask how concentrated the push towards 'attack' is: what share of the positive contribution comes from
the top 1, 10 and 50 words of that detector.

Second test, without looking at test windows: rank words by how much they push the REAL NORMAL windows of the
training days (July 15-17, which a defender has) towards 'attack', remove the top k words from the vocabulary
(train and test), retrain and measure false alarms again. If a few words caused the alarms, removing them
would bring false alarms close to the real-seed baseline.

    python experiments/feature_attribution.py
Writes final_results/feature_attribution/{rows.csv,top_words.csv,summary.json}.
"""
import json, os, sys
import numpy as np, pandas as pd
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
FILES = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
         'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini',
         'Foundation-Sec 8B': 'foundation-sec-8b'}
KS = [0, 10, 50, 200]
OUT = os.path.join(ROOT, 'final_results', 'feature_attribution'); os.makedirs(OUT, exist_ok=True)


def contribs(det, clf, X):
    """Per-window, per-word contribution to the attack score (log-odds scale)."""
    if det == 'logreg':
        return X.multiply(clf.coef_[0]).tocsr()
    c = clf.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return c[:, :-1]                                       # last column is the bias


def family(tok):
    for name, pre in [('program / parent-child', ('p:', 'e:', 'pc:')), ('command line', ('c:',)),
                      ('file', ('f:', 'fd:')), ('network', ('n:', 'na:', 'nd:'))]:
        if tok.startswith(pre): return name
    return 'other'


w = C.add_docs(C.load_real())
rows, tops = [], []
for gname, f in FILES.items():
    tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(TW, f, 'twins.jsonl'), lines=True), gname, w))
    for fold in C.FOLDS:
        tr_real, te = C.real_fold(w, fold)
        te = te[te.y.notna()].reset_index(drop=True)
        tr = C.train_sets(fold, tr_real, {gname: tw})[gname]; tr = tr[tr.y.notna()]
        normal_days = tr_real[tr_real.y == 0]                # real normal windows a defender already has
        for det in ['logreg', 'xgboost']:
            banned = set()
            for k in KS:
                keep = lambda d: ' '.join(t for t in d.split() if t not in banned) or 'empty'
                trk, tek, ndk = [x.assign(doc=[keep(d) for d in x.doc]) for x in (tr, te, normal_days)]
                vec = C.g_vectorizer(); Xtr = vec.fit_transform(trk.doc)
                Xte, Xnd = vec.transform(tek.doc), vec.transform(ndk.doc)
                (s_te, s_nd), thr, _, clf = C.g_fit_predict(det, 0, Xtr, trk.y, [Xte, Xnd])
                y = tek.y.values.astype(int)
                fpr = float((s_te[y == 0] >= thr).mean())
                m = all_metrics(y, s_te, thr)
                r = dict(generator=gname, fold=fold, detector=det, k_removed=k, FPR=fpr, threshold=thr, AUPRC=m['AUPRC'], recall=m['recall'])
                vocab = np.array(vec.get_feature_names_out())
                if k == 0:
                    flagged = np.where((y == 0) & (s_te >= thr))[0]
                    r['n_flagged'] = len(flagged)
                    if len(flagged):
                        c = contribs(det, clf, Xte[flagged])
                        pos = np.asarray(c.sum(0)).ravel() if det == 'logreg' else c.sum(0)
                        pos = np.clip(pos, 0, None); tot = pos.sum()
                        order = np.argsort(-pos)
                        for n in (1, 10, 50):
                            r[f'share_top{n}'] = float(pos[order[:n]].sum() / tot) if tot > 0 else np.nan
                        for i in order[:15]:
                            tops.append(dict(generator=gname, fold=fold, detector=det, token=vocab[i],
                                             family=family(vocab[i]), share=float(pos[i] / tot)))
                        fam = pd.Series(pos, index=[family(t) for t in vocab]).groupby(level=0).sum() / tot
                        for name, v in fam.items(): r[f'fam_{name}'] = float(v)
                    # ranking for the removal test, from training-day real normal windows only
                    cn = contribs(det, clf, Xnd)
                    push = np.asarray(cn.sum(0)).ravel() if det == 'logreg' else cn.sum(0)
                    ranking = [vocab[i] for i in np.argsort(-push) if push[i] > 0]
                if k < KS[-1]:
                    banned = set(ranking[:KS[KS.index(k) + 1]])
                rows.append(r)
            print(gname, fold, det, [round(x['FPR'], 3) for x in rows[-len(KS):]], flush=True)

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'rows.csv'), index=False)
T = pd.DataFrame(tops); T.to_csv(os.path.join(OUT, 'top_words.csv'), index=False)
summ = {}
for (g, d), x in R.groupby(['generator', 'detector']):
    b = x[x.k_removed == 0]
    summ[f'{g}|{d}'] = dict(
        FPR_by_k={int(k): float(x[x.k_removed == k].FPR.mean()) for k in KS},
        AUPRC_by_k={int(k): float(x[x.k_removed == k].AUPRC.mean()) for k in KS},
        recall_by_k={int(k): float(x[x.k_removed == k].recall.mean()) for k in KS},
        share_top1=float(b.share_top1.mean()), share_top10=float(b.share_top10.mean()), share_top50=float(b.share_top50.mean()),
        families={c[4:]: float(b[c].mean()) for c in b.columns if c.startswith('fam_')},
        top_words=T[(T.generator == g) & (T.detector == d)].groupby('token').share.sum().div(6).sort_values(ascending=False).head(8).round(3).to_dict())
json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1)[:6000])
