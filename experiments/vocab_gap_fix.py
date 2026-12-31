#!/usr/bin/env python3
"""Defender-side fix for RQ4: drop the words on which twins and real normal logs disagree most.

A defender has real normal logs from the training days (July 15-17) but no real attacks of the new exploit.
For each round we rank words by  df(real normal training-day windows) - df(normal twins of the round),
where df is the share of windows that contain the word, i.e. words that real machines nearly always log but the
generator leaves out of its normal windows. The top k words are removed from the vocabulary (train and test),
and the full TF-IDF detector (LR once, RF and XGBoost with five seeds each, same settings and threshold rule
as the main runs) is retrained. No test window is used to choose the words.

k = 0 reproduces the main results. Rows: final_results/vocab_gap/rows.csv; summary.json.
    python experiments/vocab_gap_fix.py
"""
import json, os, sys, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
FILES = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
         'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini',
         'Foundation-Sec 8B': 'foundation-sec-8b'}
KS = [0, 10, 50, 200]
OUT = os.path.join(ROOT, 'final_results', 'vocab_gap'); os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, 'rows.csv')
done = set(map(tuple, pd.read_csv(path)[['generator', 'fold', 'k']].astype(str).values)) if os.path.exists(path) else set()


def df_share(docs):
    s = pd.Series([t for d in docs for t in set(d.split())]).value_counts()
    return s / max(1, len(docs))


w = C.add_docs(C.load_real()); t0 = time.time()
for gname, f in FILES.items():
    tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(TW, f, 'twins.jsonl'), lines=True), gname, w))
    held_all = tw[tw.in_B & (tw.benign_split == 'rq4_heldout')]
    for fold in C.FOLDS:
        tr_real, te = C.real_fold(w, fold)
        te = te[te.y.notna()].reset_index(drop=True)
        tr = C.train_sets(fold, tr_real, {gname: tw})[gname]; tr = tr[tr.y.notna()]
        gap = df_share(tr_real[tr_real.y == 0].doc).sub(df_share(tr[tr.y == 0].doc), fill_value=0).sort_values(ascending=False)
        for k in KS:
            if (gname, fold, str(k)) in done: continue
            ban = set(gap.index[:k])
            keep = lambda d: ' '.join(t for t in d.split() if t not in ban) or 'empty'
            trk, tek, hk = [x.assign(doc=[keep(d) for d in x.doc]) for x in (tr, te, held_all)]
            vec = C.g_vectorizer(); Xtr = vec.fit_transform(trk.doc); Xte, Xh = vec.transform(tek.doc), vec.transform(hk.doc)
            rows = []
            for det in C.G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
                    (s_te, s_h), thr, _, _ = C.g_fit_predict(det, seed, Xtr, trk.y, [Xte, Xh])
                    m = all_metrics(tek.y, s_te, thr)
                    rows.append(dict(generator=gname, fold=fold, k=k, detector=det, seed=seed, AUPRC=m['AUPRC'],
                                     FPR=m['FPR'], recall=m['recall'], FAR_own_twins=float((s_h >= thr).mean()),
                                     removed=' '.join(list(gap.index[:min(k, 10)]))))
            pd.DataFrame(rows).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
            print(f'{gname} {fold} k={k} ({(time.time() - t0) / 60:.0f} min)', flush=True)

R = pd.read_csv(path)
# same aggregation as the paper: mean over seeds per classifier, then mean of the three classifiers, then over rounds
per = R.groupby(['generator', 'k', 'fold', 'detector'])[['AUPRC', 'FPR', 'recall', 'FAR_own_twins']].mean().groupby(['generator', 'k', 'fold']).mean()
summ = per.groupby(['generator', 'k']).mean().round(4)
lost = (per.AUPRC.unstack('k').sub(per.AUPRC.unstack('k')[0], axis=0))
out = {g: {int(k): summ.loc[(g, k)].to_dict() for k in KS} for g in FILES}
json.dump(out, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(summ.to_string())
