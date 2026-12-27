#!/usr/bin/env python3
"""Experiment: how does the harm grow with the share of twins in the training data?

All real training windows of a round are kept; twins from one generator are added at a rate f:
f < 1 adds a random subset (stratified by label, fixed seed), f > 1 repeats the twins f times.
f = 1 is the 'real + twins' setting of the main results. We test on the real held-out exploit and the
real normal test days, as everywhere else.

Detectors: logistic regression (one run) and random forest / XGBoost with seeds 0 and 1 (the main
results use five; two keep this sweep affordable). Rows go to final_results/ablation/mixing_rows_<gen>.csv.

    python experiments/mixing_ratio.py --generators 'GPT-4.1-mini'
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

FILES = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
         'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini'}
ap = argparse.ArgumentParser()
ap.add_argument('--generators', nargs='+', default=list(FILES))
ap.add_argument('--factors', nargs='+', type=float, default=[0, 0.25, 0.5, 1, 2, 4])
ap.add_argument('--seeds', type=int, default=2)
ap.add_argument('--twins-dir', default=os.path.expanduser('~/Desktop/synthlogs_twins'))
ap.add_argument('--outdir', default=os.path.join(ROOT, 'final_results', 'ablation'))
args = ap.parse_args()


def add_twins(real, syn, f, seed=0):
    if f == 0: return real
    if f < 1:
        part = syn.groupby('y', group_keys=False).apply(lambda d: d.sample(frac=f, random_state=seed))
    else:
        part = pd.concat([syn] * int(round(f)), ignore_index=True)
    return pd.concat([real, part], ignore_index=True)


w = C.add_docs(C.load_real())
t0 = time.time()
for gname in args.generators:
    out = os.path.join(args.outdir, f"mixing_rows_{gname.replace(' ', '_').replace('.', '_')}.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); d['factor'] = d.factor.astype(float); done = set(map(tuple, d[['factor', 'fold', 'detector', 'seed']].astype(str).values))
    tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(args.twins_dir, FILES[gname], 'twins.jsonl'), lines=True), gname, w))
    for f in args.factors:
        for fold in C.FOLDS:
            tr_real, te = C.real_fold(w, fold)
            te = te[te.y.notna()].reset_index(drop=True); tr_real = tr_real[tr_real.y.notna()]
            syn = C.train_sets(fold, tr_real, {gname: tw})[gname]; syn = syn[syn.y.notna()]
            tr = add_twins(tr_real, syn, f)
            todo = [(d, s) for d in C.G_DETECTORS for s in ([0] if d == 'logreg' else range(args.seeds))
                    if (str(float(f)), fold, d, str(s)) not in done]
            if not todo: continue
            vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            share = float((~tr.window_id.isin(tr_real.window_id)).mean())
            rows = []
            for det, seed in todo:
                (s_te,), thr, fair, _ = C.g_fit_predict(det, seed, Xtr, tr.y, [Xte])
                m = all_metrics(te.y, s_te, thr)
                rows.append(dict(generator=gname, factor=f, synthetic_share=share, fold=fold, detector=det, seed=seed,
                                 n_train=len(tr), AUPRC=m['AUPRC'], recall_at_1pct_FPR=m['recall_at_1pct_FPR'],
                                 MCC=m['MCC'], FPR=m['FPR'], recall=m['recall'], threshold=thr))
            pd.DataFrame(rows).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
            print(f'{gname} f={f} {fold}: share {share:.2f}, {len(rows)} runs ({(time.time() - t0) / 60:.0f} min)', flush=True)
print('finished in', round((time.time() - t0) / 60), 'min')
