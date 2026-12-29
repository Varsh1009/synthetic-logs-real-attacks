#!/usr/bin/env python3
"""RQ4 follow-up: does a twin-trained detector reject all logs it was not trained on, or only real ones? And does the threshold matter?

Train on one source (twins of one generator, or the real seed windows) and measure the share of NORMAL windows flagged on
    own / other generators' 50 held-out normal twins (same 50 seeds for every generator), the 50 real windows behind them,
    and the real normal test windows,
at three thresholds: best F1 on the training source (as in the paper), fixed 0.5, and the 99th percentile of the scores of real
normal windows from the training days that no twin was written from (a defender who has real normal logs to calibrate on).

    python experiments/cross_generator.py --fold G1      (one process per round), then   --summarize
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'structure_aware'))
import common as C
from sklearn.metrics import average_precision_score
OUT = os.path.join(ROOT, 'final_results', 'cross_generator')
TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
GEN = {'Mistral 7B': 'mistral_7b', 'Foundation-Sec 8B': 'foundation-sec-8b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
       'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini', 'Real seeds': 'real_seeds'}
ap = argparse.ArgumentParser(); ap.add_argument('--fold', choices=C.FOLDS); ap.add_argument('--summarize', action='store_true'); a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

if a.fold:
    w = C.add_docs(C.load_real())
    T = {g: C.add_docs(C.load_twins(os.path.join(TW, d, 'twins.jsonl'), g, w)) for g, d in GEN.items()}
    held = {g: t[t.in_B & (t.benign_split == 'rq4_heldout')] for g, t in T.items()}
    tr_real, te = C.real_fold(w, a.fold); te = te[te.y.notna()]
    used = set(T['Real seeds'].seed_id)
    cal = w[w.in_B & (w.benign_split == 'train') & ~w.window_id.isin(used)]
    y = te.y.astype(int).values; rows = []
    for src, tr in C.train_sets(a.fold, tr_real, T).items():
        if src == 'real' or src.startswith('real +'): continue
        vec = C.g_vectorizer(); X = vec.fit_transform(tr.doc)
        tests = [vec.transform(d.doc) for d in (te, cal, *held.values())]
        for det in C.G_DETECTORS:
            for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
                sc, thr, _, _ = C.g_fit_predict(det, seed, X, tr.y, tests)
                for name, t in (('f1', thr), ('fixed', 0.5), ('real_normal', float(np.quantile(sc[1], 0.99)))):
                    flag = (lambda s: s > t) if name == 'real_normal' else (lambda s: s >= t)
                    rows.append(dict(fold=a.fold, train_on=src, detector=det, seed=seed, threshold=name, AUPRC=average_precision_score(y, sc[0]),
                                     recall=flag(sc[0])[y == 1].mean(), real_test=flag(sc[0])[y == 0].mean(), n_cal=len(cal),
                                     **{f'on {g}': flag(s).mean() for g, s in zip(held, sc[2:])}))
        print(a.fold, src, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'rows_{a.fold}.csv'), index=False)

if a.summarize:
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'rows_*.csv')))])
    v = [c for c in d if c.startswith('on ')] + ['real_test', 'recall', 'AUPRC']
    det = d.groupby(['threshold', 'train_on', 'detector', 'fold'])[v].mean().groupby(['threshold', 'train_on', 'detector']).mean()
    m = det.groupby(['threshold', 'train_on']).mean()       # seeds, then rounds, then the three classifiers with equal weight
    m.reset_index().to_csv(os.path.join(OUT, 'summary.csv'), index=False); det.reset_index().to_csv(os.path.join(OUT, 'by_detector.csv'), index=False)
    pd.set_option('display.width', 250)
    for t in ('f1', 'fixed', 'real_normal'): print('\nthreshold:', t); print((100 * m.loc[t]).round(1).loc[list(GEN)].to_string())
