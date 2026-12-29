#!/usr/bin/env python3
"""Two checks at the size of the twin sets (TF-IDF detectors only).

1. Which half of the twins does the damage? Train on real or twin normal windows with real or twin attack windows, always for the
   same seeds, so size and attack share do not change:   RR (= real seeds)   TR (twin normal)   RT (twin attack)   TT (= twins)
2. Each attack window appears twice (full and attack-only). Here both versions always fall on the same side of the 80/20
   threshold split; the main experiments split at random.

    python experiments/swap_and_grouped_split.py --fold G1     (one process per round), then   --summarize
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'structure_aware'))
import common as C
OUT = os.path.join(ROOT, 'final_results', 'swap')
TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
GEN = {'Mistral 7B': 'mistral_7b', 'Foundation-Sec 8B': 'foundation-sec-8b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
       'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini', 'Real seeds': 'real_seeds'}


def fit_predict(det, seed, X, y, groups, tests):
    """C.g_fit_predict with a grouped, stratified 80/20 split."""
    y = np.asarray(y).astype(int); pos_w = max(1.0, (y == 0).sum() / max(1, (y == 1).sum()))
    fit, val = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
    assert not set(groups[fit]) & set(groups[val])
    clf = C.g_model(det, seed, pos_w).fit(X[fit], y[fit]); pv = clf.predict_proba(X[val])[:, 1]
    cands = np.unique(np.r_[pv, 0.5])
    thr = float(cands[int(np.argmax([f1_score(y[val], pv >= c, zero_division=0) for c in cands]))])
    return [clf.predict_proba(t)[:, 1] for t in tests], thr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', choices=C.FOLDS); ap.add_argument('--summarize', action='store_true'); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.fold:
        w = C.add_docs(C.load_real())
        T = {g: C.add_docs(C.load_twins(os.path.join(TW, d, 'twins.jsonl'), g, w)) for g, d in GEN.items()}
        tr_real, te = C.real_fold(w, a.fold); te = te[te.y.notna()]; yt = te.y.astype(int).values
        sets = C.train_sets(a.fold, tr_real, T); R = sets['Real seeds']; rows = []
        jobs = [('Real seeds', 'RR', R)]
        for g in GEN:
            if g == 'Real seeds': continue
            S = sets[g]
            jobs += [(g, 'TR', pd.concat([S[S.y == 0], R[R.y == 1]])), (g, 'RT', pd.concat([R[R.y == 0], S[S.y == 1]])), (g, 'TT', S)]
        for g, mix, tr in jobs:
            vec = C.g_vectorizer(); X = vec.fit_transform(tr.doc); Xt = vec.transform(te.doc)
            for det in C.G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
                    (s,), thr = fit_predict(det, seed, X, tr.y, tr.seed_id.values, [Xt]); f = s >= thr
                    rows.append(dict(fold=a.fold, generator=g, mix=mix, detector=det, seed=seed, n_train=len(tr), n_attack=int((tr.y == 1).sum()),
                                     AUPRC=average_precision_score(yt, s), FPR=f[yt == 0].mean(), recall=f[yt == 1].mean()))
            print(a.fold, g, mix, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'rows_{a.fold}.csv'), index=False)
    if a.summarize:
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'rows_*.csv')))])
        r = d.groupby(['generator', 'mix', 'detector', 'fold'])[['AUPRC', 'FPR', 'recall']].mean().groupby(['generator', 'mix', 'fold']).mean()
        r.reset_index().to_csv(os.path.join(OUT, 'per_round.csv'), index=False)
        s = r.groupby(['generator', 'mix']).mean(); s.reset_index().to_csv(os.path.join(OUT, 'summary.csv'), index=False)
        print(s.unstack('mix').round(3).to_string())
        rr = r.xs('Real seeds').xs('RR').AUPRC
        for (g, m), x in r[r.index.get_level_values(1) != 'RR'].groupby(level=[0, 1]):
            print(g, m, 'rounds below real seeds:', int((x.AUPRC.droplevel([0, 1]) < rr).sum()))


if __name__ == '__main__':
    main()
