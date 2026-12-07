#!/usr/bin/env python3
"""Bring the graph-first GPT runs into the full-metrics tables.

The graph-first twins were scored once, right after they were generated (final_results/structure_aware/).
Those saved runs have AUROC, AUPRC, precision, recall and the false-alarm rate for every round and seed.
The test set of each round is fixed (real windows of the held-out exploit + real normal test days), so the
number of attack windows P and normal windows N is known, and the confusion matrix follows exactly:

    TP = recall * P      FP = FAR * N      FN = P - TP      TN = N - FP

From those four counts we compute every thresholded metric (accuracy, balanced accuracy, specificity, NPV,
F1, F2, MCC, kappa, G-mean, FPR, FNR) with the same formulas as metrics.py. Metrics that need the raw scores
and were not saved (Brier, log loss, recall at 0.1% FPR) are left empty for these rows.

The script checks itself: precision recomputed from the counts must match the saved precision.
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'structure_aware')]
import common as C

SRC = os.path.join(HERE, '..', 'final_results', 'structure_aware')
OUT = os.path.join(HERE, '..', 'final_results', 'full_metrics')
NAME = {'GPT-4.1-mini + graph': 'GPT-4.1-mini graph-first', 'real + GPT-4.1-mini + graph': 'real + GPT-4.1-mini graph-first',
        'llm_gpt-4.1-mini+graph': 'GPT-4.1-mini graph-first', 'real + llm_gpt-4.1-mini+graph': 'real + GPT-4.1-mini graph-first'}


def from_counts(tp, fp, tn, fn):
    P, N = tp + fn, tn + fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec, spec = (tp / P if P else 0.0), (tn / N if N else 0.0)
    npv = tn / (tn + fn) if tn + fn else 0.0
    acc = (tp + tn) / (P + N)
    pe = ((tp + fp) * P + (tn + fn) * N) / (P + N) ** 2
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return dict(accuracy=acc, balanced_accuracy=(rec + spec) / 2, precision=prec, recall=rec, specificity=spec, NPV=npv,
                F1=2 * prec * rec / (prec + rec) if prec + rec else 0.0, F2=5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0,
                MCC=(tp * tn - fp * fn) / den if den else 0.0, kappa=(acc - pe) / (1 - pe) if pe < 1 else 0.0,
                G_mean=np.sqrt(rec * spec), FPR=1 - spec, FNR=1 - rec, TP=tp, FP=fp, TN=tn, FN=fn)


def rebuild(r, P, N):
    tp = int(round(r['recall'] * P)); fp = int(round(r['FAR_real_benign'] * N))
    m = from_counts(tp, fp, N - fp, P - tp)
    if abs(m['precision'] - r['precision']) > 1e-6 and tp + fp:
        raise ValueError(f'counts do not reproduce saved precision: {r.fold} {r.train_on}')
    keep = ['AUROC', 'AUPRC', 'recall_at_1pct_FPR', 'FPR_at_90pct_recall', 'attacks_caught']
    out = {k: r[k] for k in keep if k in r and pd.notna(r[k])}
    out.update(m)
    return out


w = C.load_real()
size, size_ad = {}, {}
for g in C.FOLDS:
    _, te = C.real_fold(w, g); te = te[te.y.notna()]
    size[g] = (int((te.y == 1).sum()), int((te.y == 0).sum()))
    ad = te[te.in_BM]; size_ad[g] = (int((ad.y == 1).sum()), int((ad.y == 0).sum()))

# word-based detectors
g1 = pd.read_csv(os.path.join(SRC, 'g1_structured.csv'))
g1 = g1[g1.train_on.isin(['GPT-4.1-mini + graph', 'real + GPT-4.1-mini + graph'])]
ad = pd.read_csv(os.path.join(SRC, 'g1_attackday_structured.csv'))
ad = ad.set_index(['fold', 'train_on', 'detector', 'seed']).AUPRC
rows = []
for _, r in g1.iterrows():
    row = dict(fold=r.fold, train_on=NAME[r.train_on], detector=r.detector, seed=r.seed, threshold=r.threshold,
               n_train=r.n_train, n_train_attacks=r.n_train_attacks, source='saved graph-first run', **rebuild(r, *size[r.fold]))
    key = (r.fold, r.train_on, r.detector, r.seed)
    if key in ad.index: row['ad_AUPRC'] = ad[key]
    for c in r.index:
        if c.startswith('FAR_heldout_'):
            row['FAR_own_twins_' + c[12:].replace('GPT-4.1-mini + graph', 'GPT-4.1-mini graph-first')] = r[c]
    rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'words_graph_first_saved.csv'), index=False)

# graph detector
gn = pd.read_csv(os.path.join(SRC, 'gnn_transfer_structured.csv'))
gn = gn[(gn.detector == 'gnn') & gn.train_on.isin(['llm_gpt-4.1-mini+graph', 'real + llm_gpt-4.1-mini+graph'])]
rows = []
for _, r in gn.iterrows():
    row = dict(fold=r.fold, train_on=NAME[r.train_on], detector='graph', seed=r.seed, n_train=r.n_train,
               n_train_attacks=r.n_train_attacks, source='saved graph-first run', **rebuild(r, *size[r.fold]))
    sub = pd.Series({k[:-10]: v for k, v in r.items() if k.endswith('_attackday')})
    row.update({'ad_' + k: v for k, v in rebuild(sub, size_ad[r.fold][0], int(r.n_benign_attackday)).items()})
    rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'graph_graph_first_saved.csv'), index=False)
print('imported', len(g1), 'word-based and', len(gn), 'graph-detector runs; test sizes (attacks, normal):', size)
