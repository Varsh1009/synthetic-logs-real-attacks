#!/usr/bin/env python3
"""Evaluate the start-mark prompt (experiments/new_generation.py --exp startmark) with the main TF-IDF detector
(LR once, RF and XGBoost with five seeds each; per classifier, then the three classifiers with equal weight).

For each GPT model, the twin sets compared are
  one example      the original twins (prompt lists every program of the window)
  start-mark, 3    normal twins rewritten with the split program list and three real normal examples
and for GPT-4.1-mini also
  start-mark, 1    split program list, one example (the only change from the original prompt)
  three examples   the earlier few-shot twins (three examples, original program list)
Attack twins are the same in every set, so differences come from the normal twins.

Per round: AUPRC, false alarms on real normal test windows at the best-F1 threshold (set on twins, as in the paper),
false alarms on the held-out normal twins, and the recall at a threshold set so that 1% of real normal training-day
windows that no twin was written from are flagged (the defender of Sect. 3 has such logs). The real seed windows
give the reference for that last number. Also the share of normal twins that start the four background programs.

Writes final_results/startmark/{rows.csv,summary.json}.     python experiments/eval_startmark.py
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
OUT = os.path.join(ROOT, 'final_results', 'startmark'); os.makedirs(OUT, exist_ok=True)
BG = ('vmtoolsd.exe', 'repmgr.exe', 'tpautoconnect.exe', 'sysmon.exe')
SETS = {'GPT-4.1-mini': [('one example', 'gpt-4.1-mini'), ('three examples', 'gpt-4.1-mini_fewshot'),
                         ('start-mark, 1', 'gpt-4.1-mini_startmark1'), ('start-mark, 3', 'gpt-4.1-mini_startmark3')],
        'GPT-4.1': [('one example', 'gpt-4.1'), ('start-mark, 3', 'gpt-4.1_startmark3')],
        'GPT-5-mini': [('one example', 'gpt-5-mini'), ('start-mark, 3', 'gpt-5-mini_startmark3')],
        'Real seeds': [('real', 'real_seeds')]}


def ensemble(tr, te, held, cal):
    vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc)
    Xs = [vec.transform(d.doc) for d in (te, held, cal)]
    y = te.y.astype(int).values; per = {}
    for det in C.G_DETECTORS:
        runs = []
        for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
            sc, thr, _, _ = C.g_fit_predict(det, seed, Xtr, tr.y, Xs)
            m = all_metrics(te.y, sc[0], thr)
            t_real = float(np.quantile(sc[2], 0.99))
            runs.append(dict(AUPRC=m['AUPRC'], FPR=m['FPR'], recall=m['recall'], FAR_own_twins=float((sc[1] >= thr).mean()),
                             recall_real_thr=float((sc[0][y == 1] > t_real).mean()), FPR_real_thr=float((sc[0][y == 0] > t_real).mean())))
        per[det] = pd.DataFrame(runs).mean()
    return pd.DataFrame(per).T.mean()


w = C.add_docs(C.load_real())
rows, starts = [], {}
seeds_used = set(pd.read_json(os.path.join(TW, 'real_seeds', 'twins.jsonl'), lines=True).seed_id)
cal = w[w.in_B & (w.benign_split == 'train') & ~w.window_id.isin(seeds_used)]
for gen, sets in SETS.items():
    for name, d in sets:
        f = os.path.join(TW, d, 'twins.jsonl')
        if not os.path.exists(f): print('missing', f); continue
        r = pd.read_json(f, lines=True)
        if 'valid_json' in r: r = r[r.valid_json.fillna(True).astype(bool) & r.output.notna()]
        tw = C.add_docs(C.twins_to_windows(r, f'{gen} {name}', w))
        held = tw[tw.in_B & (tw.benign_split == 'rq4_heldout')]
        nb = tw[(tw.y == 0) & tw.in_B]
        starts[f'{gen} | {name}'] = {b: float(100 * nb.doc.str.split().apply(lambda x: f'p:{b}' in x).mean()) for b in BG}
        for fold in C.FOLDS:
            tr_real, te = C.real_fold(w, fold); te = te[te.y.notna()].reset_index(drop=True)
            tr = C.train_sets(fold, tr_real, {name: tw})[name]; tr = tr[tr.y.notna()]
            rows.append(dict(generator=gen, setting=name, fold=fold, n_train=len(tr), **ensemble(tr, te, held, cal)))
        print(pd.DataFrame(rows[-6:]).drop(columns='fold').groupby(['generator', 'setting']).mean().round(3).to_string(), flush=True)

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'rows.csv'), index=False)
M = ['AUPRC', 'FPR', 'recall', 'FAR_own_twins', 'recall_real_thr', 'FPR_real_thr']
summary = {'n_calibration_windows': int(len(cal)), 'background_starts': starts, 'mean': {}, 'tests': {}}
for (g, s), d in R.groupby(['generator', 'setting']):
    summary['mean'][f'{g} | {s}'] = d[M].mean().round(4).to_dict()
for g in ('GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini'):
    base = R[(R.generator == g) & (R.setting == 'one example')].set_index('fold')
    for s in R[R.generator == g].setting.unique():
        if s == 'one example': continue
        x = R[(R.generator == g) & (R.setting == s)].set_index('fold')
        for m in ('AUPRC', 'FPR', 'recall_real_thr'):
            better = (x[m] - base[m]) * (-1 if m == 'FPR' else 1) > 0
            summary['tests'][f'{g} | {s} vs one example | {m}'] = dict(rounds_better=int(better.sum()), p=float(wilcoxon(x[m], base[m]).pvalue))
    seeds = R[R.generator == 'Real seeds'].set_index('fold')
    for s in R[R.generator == g].setting.unique():
        x = R[(R.generator == g) & (R.setting == s)].set_index('fold')
        summary['tests'][f'{g} | {s} vs real seeds | AUPRC'] = dict(rounds_below=int((x.AUPRC < seeds.AUPRC).sum()), p=float(wilcoxon(x.AUPRC, seeds.AUPRC).pvalue))
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(summary['mean'], indent=1))
