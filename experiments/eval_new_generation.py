#!/usr/bin/env python3
"""Evaluate the two review experiments from experiments/new_generation.py with the main TF-IDF detector
(LR once, RF and XGBoost with five seeds each; scores averaged per classifier, then the three classifiers).

  unseen   round g: all real training windows of the round (the five other exploit groups and the normal days)
           + the synthetic attack windows the LLM wrote for g from its description only ('specific')
           or from a generic description ('generic'), against the same real training windows alone.
  fewshot  GPT-4.1-mini twins whose normal windows were rewritten with three real examples, against the original
           GPT-4.1-mini twins: AUPRC, false alarms on real normal windows and on held-out normal twins.

Writes final_results/review_experiments/{unseen,fewshot}_rows.csv and summary.json.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
OUT = os.path.join(ROOT, 'final_results', 'review_experiments'); os.makedirs(OUT, exist_ok=True)


def ensemble(tr, te, extra=()):
    vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xs = [vec.transform(te.doc)] + [vec.transform(e.doc) for e in extra]
    per = {}
    for det in C.G_DETECTORS:
        runs = []
        for seed in ([0] if det == 'logreg' else range(C.G_SEEDS)):
            scores, thr, _, _ = C.g_fit_predict(det, seed, Xtr, tr.y, Xs)
            m = all_metrics(te.y, scores[0], thr)
            runs.append(dict(AUPRC=m['AUPRC'], FPR=m['FPR'], recall=m['recall'],
                             **({'FAR_own_twins': float((scores[1] >= thr).mean())} if extra else {})))
        per[det] = pd.DataFrame(runs).mean()
    return pd.DataFrame(per).T.mean()                         # each classifier counts for one third


w = C.add_docs(C.load_real())
summary = {}

# ---------------- unseen attacks ----------------
p = os.path.join(TW, 'gpt-4.1-mini_unseen', 'windows.jsonl')
if os.path.exists(p):
    r = pd.read_json(p, lines=True)
    r = r.assign(condition='BM', has_attack=True, rq4_heldout=False, attempts=r.get('attempts', 1))
    rows = []
    for fold in C.FOLDS:
        tr_real, te = C.real_fold(w, fold)
        tr_real = tr_real[tr_real.y.notna()]; te = te[te.y.notna()].reset_index(drop=True)
        rows.append(dict(fold=fold, setting='real only', n_synth=0, **ensemble(tr_real, te)))
        for variant in ('specific', 'generic'):
            x = r[(r.cve_group == fold) & (r.variant == variant)]
            syn = C.add_docs(C.twins_to_windows(x, f'unseen_{variant}_{fold}', w)).assign(cve_group=fold)
            rows.append(dict(fold=fold, setting=f'real + {variant}', n_synth=len(syn),
                             **ensemble(pd.concat([tr_real, syn], ignore_index=True), te)))
        print(pd.DataFrame(rows[-3:]).round(3).to_string(), flush=True)
    U = pd.DataFrame(rows); U.to_csv(os.path.join(OUT, 'unseen_rows.csv'), index=False)
    piv = U.pivot(index='fold', columns='setting', values='AUPRC')
    summary['unseen'] = {s: U[U.setting == s][['AUPRC', 'FPR', 'recall', 'n_synth']].mean().round(4).to_dict() for s in U.setting.unique()}
    for s in ('real + specific', 'real + generic'):
        d = piv[s] - piv['real only']
        summary['unseen'][s]['rounds_better'] = int((d > 0).sum())
        summary['unseen'][s]['wilcoxon_p'] = float(wilcoxon(piv[s], piv['real only']).pvalue)
    d = piv['real + specific'] - piv['real + generic']
    summary['unseen']['specific_vs_generic'] = dict(rounds_better=int((d > 0).sum()), wilcoxon_p=float(wilcoxon(piv['real + specific'], piv['real + generic']).pvalue))

# ---------------- few-shot normal twins ----------------
p = os.path.join(TW, 'gpt-4.1-mini_fewshot', 'twins.jsonl')
if os.path.exists(p):
    rows = []
    for name, f in [('one example', os.path.join(TW, 'gpt-4.1-mini', 'twins.jsonl')), ('three examples', p)]:
        tw = C.add_docs(C.twins_to_windows(pd.read_json(f, lines=True), 'GPT-4.1-mini ' + name, w))
        held = tw[tw.in_B & (tw.benign_split == 'rq4_heldout')]
        for fold in C.FOLDS:
            tr_real, te = C.real_fold(w, fold)
            te = te[te.y.notna()].reset_index(drop=True)
            tr = C.train_sets(fold, tr_real, {name: tw})[name]; tr = tr[tr.y.notna()]
            rows.append(dict(setting=name, fold=fold, n_train=len(tr), **ensemble(tr, te, extra=[held])))
        print(pd.DataFrame(rows[-6:]).round(3).to_string(), flush=True)
    Fs = pd.DataFrame(rows); Fs.to_csv(os.path.join(OUT, 'fewshot_rows.csv'), index=False)
    summary['fewshot'] = {s: Fs[Fs.setting == s][['AUPRC', 'FPR', 'recall', 'FAR_own_twins']].mean().round(4).to_dict() for s in Fs.setting.unique()}
    a, b = (Fs[Fs.setting == s].set_index('fold') for s in ('one example', 'three examples'))
    for m in ('AUPRC', 'FPR'):
        summary['fewshot'][f'{m}_rounds_better'] = int(((b[m] - a[m]) * (1 if m == 'AUPRC' else -1) > 0).sum())
        summary['fewshot'][f'{m}_wilcoxon_p'] = float(wilcoxon(b[m], a[m]).pvalue)

json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(summary, indent=1))
