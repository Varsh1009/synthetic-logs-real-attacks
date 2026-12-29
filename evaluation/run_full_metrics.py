#!/usr/bin/env python3
"""Rerun every detector on every training set and record every metric.

For each of the six leave-one-CVE-group-out rounds we train on
    real logs | twins from one generator | real logs + those twins
and always test on the REAL windows of the held-out exploit plus the real normal test days (Jul 18-19).

Detectors
    word-based : logistic regression, random forest, XGBoost on TF-IDF window tokens (part 'words')
    graph      : GraphSAGE over the process tree (part 'graph')

Each result row has the full metric set from metrics.py twice: once on the whole test set and once on
attack days only (prefix ad_), where every attack competes with normal windows of the same machine and day.
The word-based rows also store the false-alarm rate on each generator's own held-out normal twins (RQ4).

Rows are appended to a CSV as they finish, so an interrupted run picks up where it stopped.

    python evaluation/run_full_metrics.py --part words
    python evaluation/run_full_metrics.py --part graph --folds G1        (one process per round runs them in parallel)
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'structure_aware')]
from metrics import all_metrics
if '--part' in sys.argv and sys.argv[sys.argv.index('--part') + 1] == 'graph':
    import torch  # load torch's OpenMP before xgboost's, otherwise macOS segfaults
import common as C

ap = argparse.ArgumentParser()
ap.add_argument('--part', choices=['words', 'graph'], required=True)
ap.add_argument('--twins-dir', default=os.path.expanduser('~/Desktop/synthlogs_twins'))
ap.add_argument('--generators', nargs='*', default=['Mistral 7B', 'Qwen 2.5 7B', 'GPT-4.1-mini', 'GPT-4.1-mini graph-first'])
ap.add_argument('--graph-seeds', type=int, default=10)
ap.add_argument('--folds', nargs='*', default=None, choices=['G1', 'G2', 'G3', 'G4', 'G5', 'G6'], help='run only these rounds (to split the graph part over several processes)')
ap.add_argument('--out', default=os.path.join(HERE, '..', 'final_results', 'full_metrics'))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

FILES = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b',
         'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1-mini graph-first': 'gpt-4.1-mini_graph',
         'GPT-4.1': 'gpt-4.1', 'Qwen 2.5 72B': 'qwen2.5_72b', 'GPT-5-mini': 'gpt-5-mini',
         'GPT-4.1-mini + judge': 'gpt-4.1-mini_judge', 'Foundation-Sec 8B': 'foundation-sec-8b',
         'GPT-5-mini + agents': 'gpt-5-mini_agents', 'GPT-5-mini + agents 2': 'gpt-5-mini_agents_r2',
         'Real seeds': 'real_seeds'}   # control, experiments/real_seed_control.py; larger generators via OpenRouter (ESORICS revision)


def load_generator(name):
    r = pd.read_json(os.path.join(args.twins_dir, FILES[name], 'twins.jsonl'), lines=True)
    if 'accepted' in r:                     # graph-first file keeps rejected twins too; never train on them
        r = r[r.accepted]
    return C.twins_to_windows(r, name, w)


def attack_runs(te):
    return np.where(te.y == 1, te.scenario.astype(str) + '|' + te.host.astype(str), None)


def score_row(te, s, thr, aday):
    row = all_metrics(te.y, s, thr, attack_runs(te))
    sub = all_metrics(te.y[aday], s[aday], thr, attack_runs(te[aday]))
    row.update({'ad_' + k: v for k, v in sub.items()})
    return row


class Log:
    """CSV that remembers which (fold, train_on, detector, seed) rows are already done."""
    def __init__(self, path):
        self.path = path
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        self.done = set(map(tuple, self.df[['fold', 'train_on', 'detector', 'seed']].astype(str).values)) if len(self.df) else set()

    def has(self, *k):
        return tuple(map(str, k)) in self.done

    def add(self, rows):
        if not rows: return
        self.df = pd.concat([self.df, pd.DataFrame(rows)], ignore_index=True)
        self.df.to_csv(self.path, index=False)
        self.done |= {tuple(map(str, (r['fold'], r['train_on'], r['detector'], r['seed']))) for r in rows}


w = C.load_real()
twins = {g: load_generator(g) for g in args.generators}
print('twins per generator:', {g: len(t) for g, t in twins.items()}, flush=True)
t0 = time.time()

if args.part == 'words':
    log = Log(os.path.join(args.out, 'words_all_metrics.csv'))
    w = C.add_docs(w)
    twins = {g: C.add_docs(t) for g, t in twins.items()}
    held = {g: t[t.in_B & (t.benign_split == 'rq4_heldout')] for g, t in twins.items()}
    for fold in C.FOLDS:
        tr_real, te = C.real_fold(w, fold)
        te = te[te.y.notna()].reset_index(drop=True)
        aday = te.in_BM.values
        for src, tr in C.train_sets(fold, tr_real, twins).items():
            tr = tr[tr.y.notna()]
            todo = [(d, s) for d in C.G_DETECTORS for s in ([0] if d == 'logreg' else range(C.G_SEEDS))
                    if not log.has(fold, src, d, s)]
            if not todo: continue
            vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            Xh = {g: vec.transform(h.doc) for g, h in held.items() if len(h)}
            rows = []
            for det, seed in todo:
                sc, thr, fair, _ = C.g_fit_predict(det, seed, Xtr, tr.y, [Xte] + list(Xh.values()))
                row = dict(fold=fold, train_on=src, detector=det, seed=seed, threshold=thr, fair_threshold=fair,
                           n_train=len(tr), n_train_attacks=int((tr.y == 1).sum()), **score_row(te, sc[0], thr, aday))
                for g, s in zip(Xh, sc[1:]):
                    row[f'FAR_own_twins_{g}'] = float((s >= thr).mean())
                rows.append(row)
            log.add(rows)
            print(f'{fold} {src}: {len(rows)} runs ({(time.time() - t0) / 60:.0f} min)', flush=True)

else:
    import graph_detector as G
    G.EPOCHS = 40
    torch.set_num_threads(2)
    tag = '_' + '_'.join(args.folds) if args.folds else ''
    log = Log(os.path.join(args.out, f'graph_all_metrics{tag}.csv'))
    for fold in (args.folds or C.FOLDS):
        tr_real, te = G.real_fold(w, fold)
        te = te[te.y.notna()].reset_index(drop=True); tr_real = tr_real[tr_real.y.notna()]
        aday, gte = te.in_BM.values, G.graphs(te)
        sets = {'real': tr_real}
        for g, t in twins.items():
            sets[g] = G.twin_train(t, fold)
            sets[f'real + {g}'] = pd.concat([tr_real, G.twin_train(t, fold)], ignore_index=True)
        for src, tr in sets.items():
            tr = tr[tr.y.notna()]; y = tr.y.astype(int).values
            for seed in range(args.graph_seeds):
                if log.has(fold, src, 'graph', seed): continue
                model, thr, fair = G.fit_gnn(G.graphs(tr), y, G.val_groups(tr), seed)
                s = G.predict(model, gte, False)
                log.add([dict(fold=fold, train_on=src, detector='graph', seed=seed, threshold=thr, fair_threshold=fair,
                              n_train=len(tr), n_train_attacks=int(y.sum()), **score_row(te, s, thr, aday))])
            print(f'{fold} {src}: done ({(time.time() - t0) / 60:.0f} min)', flush=True)
print('finished in', round((time.time() - t0) / 60), 'min')
