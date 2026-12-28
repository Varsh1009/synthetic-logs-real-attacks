#!/usr/bin/env python3
"""Experiment: which generator habits cause the false alarms, and can they be removed?

Word-based detectors trained on twins flag many REAL normal windows (RQ4). Token attribution
(logistic regression weights times the tokens present in flagged real normal windows) points at
command-line words: the monitoring agent's `muuid` and path words such as `windows`, `system32`.
Real windows almost all carry them; the twins put them mostly in attack windows.

Each variant changes ONE thing and keeps the same rounds, detectors, seeds and thresholds as
evaluation/run_full_metrics.py, so the 'original' variant reproduces the main results.

  original      twins as generated
  muuid_fixed   every twin gets the monitoring agent's command word, as every real window has
                (a post-hoc fix a defender could apply without any attack data)
  no_placeholders  placeholder values (example.com, documentation IPs, ...) removed from twins
  no_cmd_words  the detector ignores command-line words altogether (train AND test)
  real_normal   twins supply only the attack windows; normal windows come from real logs
                (the realistic scarce-attack setting: normal logs are plentiful, attacks are not)
  only_proc / only_cmd / only_file / only_net
                the detector sees one family of tokens only (programs and parent-child links /
                command-line words / file activity / network activity), train AND test: where does
                the generator signal live?
  real_vocab    the detector may only use tokens that occur in the real training windows of the round,
                so anything the generator invented is invisible to it

The pseudo-generator 'real' trains on the round's real windows instead of twins. It is the control for the
detector-side variants: a restricted detector may raise false alarms simply because it sees less.

Rows go to final_results/ablation/shortcut_rows.csv; an interrupted run continues where it stopped.

    python experiments/shortcut_ablation.py --generators 'GPT-4.1-mini' --variants muuid_fixed
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
from metrics import all_metrics

FILES = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
         'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini',
         'Foundation-Sec 8B': 'foundation-sec-8b', 'Real seeds': 'real_seeds'}   # last one: control, see real_seed_control.py
VARIANTS = ['original', 'muuid_fixed', 'no_placeholders', 'no_cmd_words', 'real_normal',
            'only_proc', 'only_cmd', 'only_file', 'only_net', 'real_vocab']
FAMILY = {'only_proc': ('p:', 'e:', 'pc:'), 'only_cmd': ('c:',), 'only_file': ('f:', 'fd:'), 'only_net': ('n:', 'na:', 'nd:')}

ap = argparse.ArgumentParser()
ap.add_argument('--generators', nargs='+', default=list(FILES))
ap.add_argument('--variants', nargs='+', default=VARIANTS, choices=VARIANTS)
ap.add_argument('--twins-dir', default=os.path.expanduser('~/Desktop/synthlogs_twins'))
ap.add_argument('--out', default=os.path.join(ROOT, 'final_results', 'ablation', 'shortcut_rows.csv'))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)


def drop_tokens(doc, keep):
    toks = [t for t in doc.split() if keep(t)]
    return ' '.join(toks) or 'empty'


def is_placeholder(tok):
    return bool(C.FP.search(tok.replace('_', ' ')))


def transform(df, variant, is_twin):
    """Return a copy of df with the 'doc' column changed for this variant."""
    df = df.copy()
    if variant == 'muuid_fixed' and is_twin:
        df['doc'] = [d if 'c:muuid' in d.split() else d + ' c:muuid' for d in df.doc]
    elif variant == 'no_placeholders' and is_twin:
        df['doc'] = [drop_tokens(d, lambda t: not is_placeholder(t)) for d in df.doc]
    elif variant == 'no_cmd_words':                       # detector-side ablation: train and test
        df['doc'] = [drop_tokens(d, lambda t: not t.startswith('c:')) for d in df.doc]
    elif variant in FAMILY:
        df['doc'] = [drop_tokens(d, lambda t: t.startswith(FAMILY[variant])) for d in df.doc]
    return df


def done_keys(path):
    if not os.path.exists(path): return set(), pd.DataFrame()
    d = pd.read_csv(path)
    return set(map(tuple, d[['generator', 'variant', 'fold', 'detector', 'seed']].astype(str).values)), d


done, prev = done_keys(args.out)
w = C.add_docs(C.load_real())
t0 = time.time()
for gname in args.generators:
    control = gname == 'real'
    if control:
        assert not set(args.variants) & {'muuid_fixed', 'no_placeholders', 'real_normal', 'real_vocab'}, 'twin-side variants need twins'
        tw = None
    else:
        tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(args.twins_dir, FILES[gname], 'twins.jsonl'), lines=True), gname, w))
    held_all = None if control else tw[tw.in_B & (tw.benign_split == 'rq4_heldout')]
    for variant in args.variants:
        for fold in C.FOLDS:
            tr_real, te = C.real_fold(w, fold)
            te = te[te.y.notna()].reset_index(drop=True)
            syn = tr_real if control else C.train_sets(fold, tr_real, {gname: tw})[gname]
            if variant == 'real_normal':
                tr = pd.concat([tr_real[tr_real.y == 0], syn[syn.y == 1]], ignore_index=True)
            else:
                tr = syn
            tr = transform(tr[tr.y.notna()], variant, is_twin=not control and variant != 'real_normal')
            te_v = transform(te, variant, is_twin=False)
            held = te_v.iloc[:1] if control else transform(held_all, variant, is_twin=True)   # control: placeholder row, not reported
            if variant == 'real_vocab':
                real_tokens = {t for d in tr_real.doc for t in d.split()}
                keep = lambda t: t in real_tokens
                tr, te_v, held = [x.assign(doc=[drop_tokens(d, keep) for d in x.doc]) for x in (tr, te_v, held)]
            todo = [(d, s) for d in C.G_DETECTORS for s in ([0] if d == 'logreg' else range(C.G_SEEDS))
                    if (gname, variant, fold, d, str(s)) not in done]
            if not todo: continue
            vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc)
            Xte, Xh = vec.transform(te_v.doc), vec.transform(held.doc)
            rows = []
            for det, seed in todo:
                (s_te, s_h), thr, fair, _ = C.g_fit_predict(det, seed, Xtr, tr.y, [Xte, Xh])
                m = all_metrics(te_v.y, s_te, thr)
                rows.append(dict(generator=gname, variant=variant, fold=fold, detector=det, seed=seed, threshold=thr,
                                 n_train=len(tr), n_train_attacks=int((tr.y == 1).sum()),
                                 AUPRC=m['AUPRC'], AUROC=m['AUROC'], recall_at_1pct_FPR=m['recall_at_1pct_FPR'],
                                 F1=m['F1'], MCC=m['MCC'], FPR=m['FPR'], recall=m['recall'],
                                 FAR_own_twins=np.nan if control else float((s_h >= thr).mean())))
            out = pd.DataFrame(rows)
            out.to_csv(args.out, mode='a', header=not os.path.exists(args.out), index=False)
            print(f'{gname} {variant} {fold}: {len(rows)} runs ({(time.time() - t0) / 60:.0f} min)', flush=True)
print('finished in', round((time.time() - t0) / 60), 'min')
