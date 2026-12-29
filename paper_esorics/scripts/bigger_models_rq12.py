"""RQ1 and RQ2 measures for every generator, including the larger ones added for ESORICS (GPT-4.1, Qwen 2.5 72B).

The three original generators are recomputed too, as a check that the new numbers are comparable with the paper.
Same functions as structure_aware/common.py (C2ST, chain overlap, placeholders) and paper/scripts/recompute_unbacked.py.

Usage: python paper_esorics/scripts/bigger_models_rq12.py <twins dir> <out json>
"""
import json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'structure_aware'))
from common import (load_real, twins_to_windows, malicious_view, chain_report, c2st, has_fp, has_self_label,
                    add_docs, _rows, _exe, jac)

TW, OUT = sys.argv[1], sys.argv[2]
GEN = {'Mistral 7B': 'mistral_7b', 'Qwen 2.5 7B': 'qwen2.5_7b', 'Qwen 2.5 72B': 'qwen2.5_72b',
       'GPT-4.1-mini': 'gpt-4.1-mini', 'GPT-4.1': 'gpt-4.1', 'GPT-5-mini': 'gpt-5-mini',
       'GPT-4.1-mini + judge': 'gpt-4.1-mini_judge', 'Foundation-Sec 8B': 'foundation-sec-8b',
       'GPT-5-mini + agents': 'gpt-5-mini_agents',
       'GPT-5-mini + agents 2': 'gpt-5-mini_agents_r2'}
w = load_real()
seeds = w.set_index('window_id')
raw, T = {}, {}
for m, d in GEN.items():
    p = Path(TW) / d / 'twins.jsonl'
    if p.exists():
        raw[m] = pd.read_json(p, lines=True)
        T[m] = twins_to_windows(raw[m], m, w)
print('twins:', {m: len(t) for m, t in T.items()})


def jaccard_sets(df):
    S = dict(process=Counter(), parent_child=Counter(), seq3=Counter(), cmd_token=Counter())
    for r in df.itertuples():
        pr = sorted(_rows(r.proc_json), key=lambda x: float(x.get('t') or 0))
        seq = [f"{'c' if x.get('event') == 'process_create' else 't'}:{_exe(x.get('process'))}" for x in pr]
        for x in pr:
            p = _exe(x.get('process')); S['process'][p] += 1
            if x.get('event') == 'process_create':
                S['parent_child'][f"{_exe(x.get('parent')) or '-'}>{p}"] += 1
            if x.get('cmd'):
                S['cmd_token'].update(re.findall(r'[a-z][a-z0-9_.-]{2,}', str(x['cmd']).lower()))
        S['seq3'].update('|'.join(seq[i:i + 3]) for i in range(len(seq) - 2))
    return S


def j_mean(s, r):
    A, B = jaccard_sets(s), jaccard_sets(r)
    return float(np.mean([jac(A[k], B[k]) for k in A]))


res = {}
chains = chain_report(w, T)
for m, t in T.items():
    groups = {'normal': t.in_B, 'attack': t.in_BM & (t.y == 1), 'attack-day normal': t.in_BM & (t.y == 0), 'attack only': t.in_M}
    auc, jm = {}, {}
    for g, sel in groups.items():
        s = t[sel]
        r = seeds.loc[s.seed_id].reset_index()
        r = malicious_view(r) if g == 'attack only' else r
        auc[g] = c2st(s, r)
        if g == 'normal':
            jm[g] = j_mean(s, r)
    c = chains[chains.model == m]
    rr = raw[m]
    norm = t[t.y == 0]
    docs = add_docs(t.copy())
    toks = docs.doc.str.split().map(set)
    empty_cmd = float(np.mean([all(not x.get('cmd') for x in _rows(r.proc_json) if x.get('event') == 'process_create')
                               for r in norm.itertuples()]))
    res[m] = dict(
        n_twins=int(len(t)), valid_json=float(rr.valid_json.mean()),
        checker_clean=float((rr.issues.fillna('') == '').mean()),
        child_before_parent=int(rr.issues.fillna('').str.contains('child starts before its parent').sum()),
        c2st_auc=auc, jaccard_normal=jm['normal'],
        chain_overlap=float(c.chain_jaccard.mean()), chain_exact=float(c.chain_exact.dropna().mean()),
        placeholders_normal=float(np.mean([has_fp(r) for r in norm.itertuples()])),
        self_describing_all=float(np.mean([has_self_label(r) for r in t.itertuples()])),
        empty_cmd_normal=empty_cmd,
        muuid_normal=float(toks[docs.y == 0].map(lambda s: 'c:muuid' in s).mean()),
        muuid_attack=float(toks[docs.y == 1].map(lambda s: 'c:muuid' in s).mean()),
        gen_seconds=float(rr.seconds.sum()), tokens_out=int(rr.tokens_out.fillna(0).sum()))
    print(m, json.dumps(res[m], default=float))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
print('saved', OUT)
