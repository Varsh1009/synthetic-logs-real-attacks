#!/usr/bin/env python3
"""Control for RQ3/RQ4: 'perfect twins'.

Detectors trained on twins see 449-496 windows, about a quarter of them attacks; detectors trained on real
logs see about 3,750 windows, 1.5% attacks. Some of the gap could come from that difference alone.
This script writes, for each of the 582 twins, the REAL seed window it was written from, in the twin file
format (same fields, commands cut at 200 characters, attack-only view for condition M). Scored as one more
"generator", it has the same windows, size, attack share and rounds as the twins; only the author differs.

    python experiments/real_seed_control.py
    make eval-words GEN='Real seeds'; make eval-graph GEN='Real seeds'
"""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'structure_aware'))
import common as C

TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
CMD_MAX = 200                                       # same cut as explorer_generation/generate.py
seeds = C.load_real().set_index('window_id')
ref = pd.read_json(os.path.join(TW, 'gpt-4.1-mini', 'twins.jsonl'), lines=True)   # only for the list of seeds


def short(s, attack_only):
    pj, fj, nj = [getattr(s, ('m_' if attack_only else '') + c) for c in ('proc_json', 'file_json', 'net_json')]
    rows = lambda j: json.loads(j) if isinstance(j, str) and j else []
    return {'proc': [dict(t=x['t'], ev=x['event'], p=x['process'] or '', pp=x['parent'] or '-', cmd=(x['cmd'] or '')[:CMD_MAX],
                          u=x['user'] or '', lab='attack' if x['label'] == 'attack' else 'benign') for x in rows(pj)],
            'files': [dict(p=x['process'] or '', dir=x['folder'] or '', ext=x['ext'] or '', n=x['count'], an=x['attack_count']) for x in rows(fj)],
            'net': [dict(p=x['process'] or '', dst=x['destination'] or '', act=x['action'], n=x['count'], an=x['attack_count']) for x in rows(nj)]}


out = os.path.join(TW, 'real_seeds'); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'twins.jsonl'), 'w') as f:
    for r in ref.itertuples():
        f.write(json.dumps(dict(seed_id=r.seed_id, condition=r.condition, cve_group=r.cve_group, has_attack=bool(r.has_attack),
                                rq4_heldout=bool(r.rq4_heldout), model='real seeds', valid_json=True, issues='',
                                output=json.dumps(short(seeds.loc[r.seed_id], r.condition == 'M')))) + '\n')
print('wrote', len(ref), 'real seed windows to', out)
