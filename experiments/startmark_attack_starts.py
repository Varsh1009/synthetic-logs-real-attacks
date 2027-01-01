#!/usr/bin/env python3
"""Why does AUPRC fall with the start-mark prompt? Only the normal twins were rewritten, so the attack twins
still come from the original prompt. This script counts how often attack twins, normal twins and real windows
start the four background programs, for the original and start-mark sets of the three GPT models.
Writes final_results/startmark/attack_starts.json.     python experiments/startmark_attack_starts.py"""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
BG = ('vmtoolsd.exe', 'repmgr.exe', 'tpautoconnect.exe', 'sysmon.exe')
starts_any = lambda docs: float(100 * docs.str.split().apply(lambda x: any(f'p:{b}' in x for b in BG)).mean())
w = C.add_docs(C.load_real())
out = {'real attack windows': starts_any(w[w.y == 1].doc), 'real normal windows': starts_any(w[w.y == 0].doc)}
for d in ('gpt-4.1-mini', 'gpt-4.1', 'gpt-5-mini', 'gpt-4.1-mini_startmark3', 'gpt-4.1_startmark3', 'gpt-5-mini_startmark3'):
    r = pd.read_json(os.path.join(TW, d, 'twins.jsonl'), lines=True)
    if 'valid_json' in r: r = r[r.valid_json.fillna(True).astype(bool) & r.output.notna()]
    tw = C.add_docs(C.twins_to_windows(r, d, w))
    out[d] = {'attack twins': starts_any(tw[tw.y == 1].doc), 'normal twins': starts_any(tw[tw.y == 0].doc),
              'n_attack': int((tw.y == 1).sum()), 'n_normal': int((tw.y == 0).sum())}
json.dump(out, open(os.path.join(ROOT, 'final_results', 'startmark', 'attack_starts.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
