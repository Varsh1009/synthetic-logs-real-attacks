#!/usr/bin/env python3
"""Share of windows (%) that contain the words behind the RQ4 false alarms, in real windows and in twins.
Writes final_results/feature_attribution/token_presence.json.   python experiments/token_presence.py"""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
import common as C
TW = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))
TOKS = ['p:vmtoolsd.exe', 'p:repmgr.exe', 'p:sysmon.exe', 'p:tpautoconnect.exe', 'c:muuid']
w = C.add_docs(C.load_real()); real = w[w.y.notna()]
share = lambda df: {t: float(100 * df.doc.str.split().apply(lambda d: t in d).mean()) for t in TOKS}
out = {'real normal': share(real[real.y == 0]), 'real attack': share(real[real.y == 1])}
for g, f in [('GPT-4.1-mini', 'gpt-4.1-mini'), ('GPT-4.1', 'gpt-4.1'), ('GPT-5-mini', 'gpt-5-mini')]:
    tw = C.add_docs(C.twins_to_windows(pd.read_json(os.path.join(TW, f, 'twins.jsonl'), lines=True), g, w))
    out[f'{g} normal'], out[f'{g} attack'] = share(tw[tw.y == 0]), share(tw[tw.y == 1])
json.dump(out, open(os.path.join(ROOT, 'final_results', 'feature_attribution', 'token_presence.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
