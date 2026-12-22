"""How well do the two independent attack-label sources agree on ATLASv2?

Process rows (Sysmon) get their attack label from the REAPr process list (process ID and name must
match, after the attack start time). File and network rows (Windows Security) get theirs from the
ATLASv2 ground-truth record IDs. A window is an attack window if either source marks attacker events.

Usage:
  python paper_esorics/scripts/label_agreement.py --windows <windows_splits.parquet> --out final_results/label_agreement.json
"""
import argparse
import collections
import json

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--windows', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

w = pd.read_parquet(a.windows)
att = w[w.label == 'attack']
sysmon = security = both = rows = 0
programs = collections.Counter()
for r in att.itertuples():
    pr = [x for x in json.loads(r.proc_json) if x.get('label') == 'attack']
    fn = sum(x.get('attack_count', 0) for x in json.loads(r.file_json) + json.loads(r.net_json))
    sysmon += bool(pr); security += fn > 0; both += bool(pr) and fn > 0; rows += len(pr)
    programs.update(x['process'].split('\\')[-1] for x in pr)
normal_with_attack_rows = sum(any(x.get('label') == 'attack' for x in json.loads(r.proc_json))
                              for r in w[w.label == 'benign'].itertuples())
res = dict(attack_windows=len(att), with_sysmon_attack_processes=sysmon, with_security_attack_events=security,
           with_both=both, attack_process_rows=rows, normal_windows=int((w.label == 'benign').sum()),
           normal_windows_with_attack_rows=normal_with_attack_rows,
           unlabeled_windows=int((w.label == 'contaminated').sum()),
           top_attack_programs=programs.most_common(10))
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(res, indent=1))
