#!/usr/bin/env python3
"""How often does the original checker flag REAL windows? (sanity check of the checker itself)

Applies the unchanged check() from explorer_generation/generate.py to the 582 real seed windows in twin format
(experiments/real_seed_control.py). Writes final_results/checker_on_real_windows.json.
"""
import ast, collections, json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TW = os.environ.get('TWINS_DIR', os.path.expanduser('~/Desktop/synthlogs_twins'))
src = open(os.path.join(ROOT, 'explorer_generation', 'generate.py')).read()
want = {'tree_issues', '_user_ok', 'format_issues', 'check', '_DST', '_EXT', 'OK_USERS', '_USERS_NORM'}
ns = {'re': re}
for node in ast.parse(src).body:                       # take only the checker, not the generation script
    names = {node.name} if isinstance(node, ast.FunctionDef) else {t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)}
    if names & want:
        exec(compile(ast.Module([node], []), 'generate.py', 'exec'), ns)
tot, ok, why = collections.Counter(), collections.Counter(), collections.Counter()
for line in open(os.path.join(TW, 'real_seeds', 'twins.jsonl')):
    r = json.loads(line); obj = json.loads(r['output'])
    iss = ns['check'](obj, r['condition'], r['has_attack'], obj)
    tot[r['condition']] += 1; ok[r['condition']] += not iss; why.update(iss)
res = dict(windows=sum(tot.values()), passed=sum(ok.values()), share=sum(ok.values()) / sum(tot.values()),
           by_condition={k: [ok[k], tot[k]] for k in tot}, issues=dict(why))
json.dump(res, open(os.path.join(ROOT, 'final_results', 'checker_on_real_windows.json'), 'w'), indent=1); print(res)
