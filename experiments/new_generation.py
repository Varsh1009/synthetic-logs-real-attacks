#!/usr/bin/env python3
"""Two generation experiments asked for in review, with GPT-4.1-mini and the SAME prompt pieces, schema, checker
and API settings as explorer_generation/generate_gpt.py (that file is executed up to its main loop and reused).

  --exp unseen    Attacks the data does not contain. For each exploit group g, the LLM writes 30 attack windows
                  WITHOUT any real attack window of g: it gets one real normal training-day window as background,
                  one real attack window of ANOTHER group as format example, and the public description of g
                  (CVE and delivery). A 'generic' control gets the same prompt with the exploit described only as
                  'a remote code execution exploit', to separate exploit knowledge from extra attack-labeled data.
  --exp fewshot   Normal twins written with THREE real normal example windows instead of one, for the same
                  seeds as the GPT-4.1-mini twins (conditions B and BM without attack). Attack twins are copied.
  --exp startmark Like fewshot (normal twins rewritten, attack twins copied), but the prompt splits the program list:
                  programs that start or stop in the window (only these get process rows) and programs that are
                  already running and only touch files or the network. --examples 1 or 3 real normal examples.
                  --model picks the GPT model; GPT-5-mini runs at low reasoning effort as in its original twins.

    python experiments/new_generation.py --exp unseen  --workers 8
    python experiments/new_generation.py --exp fewshot --workers 8
    python experiments/new_generation.py --exp startmark --model gpt-4.1 --examples 3 --max-cost 25
Output in ~/Desktop/synthlogs_twins/gpt-4.1-mini_unseen/ and gpt-4.1-mini_fewshot/ ; re-running continues.
"""
import argparse, json, os, sys, zlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--exp', required=True, choices=['unseen', 'fewshot', 'startmark'])
ap.add_argument('--model', default='gpt-4.1-mini', choices=['gpt-4.1-mini', 'gpt-4.1', 'gpt-5-mini'])
ap.add_argument('--examples', type=int, default=3, choices=[1, 3])
ap.add_argument('--max-cost', type=float, default=None)
ap.add_argument('--limit', type=int, default=None, help='write only this many twins (for a test run)')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--per-group', type=int, default=30)
ap.add_argument('--data', default=os.path.expanduser('~/Desktop/gpt_twins_run'))
ap.add_argument('--twins', default=os.path.expanduser('~/Desktop/synthlogs_twins'))
A = ap.parse_args()

# reuse generate_gpt.py: prompt pieces, schema, checker, OpenAI call (its main loop is not run)
src = open(os.path.join(ROOT, 'explorer_generation', 'generate_openrouter.py')).read()
src = src[:src.index('# ======================= loop')]
MODEL = 'openai/' + A.model      # through OpenRouter, as for the judge and agent runs
sys.argv = ['generate_openrouter.py', '--data', A.data, '--models', MODEL] + \
           (['--max-cost', str(A.max_cost)] if A.max_cost else []) + (['--reasoning-effort', 'low'] if A.model == 'gpt-5-mini' else [])
G = {'__file__': os.path.join(ROOT, 'explorer_generation', 'generate_openrouter.py'), '__name__': 'gen'}
exec(compile(src, 'generate_openrouter.py', 'exec'), G)
G['client'] = G['client'].with_options(timeout=180)   # a dropped connection must not hang a worker
w, short, trim, FIELDS, schema_for, check, generate = (G[k] for k in ('w', 'short', 'trim', 'FIELDS', 'schema_for', 'check', 'generate'))
lock = threading.Lock()


def save(path, rec):
    with lock, open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def call(user, real, has_attack, cond, max_out, schema):
    raw, ok, issues, tok = '', False, ['not run'], 0
    for attempt in (1, 2):
        raw, n = generate(MODEL, user, max_out, schema); tok += n
        try:
            obj = json.loads(raw); issues = check(obj, cond, has_attack, real); ok = True
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            obj, issues, ok = None, [f'invalid JSON: {str(e)[:50]}'], False
        if ok and not any(i in ('no attack rows', 'attack rows in a benign window', 'bad time values') for i in issues):
            break
    return raw if ok else None, ok, '; '.join(issues), attempt, tok


def unseen_jobs():
    import pandas as pd
    normal = w[w.in_B & (w.benign_split == 'train') & ~w.gen_B_rq2_heldout]
    jobs = []
    for g in sorted(w.cve_group.dropna().unique()):
        bg = normal.sample(A.per_group, random_state=zlib.crc32(g.encode()) % 10_000)
        ex_pool = w[w.gen_BM & (w.y == 1) & (w.cve_group != g)]
        for i, seed in enumerate(bg.itertuples()):
            ex = ex_pool.sample(1, random_state=i).iloc[0]
            for variant in ('specific', 'generic'):
                jobs.append((g, variant, seed, ex))
    return jobs


def unseen_prompt(g, variant, seed, ex):
    real, exs = short(seed), short(ex)
    desc = G['ATTACK_DESC'][g] if variant == 'specific' else 'a remote code execution exploit against a program on the workstation'
    n_p, n_f, n_n = len(real['proc']) + 4, len(real['files']) + 2, len(real['net']) + 2
    procs = sorted(({G['exe_name'](x['p']) for x in real['proc']} | {x['p'] for x in real['files']} | {x['p'] for x in real['net']}) - {''})
    user = (f"Here is one REAL example window (2 minutes) in the exact format. It contains a different attack:\n{json.dumps(trim(exs))}\n\n{FIELDS}\n\n"
            f"Now write a NEW, different 2-minute window with these properties:\n"
            f"- Condition: a window from the attack day that CONTAINS attack activity\n"
            f"- Write about {n_p} process rows, {n_f} file rows and {n_n} network rows.\n"
            f"- Normal background programs that appear in it: {', '.join(procs)}\n"
            f"- The attack is {desc}. Decide yourself which programs, files, command lines and network destinations "
            f"this attack plausibly uses in its first minutes (initial exploit, attacker shell, payload).\n"
            f"- Only rows of the attack get lab='attack' and an > 0. Every other row is normal background activity with lab='benign' and an = 0.\n"
            f"Do not copy file names, folders or command lines from the example. Keep times in increasing order.")
    max_out = min(16000, max(1500, 110 * n_p + 60 * (n_f + n_n) + 600))
    return user, real, max_out, schema_for(n_p, n_f, n_n)


def run_unseen():
    out = os.path.join(A.twins, 'gpt-4.1-mini_unseen'); os.makedirs(out, exist_ok=True); path = os.path.join(out, 'windows.jsonl')
    done = {(j['cve_group'], j['variant'], j['seed_id']) for j in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [j for j in unseen_jobs() if (j[0], j[1], j[2].window_id) not in done]
    print(len(done), 'done,', len(jobs), 'to go', flush=True)

    def one(job):
        g, variant, seed, ex = job
        user, real, max_out, schema = unseen_prompt(g, variant, seed, ex)
        raw, ok, issues, att, tok = call(user, real, True, 'BM', max_out, schema)
        save(path, dict(cve_group=g, variant=variant, seed_id=seed.window_id, example_id=ex.window_id, model=MODEL,
                        valid_json=ok, issues=issues, attempts=att, tokens_out=tok, output=raw))
        return g, variant, issues
    with ThreadPoolExecutor(A.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(one, j) for j in jobs]), 1):
            g, v, iss = f.result(); print(f'[{i}/{len(jobs)}] {g} {v} {iss or "OK"}', flush=True)


def startmark(user, real):
    """Replace the single program list of the prompt by started programs and already running programs."""
    procs = sorted(({G['exe_name'](x['p']) for x in real['proc']} | {x['p'] for x in real['files']} | {x['p'] for x in real['net']}) - {''})
    old = f"- Programs that appear in it: {', '.join(procs)}\n"
    assert old in user, 'program list not found in prompt'
    started = sorted({G['exe_name'](x['p']) for x in real['proc']} - {''})
    running = sorted(set(procs) - set(started))
    new = (f"- Programs that start or stop in it (only these get process rows): {', '.join(started) or 'none'}\n"
           f"- Programs that are already running and only touch files or the network (no process rows for them, "
           f"but they may appear as a parent): {', '.join(running) or 'none'}\n")
    return user.replace(old, new)


def run_fewshot():
    import pandas as pd
    base = [json.loads(l) for l in open(os.path.join(A.twins, A.model, 'twins.jsonl'))]
    name = f'{A.model}_fewshot' if A.exp == 'fewshot' else f'{A.model}_startmark{A.examples}'
    out = os.path.join(A.twins, name); os.makedirs(out, exist_ok=True); path = os.path.join(out, 'twins.jsonl')
    done = {(j['seed_id'], j['condition']) for j in map(json.loads, open(path))} if os.path.exists(path) else set()
    seeds = w.set_index('window_id', drop=False)
    jobs = []
    for r in base:
        if (r['seed_id'], r['condition']) in done: continue
        if r['has_attack']:
            save(path, {**r, 'fewshot': False}); continue          # attack twins unchanged
        jobs.append(r)
    jobs = jobs[:A.limit] if A.limit else jobs
    print(len(done), 'done,', len(jobs), 'normal twins to write', flush=True)

    def one(r):
        seed = seeds.loc[r['seed_id']]; cond = r['condition']
        user, real, has_attack, max_out, schema, ex_id = G['build_prompt'](seed, cond)
        if cond == 'B':
            pool = w[w.in_B & (w.benign_split == 'train') & ~w.gen_B_rq2_heldout & (w.window_id != seed.window_id)]
        else:
            pool = w[w.gen_BM & (w.y == 0) & (w.cve_group == seed.cve_group) & (w.window_id != seed.window_id)]
        if A.exp == 'startmark':
            user = startmark(user, real)
        if A.exp == 'fewshot' or A.examples == 3:
            exs = pool.sample(min(3, len(pool)), random_state=zlib.crc32(seed.window_id.encode()) % 10_000)
            head = 'Here are THREE REAL example windows (2 minutes each) in the exact format:\n' + \
                   '\n'.join(json.dumps(trim(short(e))) for e in exs.itertuples())
            user = head + user[user.index('\n\n' + FIELDS):]
        else:
            exs = w[w.window_id == ex_id]
        raw, ok, issues, att, tok = call(user, real, has_attack, cond, max_out, schema)
        rec = {**r, 'output': raw, 'valid_json': ok, 'issues': issues, 'attempts': att, 'tokens_out': tok,
               'example_id': ','.join(exs.window_id), 'fewshot': True, 'variant': A.exp, 'examples': A.examples if A.exp == 'startmark' else 3}
        save(path, rec); return cond, issues
    with ThreadPoolExecutor(A.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(one, j) for j in jobs]), 1):
            c, iss = f.result(); print(f'[{i}/{len(jobs)}] {c} {iss or "OK"}', flush=True)


try:
    run_unseen() if A.exp == 'unseen' else run_fewshot()
finally:                     # keep the cost record even if the cost cap stops the run
    if A.exp == 'startmark':
        with open(os.path.join(A.twins, f'{A.model}_startmark{A.examples}', 'usage.jsonl'), 'a') as f:
            for u in G['USAGE']: f.write(json.dumps(u) + '\n')
        print(f'cost this run: ${G["SPENT"][0]:.2f}', flush=True)
