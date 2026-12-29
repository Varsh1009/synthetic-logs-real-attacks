#!/usr/bin/env python3
"""Synthetic-twin generation through OpenRouter (same prompt, seeds, examples and checks as generate_gpt.py).
Added for the ESORICS revision: larger generators (GPT-4.1, Qwen 2.5 72B). Key: OPENROUTER_API_KEY in .env.

Original docstring of generate_gpt.py follows.


Uses EXACTLY the same prompt, seeds, examples and checks as generate.py (the C2 cell below is copied
unchanged), so GPT twins can be compared directly with the Mistral and Qwen twins.
Only the model call is different: OpenAI Chat Completions with a JSON schema instead of local Ollama.

The API key is read from the .env file in the project folder (OPENAI_API_KEY=...). Never put it in code.

Usage:  python3 generate_gpt.py --data ~/Downloads --models gpt-4.1-mini --mode pilot   # 10 windows, test first
        python3 generate_gpt.py --data ~/Downloads --models gpt-4.1-mini                # all 582 windows
  DIR must contain windows_splits.parquet.
  Output: DIR/synthetic/<model>/twins.jsonl  (copy to Drive: synthlogs/data/synthetic/<model>/twins.jsonl)
  Re-running continues where it stopped.
"""
import os, sys, json, re, time, hashlib, argparse, pathlib
import numpy as np, pandas as pd
from openai import OpenAI, APIError, APIConnectionError, RateLimitError, APITimeoutError, InternalServerError

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--models', nargs='+', default=['gpt-4.1-mini'])
ap.add_argument('--mode', default='full', choices=['full', 'pilot'])
ap.add_argument('--n-benign', type=int, default=250)
ap.add_argument('--max-hours', type=float, default=12)
ap.add_argument('--reasoning-effort', default=None, choices=['low', 'medium', 'high'],
                help='for reasoning models (o4-mini): no temperature/seed (the API rejects them), reasoning tokens get extra budget')
ap.add_argument('--max-cost', type=float, default=None, help='stop this process once its summed OpenRouter cost (USD) passes this')
ap.add_argument('--judge-rounds', type=int, default=0,
                help='LLM-as-judge loop (as in Microsoft 2026): after each twin a judge lists realism problems and the '
                     'model rewrites the twin, up to this many rounds; output goes to <model>_judge/')
ap.add_argument('--agent-rounds', type=int, default=0,
                help='three-agent loop with the roles named by Microsoft (2026): generator, evaluator, improver, each its own '
                     'conversation and system prompt, up to this many rounds; output goes to <model>_agents/')
ap.add_argument('--drafts', default=None, help='with --agent-rounds: a twins.jsonl whose outputs are the starting drafts (skips the '
                'generator call). Pass the previous round\'s file to add more rounds; twins the evaluator accepted are left alone')
ap.add_argument('--out-suffix', default='', help='added to the output folder name, e.g. _r1')
ap.add_argument('--shard', default='0/1', help='i/n: this process does every n-th window starting at i (run n processes in parallel, then merge)')
args = ap.parse_args()

def load_env():
    """Read OPENAI_API_KEY from the .env next to the project (no extra package needed)."""
    for p in (pathlib.Path(__file__).resolve().parent.parent / '.env', pathlib.Path.cwd() / '.env'):
        if p.exists():
            for line in p.read_text().splitlines():
                k, _, v = line.partition('=')
                if k.strip() and v.strip() and k.strip() not in os.environ:
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")
load_env()
if not os.environ.get('OPENROUTER_API_KEY'):
    sys.exit('OPENROUTER_API_KEY is empty in .env.')
client = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=os.environ['OPENROUTER_API_KEY'], timeout=600, max_retries=0)
SPENT = [0.0]   # running cost of this process, for --max-cost
USAGE = []   # (prompt_tokens, completion_tokens, cost) per call, written to usage.jsonl

D = os.path.expanduser(args.data)
NUM_CTX, CMD_MAX, TEMPERATURE = 24576, 200, 0.8      # NUM_CTX is unused here; kept so the C2 cell is unchanged
w_atlas = pd.read_parquet(f'{D}/windows_splits.parquet')
requests = None                                       # C2 references requests only inside generate(), which is replaced below

# ======================= C2 cell from finalproject.ipynb (unchanged) =======================
import copy, zlib, datetime
w = w_atlas            # real ATLASv2 windows from Part A (seeds and examples come only from here)

ATTACK_DESC = {
  'G1': 'Adobe Flash exploit (CVE-2015-5122) delivered through a malicious web page opened in Firefox',
  'G2': 'Adobe Flash exploit (CVE-2015-3105) delivered through a malicious web page opened in Firefox',
  'G3': 'Microsoft Word Equation Editor exploit (CVE-2017-11882) inside a malicious document',
  'G4': 'Microsoft Word OLE/HTA exploit (CVE-2017-0199) inside a malicious document',
  'G5': 'Adobe Flash exploit (CVE-2015-5119) delivered through a malicious web page opened in Firefox',
  'G6': 'VBScript engine exploit (CVE-2018-8174) inside a malicious Word document'}
SYSTEM = ("You write realistic Windows 7 host logs for security research. Output only JSON that follows the schema. "
          "In proc, p and pp are full lowercase Windows paths starting with c:\\ (or '-' for an unknown parent). "
          "In files and net, p is just the program file name. User and host names are masked as <user> and <host>.")
FIELDS = ("Field meanings. proc: one row per Sysmon process event; t = seconds from window start (0-120); "
          "ev = process_create or process_terminate; p = full image path; pp = parent image path ('-' if unknown); "
          "cmd = command line ('' for terminate events); u = user; lab = benign or attack. "
          "files: summary of Windows Security 4663 file-access events; p = program name; dir = folder; ext = extension; "
          "n = number of accesses; an = how many were attack activity. "
          "net: summary of Windows Security 5156/5157 network events; p = program name; dst = ip:port; "
          "act = allowed or blocked; n = count; an = attack count.")
SCHEMA = {"type": "object", "required": ["proc", "files", "net"], "properties": {
  "proc": {"type": "array", "items": {"type": "object", "required": ["t","ev","p","pp","cmd","u","lab"], "properties": {
      "t": {"type": "number"}, "ev": {"type": "string", "enum": ["process_create", "process_terminate"]},
      "p": {"type": "string"}, "pp": {"type": "string"}, "cmd": {"type": "string"}, "u": {"type": "string"},
      "lab": {"type": "string", "enum": ["benign", "attack"]}}}},
  "files": {"type": "array", "items": {"type": "object", "required": ["p","dir","ext","n","an"], "properties": {
      "p": {"type": "string"}, "dir": {"type": "string"}, "ext": {"type": "string"},
      "n": {"type": "integer"}, "an": {"type": "integer"}}}},
  "net": {"type": "array", "items": {"type": "object", "required": ["p","dst","act","n","an"], "properties": {
      "p": {"type": "string"}, "dst": {"type": "string"}, "act": {"type": "string", "enum": ["allowed", "blocked"]},
      "n": {"type": "integer"}, "an": {"type": "integer"}}}}}}
EXPLOIT = {'firefox.exe','plugin-container.exe','winword.exe','eqnedt32.exe','excel.exe','mshta.exe','regsvr32.exe','iexplore.exe'}
SHELL   = {'powershell.exe','cmd.exe','conhost.exe'}
exe_name = lambda p: (p or '').split('\\')[-1]


def short(row, malicious_only=False):
    pj, fj, nj = (row.m_proc_json, row.m_file_json, row.m_net_json) if malicious_only else (row.proc_json, row.file_json, row.net_json)
    return {'proc':  [dict(t=x['t'], ev=x['event'], p=x['process'] or '', pp=x['parent'] or '-', cmd=(x['cmd'] or '')[:CMD_MAX],
                           u=x['user'] or '', lab='attack' if x['label'] == 'attack' else 'benign') for x in json.loads(pj)],
            'files': [dict(p=x['process'] or '', dir=x['folder'] or '', ext=x['ext'] or '', n=x['count'], an=x['attack_count'])
                      for x in json.loads(fj)],
            'net':   [dict(p=x['process'] or '', dst=x['destination'] or '', act=x['action'], n=x['count'], an=x['attack_count'])
                      for x in json.loads(nj)]}

def trim(s): return {'proc': s['proc'][:25], 'files': s['files'][:10], 'net': s['net'][:8]}

def pick_example(seed, cond):
    """Leakage control: benign examples from benign TRAIN days only; attack examples from the SAME CVE group only."""
    if cond == 'B':
        pool = w[w.in_B & (w.benign_split == 'train') & ~w.gen_B_rq2_heldout & (w.window_id != seed.window_id)]
    elif cond == 'BM':
        pool = w[w.gen_BM & (w.y == seed.y) & (w.cve_group == seed.cve_group) & (w.window_id != seed.window_id)]
    else:
        pool = w[w.gen_M & (w.cve_group == seed.cve_group) & (w.window_id != seed.window_id)]
    return pool.sample(1, random_state=zlib.crc32(seed.window_id.encode()) % 10_000).iloc[0]

def schema_for(n_p, n_f, n_n):
    s = copy.deepcopy(SCHEMA)
    for k, n in (('proc', n_p), ('files', n_f), ('net', n_n)):
        s['properties'][k]['minItems'] = max(0, n - 2); s['properties'][k]['maxItems'] = n + 2
    s['properties']['proc']['items']['properties']['cmd']['maxLength'] = CMD_MAX
    for k in ('files', 'net'): s['properties'][k]['items']['properties']['p']['maxLength'] = 40
    s['properties']['files']['items']['properties']['ext']['maxLength'] = 8
    return s

STAGE_TEXT = {   # order matters: it is the order the stages are listed in the prompt
    'exploit': 'initial exploit (the victim program opens the malicious page or document)',
    'shell':   'attacker shell and commands',
    'exfil':   'collection and exfiltration (payload.exe reads and zips files and sends them to the attacker)',
    'payload': 'payload drop and execution (payload.exe starts)',
    'lateral': 'lateral movement (the python web server on host 1 serves the payload to host 2)'}

def attack_programs(s):
    return ({exe_name(x['p']) for x in s['proc'] if x['lab'] == 'attack'} |
            {x['p'] for x in s['files'] if x['an'] > 0} | {x['p'] for x in s['net'] if x['an'] > 0}) - {''}

def stage_keys(s):
    """Attack stages visible in one window (short format). Used for the prompt AND for attack-coverage scoring."""
    ap, keys = attack_programs(s), []
    if ap & EXPLOIT: keys.append('exploit')
    if ap & SHELL:   keys.append('shell')
    if 'payload.exe' in ap:
        keys.append('exfil' if any(x['p'] == 'payload.exe' and x['an'] > 0 for x in s['files'] + s['net']) else 'payload')
    if 'python.exe' in ap: keys.append('lateral')
    return keys

def attack_stages(real):
    st = [STAGE_TEXT[k] for k in stage_keys(real)]
    return attack_programs(real), st or ['side effects of the attack (attack programs touching files or the network)']

def build_prompt(seed, cond):
    real, ex = short(seed, cond == 'M'), pick_example(seed, cond)
    exs = short(ex, cond == 'M')
    procs = sorted(({exe_name(x['p']) for x in real['proc']} | {x['p'] for x in real['files']} | {x['p'] for x in real['net']}) - {''})
    has_attack = cond == 'M' or (cond == 'BM' and seed.y == 1)
    cond_text = {'B': 'normal user activity on a benign day, no attack',
                 'BM': 'a window from the attack day' + (' that CONTAINS attack activity' if has_attack else ' with NO attack activity'),
                 'M': 'ONLY the attack activity of this window (no background noise)'}[cond]
    if has_attack:
        ap, st = attack_stages(real)
        dsts = sorted({x['dst'] for x in real['net'] if x['an'] > 0})
        attack_text = (f"- The overall attack is a {ATTACK_DESC[seed.cve_group]}.\n"
                       f"- In THIS window the attack is only at these stages: {'; '.join(st)}. Do not add other attack stages.\n"
                       f"- The attack-related programs in this window are: {', '.join(sorted(ap))}.\n" +
                       (f"- Attack network traffic goes to: {', '.join(dsts)}.\n" if dsts else "- There is no attack network traffic in this window.\n") +
                       "- Only rows of these attack programs get lab='attack' and an > 0. Every other row is normal background "
                       "activity with lab='benign' and an = 0.")
    else:
        attack_text = "- Every row must have lab='benign' and an = 0."
    n_p, n_f, n_n = len(real['proc']), len(real['files']), len(real['net'])
    user = (f"Here is one REAL example window (2 minutes) in the exact format:\n{json.dumps(trim(exs))}\n\n{FIELDS}\n\n"
            f"Now write a NEW, different 2-minute window with these properties:\n- Condition: {cond_text}\n"
            f"- Write {n_p} process rows, {n_f} file rows and {n_n} network rows.\n"
            f"- Programs that appear in it: {', '.join(procs)}\n{attack_text}\n"
            f"Do not copy file names, folders or command lines from the example. Keep times in increasing order.")
    max_out = min(16000, max(1500, 110 * n_p + 60 * (n_f + n_n) + 600))
    return user, real, has_attack, max_out, schema_for(n_p, n_f, n_n), ex.window_id

def tree_issues(proc):
    """Process-tree consistency inside one window (proposal stage 4: 'consistent process trees').
    A child must not start before its parent when the parent's ONLY appearance is a later creation, and a process
    must not stop before its ONLY creation. Processes seen earlier in the window (or as a parent earlier) are
    treated as already running, so long-lived parents from before the window are not flagged."""
    out = []
    rows = sorted(enumerate(proc), key=lambda x: (x[1].get('t', 0), x[0]))
    first_create = {}
    for _, x in rows:
        if x.get('ev') == 'process_create':
            first_create.setdefault(x.get('p'), x.get('t', 0))
    def seen_before(name, t, skip):
        return any(i != skip and y.get('t', 0) < t and name in (y.get('p'), y.get('pp')) for i, y in rows)
    for i, x in rows:
        t = x.get('t', 0)
        pp, p = x.get('pp'), x.get('p')
        if x.get('ev') == 'process_create' and pp not in (None, '', '-') and pp != p:
            if pp in first_create and first_create[pp] > t and not seen_before(pp, t, i):
                out.append('child starts before its parent')
        if x.get('ev') == 'process_terminate' and p in first_create and first_create[p] > t and not seen_before(p, t, i):
            out.append('process stops before it starts')
    return sorted(set(out))

_DST = re.compile(r'^\S+:\d{1,5}$')
_EXT = re.compile(r'^[a-z0-9]{0,8}$')
OK_USERS = {'<host>\\<user>', 'root', 'system', 'local service', 'network service'}
_USERS_NORM = {'host\\user', 'user', 'root', 'system', 'local service', 'network service', 'local system', 'localsystem'}
def _user_ok(u):
    """Masked user in any spelling the prompt allows: <user>, <host>\\<user>, NT AUTHORITY\\SYSTEM, ... (case and <> ignored)."""
    u = u.lower().replace('<', '').replace('>', '').strip()
    return u in _USERS_NORM or u.startswith('nt authority') or (u.startswith('host\\') and u[5:] in _USERS_NORM)

def format_issues(obj):
    """Field formats (proposal stage 4: 'field formats')."""
    out = []
    if any(x['ev'] == 'process_terminate' and x['cmd'] for x in obj['proc']): out.append('command line on a terminate event')
    if any(x['dst'] and not _DST.match(x['dst']) for x in obj['net']): out.append('bad network destination')
    if any(not _EXT.match(x['ext'] or '') for x in obj['files']): out.append('bad file extension')
    if any(x['u'] and not _user_ok(x['u']) for x in obj['proc']):
        out.append('unmasked or odd user')
    return out

def check(obj, cond, has_attack, real):
    """Second check after the schema: anything that slips through is recorded as an issue."""
    issues = []
    for k in ('proc', 'files', 'net'):
        if not isinstance(obj.get(k), list): return [f'missing {k}']
    ts = [x.get('t') for x in obj['proc']]
    if any(not isinstance(t, (int, float)) for t in ts): return ['bad time values']
    if any(t < 0 or t > 120 for t in ts): issues.append('time outside 0-120')
    if ts != sorted(ts): issues.append('times out of order')
    att = sum(x['lab'] == 'attack' for x in obj['proc']) + sum(x['an'] > 0 for x in obj['files'] + obj['net'])
    if not has_attack and att: issues.append('attack rows in a benign window')
    if has_attack and not att: issues.append('no attack rows')
    if any(not x['p'].startswith('c:\\') for x in obj['proc']): issues.append('odd process paths')
    if any(('\\' in x['p'] or '/' in x['p']) for x in obj['files'] + obj['net']): issues.append('path in program name')
    if any(x['n'] < x['an'] or x['n'] < 0 or x['an'] < 0 for x in obj['files'] + obj['net']): issues.append('bad counts')
    if abs(len(obj['proc']) - len(real['proc'])) > max(2, 0.3 * len(real['proc'])): issues.append('process row count off')
    issues += tree_issues(obj['proc']) + format_issues(obj)     # never trigger a retry; reported in C4 and E2
    return issues

def generate(model, user, max_out, schema):
    r = requests.post(f'{OLLAMA}/api/chat', json={
        'model': model, 'stream': False, 'format': schema,
        'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
        'options': {'num_ctx': NUM_CTX, 'temperature': TEMPERATURE, 'num_predict': max_out, 'repeat_penalty': 1.1, 'seed': 42}},
        timeout=1800)
    r.raise_for_status()
    j = r.json()
    return j['message']['content'], j.get('eval_count', 0)

def warm_up(model):
    requests.post(f'{OLLAMA}/api/generate', json={'model': model, 'prompt': 'hi', 'stream': False,
                  'options': {'num_ctx': NUM_CTX, 'num_predict': 1}}, timeout=900)

def run_one(model, seed, cond):
    user, real, has_attack, max_out, schema, ex_id = build_prompt(seed, cond)
    t0, tok, raw, ok, issues, attempt = time.time(), 0, '', False, ['not run'], 0
    for attempt in (1, 2):                                  # one retry if broken
        try:
            raw, n_out = generate(model, user, max_out, schema); tok += n_out
        except requests.RequestException as e:              # Ollama crashed or timed out: restart once and retry
            issues, ok = [f'request failed: {type(e).__name__}'], False
            start_ollama(); warm_up(model); continue
        try:
            obj = json.loads(raw); issues = check(obj, cond, has_attack, real); ok = True
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            obj, issues, ok = None, [f'invalid JSON: {str(e)[:50]}'], False
        if ok and not any(i in ('no attack rows', 'attack rows in a benign window', 'bad time values') for i in issues):
            break
    return dict(seed_id=seed.window_id, condition=cond, cve_group=seed.cve_group, has_attack=has_attack,
                rq4_heldout=bool(seed.gen_B_rq2_heldout), example_id=ex_id, model=model,
                prompt_sha256=hashlib.sha256(user.encode()).hexdigest()[:16],
                valid_json=ok, issues='; '.join(issues), attempts=attempt, seconds=round(time.time() - t0, 1),
                tokens_out=tok, max_out=max_out,
                real_rows=f"{len(real['proc'])}/{len(real['files'])}/{len(real['net'])}",
                synth_rows=f"{len(obj['proc'])}/{len(obj['files'])}/{len(obj['net'])}" if ok else '-',
                output=raw if ok else None, created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))

def visible_attack_rows(r, cond):
    s = short(r, cond == 'M')
    return sum(x['lab'] == 'attack' for x in s['proc']) + sum(x['an'] > 0 for x in s['files'] + s['net'])

def seed_plan(mode, n_benign):
    """Seeds to generate. Attack seeds whose attack activity is not visible in the window rows are skipped."""
    plan = _seed_plan(mode, n_benign)
    keep = [(s, c) for s, c in plan if not (c == 'M' or (c == 'BM' and s.y == 1)) or visible_attack_rows(s, c) > 0]
    if len(keep) < len(plan):
        print(f'Skipped {len(plan) - len(keep)} attack seeds with no visible attack rows')
    return keep

def _seed_plan(mode, n_benign):
    if mode == 'pilot':
        return ([(r, 'B')  for r in w[w.gen_B & ~w.gen_B_rq2_heldout].sample(4, random_state=1).itertuples()] +
                [(r, 'BM') for r in w[w.gen_BM & (w.y == 1)].sample(2, random_state=1).itertuples()] +
                [(r, 'BM') for r in w[w.gen_BM & (w.y == 0)].sample(1, random_state=1).itertuples()] +
                [(r, 'M')  for r in w[w.gen_M].sample(3, random_state=2).itertuples()])
    held = w[w.gen_B & w.gen_B_rq2_heldout]; rest = w[w.gen_B & ~w.gen_B_rq2_heldout]
    n_h = min(len(held), round(0.2 * n_benign)); n_r = min(len(rest), n_benign - n_h)
    b = pd.concat([rest.sample(n_r, random_state=42), held.sample(n_h, random_state=42)])
    return ([(r, 'M') for r in w[w.gen_M].itertuples()] + [(r, 'BM') for r in w[w.gen_BM].itertuples()] +
            [(r, 'B') for r in b.itertuples()])

def load_done(path):
    """Finished work = (seed window, condition). An attack window is a seed for BOTH M and BM, so the window id alone is not enough."""
    if not os.path.exists(path): return set()
    out = set()
    for l in open(path):
        if l.strip():
            j = json.loads(l); out.add((j['seed_id'], j.get('condition')))
    return out

def append_jsonl(path, rec):
    with open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n'); f.flush(); os.fsync(f.fileno())

def row_count_error(r):
    if r.synth_rows in (None, '-') or not isinstance(r.synth_rows, str): return np.nan
    a, b = int(r.real_rows.split('/')[0]), int(r.synth_rows.split('/')[0])
    return abs(a - b) / max(1, a)

def twins_to_windows(r, model):
    """Valid twins -> the same window format as ATLASv2 (so Part D and the detectors can use them)."""
    seeds = w.set_index('window_id')
    out = []
    for x in r[r.valid_json & r.output.notna()].itertuples():
        o, s = json.loads(x.output), seeds.loc[x.seed_id]
        proc = [dict(t=p['t'], event=p['ev'], process=p['p'], parent=p['pp'], cmd=p['cmd'] or None, user=p['u'] or None,
                     label=p['lab']) for p in o['proc']]
        files = [dict(process=f['p'], folder=f['dir'], ext=f['ext'], count=f['n'], attack_count=f['an']) for f in o['files']]
        net = [dict(process=n['p'], destination=n['dst'], action=n['act'], count=n['n'], attack_count=n['an']) for n in o['net']]
        label = 'benign' if x.condition == 'B' else ('attack' if x.has_attack else 'benign')
        mp = [p for p in proc if p['label'] == 'attack']
        mf = [{**f, 'count': f['attack_count']} for f in files if f['attack_count'] > 0]
        mn = [{**n, 'count': n['attack_count']} for n in net if n['attack_count'] > 0]
        out.append(dict(window_id=f'{model}|{x.condition}|{x.seed_id}', seed_id=x.seed_id, split='benign' if x.condition == 'B' else 'attack',
            host=s.host, scenario=s.scenario, cve_group=s.cve_group, day=s.day, start=s.start, label=label,
            n_proc_rows=len(proc), n_file_rows=len(files), n_net_rows=len(net),
            proc_json=json.dumps(proc), file_json=json.dumps(files), net_json=json.dumps(net),
            y=1 if label == 'attack' else 0, in_B=x.condition == 'B', in_BM=x.condition == 'BM', in_M=x.condition == 'M',
            m_proc_json=json.dumps(mp) if label == 'attack' else None, m_file_json=json.dumps(mf) if label == 'attack' else None,
            m_net_json=json.dumps(mn) if label == 'attack' else None,
            benign_split=('rq4_heldout' if x.rq4_heldout else 'train') if x.condition == 'B' else None,
            rq4_heldout=bool(x.rq4_heldout), attempts=x.attempts, issues=x.issues,
            example_id=getattr(x, 'example_id', None), model=model, condition=x.condition,
            gen_B=False, gen_B_rq2_heldout=False, gen_BM=False, gen_M=False))
    t = pd.DataFrame(out)
    if len(t):
        t['approx_tokens'] = (t.proc_json.str.len() + t.file_json.str.len() + t.net_json.str.len()) // 4
    return t

def show_attack_rows(models, kind='pilot', n=3):
    """Real vs synthetic attack rows for the first n attack windows of each model."""
    for model in models:
        f = f'{D}/synthetic/{model.replace(":", "_")}/{kind}.jsonl'
        if not os.path.exists(f): continue
        r = pd.read_json(f, lines=True)
        for x in r[r.has_attack & r.valid_json].head(n).itertuples():
            seed = w[w.window_id == x.seed_id].iloc[0]
            real, syn = short(seed, x.condition == 'M'), json.loads(x.output)
            show = lambda s: ([f"{exe_name(p['pp'])}->{exe_name(p['p'])}" for p in s['proc'] if p['lab'] == 'attack'][:6],
                              [f"{q['p']}:{q['ext']}" for q in s['files'] if q['an'] > 0][:5],
                              [f"{q['p']}->{q['dst']}" for q in s['net'] if q['an'] > 0][:4])
            print(f"\n[{model}] {x.seed_id} ({x.condition}) stages: {attack_stages(real)[1]}")
            for lab, s in (('REAL ', real), ('SYNTH', syn)):
                p, fl, nt = show(s); print(f'  {lab} proc {p}\n        files {fl}\n        net {nt}')


def rescore(r):
    """Re-check saved outputs with the current check() so every model is judged by the same rules."""
    out = []
    for x in r.itertuples():
        if not (x.valid_json and isinstance(x.output, str)):
            out.append(x.issues if isinstance(x.issues, str) and x.issues else 'invalid JSON'); continue
        seed = w[w.window_id == x.seed_id].iloc[0]
        has_attack = x.condition == 'M' or (x.condition == 'BM' and seed.y == 1)
        out.append('; '.join(check(json.loads(x.output), x.condition, has_attack, short(seed, x.condition == 'M'))))
    return out
# ======================= OpenAI model call (replaces the Ollama call) =======================
class _ReqErr(Exception): pass
import types
requests = types.SimpleNamespace(RequestException=(APIError, APIConnectionError, RateLimitError, APITimeoutError, _ReqErr))

def strict_schema(s):
    """OpenAI strict mode needs additionalProperties=false and does not accept length limits.
    Row counts and lengths are still asked for in the prompt and checked by check(), exactly as for the open models."""
    s = copy.deepcopy(s)
    def walk(o):
        if isinstance(o, dict):
            for k in ('minItems', 'maxItems', 'maxLength', 'minLength'): o.pop(k, None)
            if o.get('type') == 'object': o['additionalProperties'] = False
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(s); return s

def generate(model, user, max_out, schema, system=None):
    for wait_s in (5, 20, 60, 120, None):             # back off on rate limits / network errors
        try:
            if args.max_cost is not None and SPENT[0] > args.max_cost:
                sys.exit(f'cost cap {args.max_cost} reached, stopping')
            if args.reasoning_effort:   # reasoning models take no temperature or seed; budget covers hidden reasoning
                kw = dict(max_completion_tokens=max_out + 16000)
                eb = {'provider': {'require_parameters': True}, 'usage': {'include': True},
                      'reasoning': {'effort': args.reasoning_effort}}
            else:
                kw = dict(temperature=TEMPERATURE, seed=42, max_completion_tokens=max_out)
                eb = {'provider': {'require_parameters': True}, 'usage': {'include': True}}
            r = client.chat.completions.create(
                model=model, **kw,
                messages=[{'role': 'system', 'content': system or SYSTEM}, {'role': 'user', 'content': user}],
                response_format={'type': 'json_schema',
                                 'json_schema': {'name': 'window', 'strict': True, 'schema': strict_schema(schema)}},
                extra_body=eb)
            u = r.usage
            SPENT[0] += (getattr(u, 'cost', None) or 0) if u is not None else 0
            USAGE.append(dict(model=model, prompt_tokens=getattr(u, 'prompt_tokens', None), completion_tokens=getattr(u, 'completion_tokens', None),
                              cost=getattr(u, 'cost', None) if u is not None else None))
            return r.choices[0].message.content or '', u.completion_tokens if u else 0
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
            if wait_s is None: raise
            print(f'  API busy ({type(e).__name__}), waiting {wait_s}s', flush=True); time.sleep(wait_s)

def start_ollama(): return True                        # nothing to restart for an API model

# ---------------- optional LLM-as-judge loop (--judge-rounds) ----------------
JUDGE_SYSTEM = ("You review synthetic Windows 7 host logs written for security research. You get the task the writer was "
                "given (including one real example window) and the writer's draft. List concrete problems that make the "
                "draft unlike real Sysmon and Windows Security logs: missing or impossible parent processes, wrong timing or "
                "order, placeholder values, unrealistic paths, command lines or counts, labels that do not fit the stated "
                "condition. User and host names are masked as <user> and <host> on purpose; do not flag that. "
                "At most 8 short problems. Return an empty list if the draft looks like a real log.")
JUDGE_SCHEMA = {"type": "object", "required": ["problems"],
                "properties": {"problems": {"type": "array", "items": {"type": "string"}}}}
_base_run_one = run_one

def run_one(model, seed, cond):
    rec = _base_run_one(model, seed, cond)
    if not args.judge_rounds or not rec['valid_json']:
        return rec
    user, real, has_attack, max_out, schema, _ = build_prompt(seed, cond)
    raw, log = rec['output'], []
    for rnd in range(1, args.judge_rounds + 1):
        auto = rec['issues'] or 'none'
        verdict, n1 = generate(model, f"TASK GIVEN TO THE WRITER:\n{user}\n\nDRAFT:\n{raw}\n\n"
                               f"Automatic consistency checks flagged: {auto}", 1500, JUDGE_SCHEMA, JUDGE_SYSTEM)
        rec['tokens_out'] += n1
        try:
            problems = [p for p in json.loads(verdict)['problems'] if p.strip()][:8]
        except (json.JSONDecodeError, KeyError, TypeError):
            problems = []
        log.append(problems)
        if not problems:
            break
        fix = (f"{user}\n\nYour previous draft:\n{raw}\n\nA reviewer found these problems:\n- " + '\n- '.join(problems) +
               "\n\nWrite the corrected window in the same format, keeping the same condition and row counts.")
        new, n2 = generate(model, fix, max_out, schema); rec['tokens_out'] += n2
        try:
            obj = json.loads(new); issues = check(obj, cond, has_attack, real)
        except (json.JSONDecodeError, KeyError, TypeError):
            continue                                        # keep the last valid draft
        if any(i in ('no attack rows', 'attack rows in a benign window', 'bad time values') for i in issues):
            continue
        raw, rec['issues'] = new, '; '.join(issues)
        rec['synth_rows'] = f"{len(obj['proc'])}/{len(obj['files'])}/{len(obj['net'])}"
    rec['output'], rec['judge_problems'], rec['judge_rounds'] = raw, log, len(log)
    return rec

# ---------------- optional three-agent loop (--agent-rounds) ----------------
# Microsoft names the roles (generator, evaluator, improver) but not the prompts, round count or stopping rule.
# Those are our choices: stop when the evaluator has no problems left, or after --agent-rounds rounds.
# No agent sees the real seed window; they see only what the generator was given.
EVALUATOR_SYSTEM = ("You are the evaluator in a team that writes synthetic Windows 7 host logs for security research. Think like "
                    "an experienced threat researcher who reads Sysmon and Windows Security logs every day. You get the "
                    "generator's task (including one real example window) and the current draft. Judge whether the processes, "
                    "parents, command lines, files, network rows, timing and labels are what a real machine would record, and "
                    "whether attack rows follow the described exploit. For each problem name the row, what is wrong and why. "
                    "User and host names are masked as <user> and <host> on purpose; do not flag that. Installed programs may have the "
                    "same path as in the example; do not flag that either. At most 8 problems, "
                    "most serious first. Return an empty list if you would accept the draft as a real log.")
EVALUATOR_SCHEMA = {"type": "object", "required": ["problems"], "properties": {"problems": {"type": "array", "items": {
    "type": "object", "required": ["row", "problem", "reason"], "properties": {
        "row": {"type": "string"}, "problem": {"type": "string"}, "reason": {"type": "string"}}}}}}
IMPROVER_SYSTEM = ("You are the improver in a team that writes synthetic Windows 7 host logs for security research. You get the "
                   "generator's task, the current draft and the evaluator's feedback. Fix every listed problem with targeted "
                   "changes, keep the rows that were fine, and keep the condition, programs and row counts of the task. "
                   "Output only JSON that follows the schema.")
FATAL = ('no attack rows', 'attack rows in a benign window', 'bad time values')

def run_agents(model, seed, cond):
    if DRAFTS is None:
        rec = _base_run_one(model, seed, cond)              # agent 1: generator, same prompt as every other model
    else:
        rec = dict(DRAFTS[(seed.window_id, cond)])
    if not rec['valid_json'] or rec.get('agent_stop') == 'accepted by evaluator':
        return rec
    t0 = time.time()
    user, real, has_attack, max_out, schema, _ = build_prompt(seed, cond)
    raw, log, stop = rec['output'], list(rec.get('agent_log') or []), 'round limit'
    rec.setdefault('first_draft', raw); rec.setdefault('first_issues', rec['issues'])
    for _rnd in range(args.agent_rounds):
        verdict, n1 = generate(model, f"TASK GIVEN TO THE GENERATOR:\n{user}\n\nCURRENT DRAFT:\n{raw}\n\n"
                               f"Automatic consistency checks flagged: {rec['issues'] or 'none'}", 2000, EVALUATOR_SCHEMA, EVALUATOR_SYSTEM)
        rec['tokens_out'] += n1
        try:
            problems = json.loads(verdict)['problems'][:8]
        except (json.JSONDecodeError, KeyError, TypeError):
            log.append({'error': 'evaluator reply not valid'}); continue
        if not problems:
            log.append({'problems': []}); stop = 'accepted by evaluator'; break
        new, n2 = generate(model, f"TASK GIVEN TO THE GENERATOR:\n{user}\n\nCURRENT DRAFT:\n{raw}\n\n"
                           f"EVALUATOR FEEDBACK:\n{json.dumps(problems)}\n\nWrite the improved window.", max_out, schema, IMPROVER_SYSTEM)
        rec['tokens_out'] += n2
        try:
            obj = json.loads(new); issues = check(obj, cond, has_attack, real); used = not any(i in FATAL for i in issues)
        except (json.JSONDecodeError, KeyError, TypeError):
            used = False
        log.append({'problems': problems, 'revision_used': used})
        if used:
            raw, rec['issues'] = new, '; '.join(issues)
            rec['synth_rows'] = f"{len(obj['proc'])}/{len(obj['files'])}/{len(obj['net'])}"
    rec.update(output=raw, agent_log=log, agent_rounds=len(log), agent_stop=stop, seconds=round(rec['seconds'] + time.time() - t0, 1))
    return rec

DRAFTS = None
if args.drafts:
    with open(os.path.expanduser(args.drafts)) as f:
        DRAFTS = {(j['seed_id'], j['condition']): j for j in map(json.loads, f)}
if args.agent_rounds:
    if args.judge_rounds: sys.exit('use --judge-rounds or --agent-rounds, not both')
    run_one = run_agents
def warm_up(model): return None

# ======================= loop (same logic as generate.py, sequential) =======================
t_start, unfinished = time.time(), False
for model in args.models:
    out_dir = f'{D}/synthetic/{model.replace(":", "_").replace("/", "_")}' + ('_judge' if args.judge_rounds else '_agents' if args.agent_rounds else '') + args.out_suffix
    os.makedirs(out_dir, exist_ok=True)
    si, sn = map(int, args.shard.split('/'))
    tag = f'.shard{si}of{sn}' if sn > 1 else ''
    out_file = f'{out_dir}/{"pilot" if args.mode == "pilot" else "twins"}{tag}.jsonl'
    finished = load_done(out_file)
    plan = [(s, c) for k, (s, c) in enumerate(seed_plan(args.mode, args.n_benign)) if k % sn == si and (s.window_id, c) not in finished]
    print(f'\n===== {model}: {len(finished)} done, {len(plan)} to go -> {out_file}', flush=True)
    for i, (seed, cond) in enumerate(plan, 1):
        if time.time() - t_start > args.max_hours * 3600:
            unfinished = True; print('Time budget reached; run the same command again to continue.'); break
        rec = run_one(model, seed, cond)
        if rec['issues'].startswith('request failed'):     # not saved, so the next run tries this window again
            print(f"[{i}/{len(plan)}] {cond:2s} {rec['seed_id']:26s} {rec['issues']} (will retry next run)", flush=True)
            if 'AuthenticationError' in rec['issues'] or 'PermissionDenied' in rec['issues']:
                sys.exit('The API key was rejected: check OPENROUTER_API_KEY in .env.')
            continue
        append_jsonl(out_file, rec)
        while USAGE: append_jsonl(f'{out_dir}/usage{tag}.jsonl', USAGE.pop(0))
        print(f"[{i}/{len(plan)}] {cond:2s} {rec['seed_id']:26s} {rec['seconds']:6.1f}s try={rec['attempts']} "
              f"rows {rec['real_rows']:>9s} -> {rec['synth_rows']:9s} {rec['issues'] or 'OK'}", flush=True)
    if unfinished: break
print(f'\nSession time: {(time.time() - t_start) / 3600:.2f} h', flush=True)
sys.exit(3 if unfinished else 0)
