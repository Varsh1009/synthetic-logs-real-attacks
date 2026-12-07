#!/usr/bin/env python3
"""Structure-aware twin generation ("graph first, text second").

The original twins asked the LLM to write the log rows directly. Here the LLM writes the PROCESS GRAPH
(who starts whom, when, with which command line), and code does the rest:

  1. Prompt: same seeds, same condition text, same attack hints and same leakage rules as generate_gpt.py, plus a
     "structure reference": the real full paths and real parent -> child links of the programs in the window, taken
     from real logs the twin is allowed to see (benign training days; for attacks, OTHER windows of the same CVE group,
     never the seed itself, never a held-out test day).
  2. The LLM returns a graph: nodes with a parent id (or -1 = started before the window / parent not logged),
     start and end times, path, command line, user and label, plus the file and network summaries.
  3. A graph checker rejects: a child that starts before its parent, times outside 0-120, parent -> child links never
     seen in the reference, program paths that do not match real Windows paths, placeholder values (example.com,
     documentation IPs, dummy GUIDs), self-describing names (malicious, exploit, ...), unmasked users, attack traffic
     to addresses that were not given, attack rows in benign windows or none in attack windows.
  4. Errors go back to the LLM for repair (up to 3 rounds by default). Twins that still fail are rejected (kept in the file,
     flagged, never used for training).
  5. Accepted graphs are rendered into log rows by code (create row at start, terminate row at end, parent path on
     both, rows sorted by time), so the rows can never contradict the graph.

Output: one JSON line per (seed, condition), same fields as generate_gpt.py's twins.jsonl, plus graph-check fields.
"""
import os, sys, json, re, time, copy, zlib, hashlib, argparse, pathlib, threading, datetime
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='gpt-4.1-mini')
ap.add_argument('--backend', default='openai', choices=['openai', 'ollama'])
ap.add_argument('--out', required=True)
ap.add_argument('--mode', default='full', choices=['full', 'pilot'])
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--repairs', type=int, default=3)
ap.add_argument('--env', default=os.path.expanduser('~/Desktop/finalproject_final/.env'))
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(__file__))
from common import load_real, _exe, _rows, FP, SELF_LABEL

TEMPERATURE, CMD_MAX = 0.8, 200
w = load_real()

# ---------------- same prompt pieces as generate_gpt.py (C2 cell) ----------------
ATTACK_DESC = {
  'G1': 'Adobe Flash exploit (CVE-2015-5122) delivered through a malicious web page opened in Firefox',
  'G2': 'Adobe Flash exploit (CVE-2015-3105) delivered through a malicious web page opened in Firefox',
  'G3': 'Microsoft Word Equation Editor exploit (CVE-2017-11882) inside a malicious document',
  'G4': 'Microsoft Word OLE/HTA exploit (CVE-2017-0199) inside a malicious document',
  'G5': 'Adobe Flash exploit (CVE-2015-5119) delivered through a malicious web page opened in Firefox',
  'G6': 'VBScript engine exploit (CVE-2018-8174) inside a malicious Word document'}
EXPLOIT = {'firefox.exe','plugin-container.exe','winword.exe','eqnedt32.exe','excel.exe','mshta.exe','regsvr32.exe','iexplore.exe'}
SHELL = {'powershell.exe','cmd.exe','conhost.exe'}
STAGE_TEXT = {
    'exploit': 'initial exploit (the victim program opens the malicious page or document)',
    'shell':   'attacker shell and commands',
    'exfil':   'collection and exfiltration (payload.exe reads and zips files and sends them to the attacker)',
    'payload': 'payload drop and execution (payload.exe starts)',
    'lateral': 'lateral movement (the python web server on host 1 serves the payload to host 2)'}

def short(row, malicious_only=False):
    pj, fj, nj = (row.m_proc_json, row.m_file_json, row.m_net_json) if malicious_only else (row.proc_json, row.file_json, row.net_json)
    return {'proc':  [dict(t=x['t'], ev=x['event'], p=x['process'] or '', pp=x['parent'] or '-', cmd=(x['cmd'] or '')[:CMD_MAX],
                           u=x['user'] or '', lab='attack' if x['label'] == 'attack' else 'benign') for x in json.loads(pj)],
            'files': [dict(p=x['process'] or '', dir=x['folder'] or '', ext=x['ext'] or '', n=x['count'], an=x['attack_count'])
                      for x in json.loads(fj)],
            'net':   [dict(p=x['process'] or '', dst=x['destination'] or '', act=x['action'], n=x['count'], an=x['attack_count'])
                      for x in json.loads(nj)]}

def pick_example(seed, cond):
    if cond == 'B':
        pool = w[w.in_B & (w.benign_split == 'train') & ~w.gen_B_rq2_heldout & (w.window_id != seed.window_id)]
    elif cond == 'BM':
        pool = w[w.gen_BM & (w.y == seed.y) & (w.cve_group == seed.cve_group) & (w.window_id != seed.window_id)]
    else:
        pool = w[w.gen_M & (w.cve_group == seed.cve_group) & (w.window_id != seed.window_id)]
    return pool.sample(1, random_state=zlib.crc32(seed.window_id.encode()) % 10_000).iloc[0]

def attack_programs(s):
    return ({_exe(x['p']) for x in s['proc'] if x['lab'] == 'attack'} |
            {x['p'] for x in s['files'] if x['an'] > 0} | {x['p'] for x in s['net'] if x['an'] > 0}) - {''}

def stage_keys(s):
    ap_, keys = attack_programs(s), []
    if ap_ & EXPLOIT: keys.append('exploit')
    if ap_ & SHELL: keys.append('shell')
    if 'payload.exe' in ap_:
        keys.append('exfil' if any(x['p'] == 'payload.exe' and x['an'] > 0 for x in s['files'] + s['net']) else 'payload')
    if 'python.exe' in ap_: keys.append('lateral')
    return keys

def visible_attack_rows(r, cond):
    s = short(r, cond == 'M')
    return sum(x['lab'] == 'attack' for x in s['proc']) + sum(x['an'] > 0 for x in s['files'] + s['net'])

def seed_plan(mode, n_benign=250):
    if mode == 'pilot':
        plan = ([(r, 'B') for r in w[w.gen_B & ~w.gen_B_rq2_heldout].sample(3, random_state=1).itertuples()] +
                [(r, 'BM') for r in w[w.gen_BM & (w.y == 1)].sample(3, random_state=1).itertuples()] +
                [(r, 'M') for r in w[w.gen_M].sample(2, random_state=2).itertuples()])
    else:
        held = w[w.gen_B & w.gen_B_rq2_heldout]; rest = w[w.gen_B & ~w.gen_B_rq2_heldout]
        n_h = min(len(held), round(0.2 * n_benign)); n_r = min(len(rest), n_benign - n_h)
        b = pd.concat([rest.sample(n_r, random_state=42), held.sample(n_h, random_state=42)])
        plan = ([(r, 'M') for r in w[w.gen_M].itertuples()] + [(r, 'BM') for r in w[w.gen_BM].itertuples()] +
                [(r, 'B') for r in b.itertuples()])
    return [(s, c) for s, c in plan if not (c == 'M' or (c == 'BM' and s.y == 1)) or visible_attack_rows(s, c) > 0]


# ---------------- structure reference built from real logs the twin may see ----------------
def lib_from(rows_iter):
    links, paths = Counter(), defaultdict(Counter)
    for pj in rows_iter:
        for x in _rows(pj):
            p = x.get('process') or ''
            if not p: continue
            paths[_exe(p)][p.lower()] += 1
            if x.get('parent') not in (None, '', '-'): paths[_exe(x['parent'])][x['parent'].lower()] += 1
            if x.get('event') == 'process_create':
                links[(_exe(x.get('parent')) or '-', _exe(p))] += 1
    return links, paths

BEN_LINKS, BEN_PATHS = lib_from(w[w.in_B & (w.benign_split == 'train')].proc_json)
ATT_ALL = w[w.in_BM & (w.y == 1)]
STARTS = {c for (_, c) in BEN_LINKS}
ATT = w[w.in_BM & (w.y == 1)]

def attack_lib(seed):
    """Attack-row links of OTHER real attack windows of the seed's CVE group (never the seed window itself)."""
    other = ATT[(ATT.cve_group == seed.cve_group) & (ATT.window_id != seed.window_id)]
    links, paths = Counter(), defaultdict(Counter)
    for pj in other.proc_json:
        for x in _rows(pj):
            p = x.get('process') or ''
            if not p: continue
            paths[_exe(p)][p.lower()] += 1
            if x.get('parent') not in (None, '', '-'): paths[_exe(x['parent'])][x['parent'].lower()] += 1
            if x.get('event') == 'process_create' and x.get('label') == 'attack':
                links[(_exe(x.get('parent')) or '-', _exe(p))] += 1
    return links, paths

def all_links_paths(seed, has_attack):
    links, paths = Counter(BEN_LINKS), defaultdict(Counter, {k: Counter(v) for k, v in BEN_PATHS.items()})
    att_links = Counter()
    if has_attack or seed.in_BM:
        al, apaths = attack_lib(seed)
        att_links = al
        for k, v in apaths.items(): paths[k].update(v)
        # benign background on the attack day: links of benign rows in other windows of the same group
        for pj in ATT[(ATT.cve_group == seed.cve_group) & (ATT.window_id != seed.window_id)].proc_json:
            for x in _rows(pj):
                if x.get('event') == 'process_create' and x.get('label') != 'attack':
                    links[(_exe(x.get('parent')) or '-', _exe(x.get('process')))] += 1
    return links, att_links, paths


# ---------------- graph format ----------------
GRAPH_FIELDS = ("Graph format. nodes: one entry per process instance. id = integer from 0; parent = id of the node that "
    "started it, or -1 if it was started before the window or its parent is not logged; parent_path = full path of that "
    "earlier parent when parent = -1, or '-' if not logged; path = full lowercase image path; cmd = command line; u = user; "
    "start = seconds from window start (0-120) when it starts, or -1 if it was already running; end = seconds when it ends, "
    "or -1 if still running at the end of the window; lab = benign or attack. files and net: the same summaries as before "
    "(p = program name; dir, ext, n, an; dst = ip:port, act = allowed or blocked).")

NODE = {"type": "object", "required": ["id", "parent", "parent_path", "path", "cmd", "u", "start", "end", "lab"], "properties": {
    "id": {"type": "integer"}, "parent": {"type": "integer"}, "parent_path": {"type": "string"},
    "path": {"type": "string"}, "cmd": {"type": "string"}, "u": {"type": "string"},
    "start": {"type": "number"}, "end": {"type": "number"}, "lab": {"type": "string", "enum": ["benign", "attack"]}}}
SCHEMA = {"type": "object", "required": ["nodes", "files", "net"], "properties": {
    "nodes": {"type": "array", "items": NODE},
    "files": {"type": "array", "items": {"type": "object", "required": ["p","dir","ext","n","an"], "properties": {
        "p": {"type": "string"}, "dir": {"type": "string"}, "ext": {"type": "string"},
        "n": {"type": "integer"}, "an": {"type": "integer"}}}},
    "net": {"type": "array", "items": {"type": "object", "required": ["p","dst","act","n","an"], "properties": {
        "p": {"type": "string"}, "dst": {"type": "string"}, "act": {"type": "string", "enum": ["allowed", "blocked"]},
        "n": {"type": "integer"}, "an": {"type": "integer"}}}}}}

def strict(s):
    s = copy.deepcopy(s)
    def walk(o):
        if isinstance(o, dict):
            if o.get('type') == 'object': o['additionalProperties'] = False
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(s); return s

def graph_from_short(s):
    """Real window (short format) -> graph format, used to show the example in the prompt."""
    nodes, open_by_path = [], {}
    for x in sorted(s['proc'], key=lambda r: r['t']):
        if x['ev'] == 'process_create':
            par = next((n['id'] for n in reversed(nodes) if n['path'] == x['pp'].lower() and n['end'] == -1), -1)
            n = dict(id=len(nodes), parent=par, parent_path='-' if par >= 0 else (x['pp'] or '-').lower(), path=x['p'].lower(),
                     cmd=x['cmd'], u=x['u'], start=x['t'], end=-1, lab=x['lab'])
            nodes.append(n); open_by_path.setdefault(n['path'], []).append(n)
        else:
            lst = [n for n in open_by_path.get(x['p'].lower(), []) if n['end'] == -1]
            if lst: lst[0]['end'] = x['t']
            else:
                n = dict(id=len(nodes), parent=-1, parent_path=(x['pp'] or '-').lower(), path=x['p'].lower(), cmd='', u=x['u'],
                         start=-1, end=x['t'], lab=x['lab'])
                nodes.append(n)
    return {'nodes': nodes, 'files': s['files'], 'net': s['net']}

def render(g):
    """Graph -> log rows in the twin format. Code, not the LLM, decides the rows, so they always agree with the graph."""
    by_id = {n['id']: n for n in g['nodes']}
    rows = []
    for n in g['nodes']:
        pp = by_id[n['parent']]['path'] if n['parent'] in by_id else (n['parent_path'] or '-')
        if n['start'] >= 0:
            rows.append(dict(t=round(float(n['start']), 1), ev='process_create', p=n['path'], pp=pp, cmd=n['cmd'][:CMD_MAX], u=n['u'], lab=n['lab']))
        if n['end'] >= 0:
            rows.append(dict(t=round(float(n['end']), 1), ev='process_terminate', p=n['path'], pp=pp, cmd='', u=n['u'], lab=n['lab']))
    rows.sort(key=lambda r: (r['t'], r['ev'] == 'process_terminate'))
    return {'proc': rows, 'files': g['files'], 'net': g['net']}


# ---------------- prompt ----------------
SYSTEM = ("You write realistic Windows 7 host activity for security research as a PROCESS GRAPH. Output only JSON that "
          "follows the schema. Paths are full lowercase Windows paths starting with c:\\. User and host names are masked "
          "as <user> and <host>. Real logs are plain: programs never have descriptive names like 'malicious' or "
          "'exploit', and real logs never contain placeholder values such as example.com, documentation IP ranges "
          "(192.0.2.x, 198.51.100.x, 203.0.113.x) or dummy IDs like 12345678-1234-....")

def trim_graph(g, n=25):
    keep = g['nodes'][:n]; ids = {k['id'] for k in keep}
    for k in keep:
        if k['parent'] not in ids and k['parent'] != -1: k = k
    return {'nodes': keep, 'files': g['files'][:10], 'net': g['net'][:8]}

def structure_reference(progs, links, att_links, paths, has_attack):
    lines = []
    for p in sorted(progs):
        pth = [k for k, _ in paths.get(p, Counter()).most_common(2)]
        par = [a for (a, b), _ in Counter({k: v for k, v in links.items() if k[1] == p}).most_common(4)]
        if not pth and not par: continue
        lines.append(f"- {p}: path {' or '.join(pth) if pth else '(not in reference)'}; "
                     f"started by {', '.join(par) if par else '(no parent seen)'}")
    out = "Structure reference from real logs (use these paths and parent -> child links):\n" + '\n'.join(lines)
    if has_attack:
        al = [f'{a} -> {b}' for (a, b), _ in att_links.most_common(15)]
        out += ("\nAttack parent -> child links seen in real runs of this exploit: " + ('; '.join(al) if al else '(none)'))
    return out

def build(seed, cond):
    real = short(seed, cond == 'M')
    ex = pick_example(seed, cond)
    exg = trim_graph(graph_from_short(short(ex, cond == 'M')))
    has_attack = cond == 'M' or (cond == 'BM' and seed.y == 1)
    progs = sorted(({_exe(x['p']) for x in real['proc']} | {x['p'] for x in real['files']} | {x['p'] for x in real['net']}) - {''})
    links, att_links, paths = all_links_paths(seed, has_attack)
    cond_text = {'B': 'normal user activity on a benign day, no attack',
                 'BM': 'a window from the attack day' + (' that CONTAINS attack activity' if has_attack else ' with NO attack activity'),
                 'M': 'ONLY the attack activity of this window (no background noise)'}[cond]
    dsts = sorted({x['dst'] for x in real['net'] if x['an'] > 0})
    if has_attack:
        ap_ = attack_programs(real)
        st = [STAGE_TEXT[k] for k in stage_keys(real)] or ['side effects of the attack (attack programs touching files or the network)']
        attack_text = (f"- The overall attack is a {ATTACK_DESC[seed.cve_group]}.\n"
                       f"- In THIS window the attack is only at these stages: {'; '.join(st)}. Do not add other attack stages.\n"
                       f"- The attack-related programs in this window are: {', '.join(sorted(ap_))}.\n" +
                       (f"- Attack network traffic goes to: {', '.join(dsts)}.\n" if dsts else "- There is no attack network traffic in this window.\n") +
                       "- Only nodes and rows of these attack programs get lab='attack' and an > 0. Everything else is normal "
                       "background activity with lab='benign' and an = 0.")
    else:
        attack_text = "- Every node must have lab='benign' and every file and network row an = 0."
    n_c = sum(x['ev'] == 'process_create' for x in real['proc']); n_t = len(real['proc']) - n_c
    user = (f"Here is one REAL example window (2 minutes) written as a process graph:\n{json.dumps(exg)}\n\n{GRAPH_FIELDS}\n\n"
            f"{structure_reference(progs, links, att_links, paths, has_attack)}\n\n"
            f"Now write a NEW, different 2-minute window as a process graph with these properties:\n- Condition: {cond_text}\n"
            f"- About {n_c} processes start and {n_t} processes end inside the window; {len(real['files'])} file rows and "
            f"{len(real['net'])} network rows.\n- Programs that appear in it: {', '.join(progs)}\n{attack_text}\n"
            "Rules: a child starts after its parent; use only parent -> child links and paths from the structure reference "
            "(or parent = -1 with parent_path '-' when the parent is not logged); keep command lines in the style of real "
            "Windows command lines; do not copy file names, folders or command lines from the example.")
    att_progs = attack_programs(real) if has_attack else set()
    for pj in ATT_ALL[(ATT_ALL.cve_group == seed.cve_group) & (ATT_ALL.window_id != seed.window_id)].proc_json:
        for x in _rows(pj):
            if x.get('event') == 'process_create': att_progs.add(_exe(x.get('process')))
    ctx = dict(att_progs=att_progs, real=real, has_attack=has_attack, links=links, att_links=att_links, paths=paths, dsts=set(dsts), progs=set(progs))
    return user, ctx, ex.window_id


# ---------------- graph checker ----------------
_DST = re.compile(r'^\S+:\d{1,5}$')
_EXT = re.compile(r'^[a-z0-9]{0,8}$')
_USERS = {'host\\user', 'user', 'root', 'system', 'local service', 'network service', 'local system', 'localsystem'}
def user_ok(u):
    u = u.lower().replace('<', '').replace('>', '').strip()
    return u == '' or u in _USERS or u.startswith('nt authority') or (u.startswith('host\\') and u[5:] in _USERS)

def graph_errors(g, ctx):
    errs = []
    nodes = g.get('nodes', [])
    if not nodes:
        return ['no process nodes'] if ctx['real']['proc'] else []
    by_id = {}
    for n in nodes:
        if n['id'] in by_id: errs.append(f"duplicate node id {n['id']}")
        by_id[n['id']] = n
    allowed = set(ctx['links']) | set(ctx['att_links'])
    for n in nodes:
        p = _exe(n['path'])
        if not n['path'].lower().startswith('c:\\') and n['path'].lower() not in BEN_PATHS.get(p, {}): errs.append(f"node {n['id']}: path must start with c:\\")
        if n['start'] != -1 and not (0 <= n['start'] <= 120): errs.append(f"node {n['id']}: start {n['start']} outside 0-120")
        if n['end'] != -1 and not (0 <= n['end'] <= 120): errs.append(f"node {n['id']}: end {n['end']} outside 0-120")
        if n['start'] == -1 and n['end'] == -1: errs.append(f"node {n['id']}: neither starts nor ends in the window")
        if n['start'] != -1 and n['end'] != -1 and n['end'] < n['start']: errs.append(f"node {n['id']}: ends before it starts")
        if n['parent'] != -1:
            par = by_id.get(n['parent'])
            link = ('-', p)
            if par is None: errs.append(f"node {n['id']}: parent {n['parent']} does not exist")
            else:
                if n['start'] == -1: errs.append(f"node {n['id']}: has a parent node in the window but no start time")
                elif par['start'] != -1 and par['start'] > n['start']:
                    errs.append(f"node {n['id']} ({p}) starts at {n['start']} before its parent node {par['id']} at {par['start']}")
                if par['end'] != -1 and n['start'] != -1 and par['end'] < n['start']:
                    errs.append(f"node {n['id']} ({p}) starts after its parent node {par['id']} has ended")
                link = (_exe(par['path']), p)
        else:
            link = (_exe(n['parent_path']) or '-', p)
        if n['start'] != -1 and link[0] == '-' and p not in STARTS and p not in ctx['att_progs']:
            errs.append(f"node {n['id']}: {p} never starts inside a window in real logs (it is already running); use start -1 or leave it out")
        if n['start'] != -1 and link[0] != '-' and link not in allowed:
            errs.append(f"node {n['id']}: link {link[0]} -> {link[1]} never appears in real logs; use a parent from the structure reference or -1 with parent_path '-'")
        known = BEN_PATHS.get(p)          # system programs only; attacker files may live anywhere
        if known and n['path'].lower() not in known:
            errs.append(f"node {n['id']}: {p} runs from {known.most_common(1)[0][0]} in real logs, not {n['path']}")
        if not user_ok(n['u']): errs.append(f"node {n['id']}: user must be masked (<host>\\<user> or nt authority\\...)")
    blob = json.dumps(g)
    m = FP.search(blob)
    if m: errs.append(f"placeholder value '{m.group(0)}' never appears in real logs")
    m = SELF_LABEL.search(blob)
    if m: errs.append(f"descriptive word '{m.group(0)}' never appears in real logs; use real program, file and URL names")
    for x in g.get('net', []):
        if x['dst'] and not _DST.match(x['dst']): errs.append(f"network destination {x['dst']} is not ip:port")
        if x['an'] > 0 and ctx['dsts'] and x['dst'] not in ctx['dsts']: errs.append(f"attack traffic to {x['dst']} was not given; use {', '.join(sorted(ctx['dsts']))}")
    for x in g.get('files', []):
        if not _EXT.match(x['ext'] or ''): errs.append(f"file extension {x['ext']} is not valid")
    for x in g.get('files', []) + g.get('net', []):
        if x['n'] < x['an'] or x['an'] < 0: errs.append('a file or network row has more attack accesses than accesses')
    att = sum(n['lab'] == 'attack' for n in nodes) + sum(x['an'] > 0 for x in g.get('files', []) + g.get('net', []))
    if ctx['has_attack'] and not att: errs.append('the window must contain attack activity but has none')
    if not ctx['has_attack'] and att: errs.append('the window must not contain attack activity')
    return sorted(set(errs))[:12]


# ---------------- model calls ----------------
def load_env(p):
    if os.path.exists(p):
        for line in open(p).read().splitlines():
            k, _, v = line.partition('=')
            if k.strip() and v.strip() and k.strip() not in os.environ:
                os.environ[k.strip()] = v.strip().strip('"').strip("'")

if args.backend == 'openai':
    load_env(args.env)
    from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, APIStatusError
    client = OpenAI(timeout=300, max_retries=0)
    def call(messages, max_out):
        for wait_s in (5, 15, 45, 90, 180, None):
            try:
                r = client.chat.completions.create(model=args.model, temperature=TEMPERATURE, seed=42, max_completion_tokens=max_out,
                    messages=messages, response_format={'type': 'json_schema', 'json_schema': {'name': 'graph', 'strict': True, 'schema': strict(SCHEMA)}})
                u = r.usage
                return r.choices[0].message.content or '', (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
            except (RateLimitError, APIConnectionError, APITimeoutError) as e:
                if wait_s is None: raise
                time.sleep(wait_s)
else:
    import requests
    def call(messages, max_out):
        r = requests.post('http://localhost:11434/api/chat', json={'model': args.model, 'stream': False, 'format': SCHEMA,
            'messages': messages, 'options': {'num_ctx': 16384, 'temperature': TEMPERATURE, 'num_predict': max_out,
                                              'repeat_penalty': 1.1, 'seed': 42}}, timeout=1800)
        r.raise_for_status(); j = r.json()
        return j['message']['content'], j.get('prompt_eval_count', 0), j.get('eval_count', 0)


def run_one(seed, cond):
    user, ctx, ex_id = build(seed, cond)
    max_out = min(16000, max(3000, 120 * len(ctx['real']['proc']) + 80 * (len(ctx['real']['files']) + len(ctx['real']['net'])) + 1000))
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
    t0, tin, tout, history, g, errs = time.time(), 0, 0, [], None, ['not run']
    for attempt in range(1 + args.repairs):
        raw, a, b = call(msgs, max_out); tin += a; tout += b
        try:
            g = json.loads(raw); errs = graph_errors(g, ctx)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            g, errs = None, [f'invalid JSON: {str(e)[:60]}']
        history.append(len(errs))
        if not errs: break
        msgs += [{'role': 'assistant', 'content': raw},
                 {'role': 'user', 'content': 'The graph checker found these problems:\n- ' + '\n- '.join(errs) +
                  '\nFix every problem and return the complete corrected graph as JSON.'}]
    accepted = g is not None and not errs
    out = render(g) if g is not None else None
    return dict(seed_id=seed.window_id, condition=cond, cve_group=seed.cve_group, has_attack=ctx['has_attack'],
                rq4_heldout=bool(seed.gen_B_rq2_heldout), example_id=ex_id, model=args.model + '+graph',
                prompt_sha256=hashlib.sha256(user.encode()).hexdigest()[:16],
                valid_json=accepted, accepted=accepted, rounds=len(history), errors_per_round=history,
                issues='; '.join(errs), seconds=round(time.time() - t0, 1), tokens_in=tin, tokens_out=tout,
                real_rows=f"{len(ctx['real']['proc'])}/{len(ctx['real']['files'])}/{len(ctx['real']['net'])}",
                synth_rows=f"{len(out['proc'])}/{len(out['files'])}/{len(out['net'])}" if out else '-',
                output=json.dumps(out) if out else None, graph=json.dumps(g) if g else None,
                created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))


def main():
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            if l.strip():
                j = json.loads(l); done.add((j['seed_id'], j['condition']))
    plan = [(s, c) for s, c in seed_plan(args.mode) if (s.window_id, c) not in done]
    print(f'{args.model}: {len(done)} done, {len(plan)} to go -> {args.out}', flush=True)
    lock = threading.Lock(); n_ok = 0; t_start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(run_one, s, c): (s.window_id, c) for s, c in plan}
        for i, f in enumerate(as_completed(futs), 1):
            sid, c = futs[f]
            try:
                rec = f.result()
            except Exception as e:
                print(f'[{i}/{len(plan)}] {c} {sid} FAILED {type(e).__name__}: {str(e)[:120]} (rerun to retry)', flush=True)
                if 'auth' in str(e).lower() or 'api key' in str(e).lower(): os._exit(2)
                continue
            with lock:
                with open(args.out, 'a') as fh: fh.write(json.dumps(rec) + '\n')
            n_ok += rec['accepted']
            print(f"[{i}/{len(plan)}] {c:2s} {sid:24s} rounds={rec['rounds']} errs={rec['errors_per_round']} "
                  f"{'ACCEPTED' if rec['accepted'] else 'REJECTED: ' + rec['issues'][:90]} {rec['seconds']}s", flush=True)
    print(f'done: {n_ok} accepted, {(time.time() - t_start) / 60:.1f} min', flush=True)

if __name__ == '__main__':
    main()
