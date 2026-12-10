#!/usr/bin/env python3
"""Rebuild the four published log datasets from scratch and recompute the paper's numbers for them.

Datasets (same sources, versions and parsers as finalproject.ipynb Part B):
  EvidenceForge v2.1.2 (generated locally, 4 scenarios), Mordor / OTRF (7 recordings),
  AIT-LDS v2.1 russellmitchell no-pcaps (benign only), CAM-LDS manifestations_filtered (attack steps only).

Numbers recomputed against the real ATLASv2 windows (~/Desktop/gpt_twins_run/windows_splits.parquet):
  RQ1  set-Jaccard over process, parent_child, seq3, cmd_token; J_mean = their mean
       (notebook F1 jaccard_sets/jac; group 'benign' = dataset's benign windows vs ALL real B-condition windows,
        group 'attack-day attack' = dataset's attack windows vs real attack-day attack windows; notebook groups_for)
  RQ3  AUPRC on the held-out real CVE group. The paper figure comes from the grouped-validation rerun of Part G1
       (explorer_eval/extras.py X2, g1g_run, run on Explorer after 3_evaluation.ipynb); plain G1 (random validation
       split) is computed as well for comparison. Leave-one-CVE-group-out over G1..G6;
       training set per round = the dataset alone if it has both classes, dataset + real benign training windows
       if it is attack-only (CAM-LDS), dataset + real attack training windows if it is benign-only (AIT-LDS)
       (notebook train_sets); TF-IDF (min_df=2) fitted on the training set; logistic regression (seed 0),
       random forest (200 trees) and XGBoost (300 trees, CPU) with seeds 0-4; F1-best threshold on a ~20% validation
       split (X2: StratifiedGroupKFold over host_scenario_day groups; G1: random stratified); AUPRC = average_precision_score on the real test windows
       (real attack-day windows of the held-out group + real benign test days). Reported value = mean of
       all runs in a round, then mean over the six rounds ("LR/RF/XGB" pooling, evaluation/summarize.py).

Every parsing function below is copied unchanged from finalproject.ipynb (cells 5, 20, 22, 24, 26, 28) and the
X2 validation split from explorer_eval/extras.py; only the
Colab paths (/content, Drive) are replaced by --dl (downloads) and --work (built windows).

    python rebuild_published.py --dl <download dir> --work <build dir> --out <results json> [--seeds 5] [--check-against <windows_all_datasets.parquet>]
Needs: pandas, numpy, scikit-learn, xgboost, lxml, pyyaml, curl, git, uv (EvidenceForge needs Python >= 3.12 via uv).
"""
import os, sys, json, re, glob, time, subprocess, zipfile, hashlib, argparse, shutil, platform
from collections import Counter
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--dl', required=True, help='download / extraction directory (untrusted data only)')
ap.add_argument('--work', required=True, help='directory for the built event tables and windows')
ap.add_argument('--out', required=True, help='results JSON')
ap.add_argument('--seeds', type=int, default=5, help='seeds for random forest / XGBoost (Explorer run G_SEEDS = 5)')
ap.add_argument('--uv', default=shutil.which('uv') or 'uv')
ap.add_argument('--check-against', default=None,
                help='optional windows_all_datasets.parquet from the original Colab run: also scores those windows')
args = ap.parse_args()
DL, D, UV = os.path.abspath(args.dl), os.path.abspath(args.work), args.uv
os.makedirs(DL, exist_ok=True); os.makedirs(D, exist_ok=True)
done = lambda path: os.path.exists(path)

# ===== cell 5
# Shared helpers used by every dataset so all windows come out in the same format as ATLASv2.
import os, re, json, zipfile, hashlib
import numpy as np, pandas as pd

CAP_PROC, CAP_FILE, CAP_NET = 80, 25, 15      # same caps as ATLASv2 (Step 8c)
WINDOW = '2min'

EVENT_COLS = ['source', 'split', 'host', 'scenario', 'time', 'record_id', 'event_id', 'event_type', 'label',
              'view', 'pid', 'process', 'parent_pid', 'parent_process', 'command_line', 'target', 'user', 'detail']

SYSMON_TYPES = {1: 'process_create', 2: 'file_time_change', 3: 'network_connect', 5: 'process_terminate',
                6: 'driver_load', 7: 'image_load', 8: 'create_remote_thread', 9: 'raw_disk_read', 10: 'process_access',
                11: 'file_create', 12: 'registry_add_delete', 13: 'registry_set', 14: 'registry_rename',
                15: 'file_stream', 17: 'pipe_created', 18: 'pipe_connected', 22: 'dns_query', 23: 'file_delete',
                26: 'file_delete_logged'}
SEC_TYPES = {4688: 'process_create', 4689: 'process_terminate', 4663: 'object_access', 4660: 'object_delete',
             5156: 'network_connect', 5157: 'network_blocked', 4624: 'logon', 4625: 'logon_failed',
             4634: 'logoff', 4648: 'explicit_logon', 4672: 'special_privileges',
             4698: 'scheduled_task_created'}   # 4698 = persistence evidence listed in the proposal (slides 4-5)


def safe_extract(zip_path, dest, keep=None):
    """Unzip without allowing paths that escape `dest` (zip-slip protection).
    keep: optional regex; only members whose name matches are extracted."""
    dest = os.path.realpath(dest)
    pat = re.compile(keep) if keep else None
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            if pat is not None and not pat.search(m.filename):
                continue
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not target.startswith(dest + os.sep) and target != dest:
                raise ValueError(f'Unsafe path in zip: {m.filename}')
            zf.extract(m, dest)


def to_int(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or x == '':
        return None
    s = str(x).strip()
    try:
        return int(s, 16) if s.lower().startswith('0x') else int(float(s))
    except ValueError:
        return None


def basename(p):
    return re.sub(r'^.*[\\/]', '', str(p).lower()) if p is not None and pd.notna(p) else None


# ---------------- masking (same rules as ATLASv2) ----------------
def make_masker(hostnames, usernames=()):
    """Hide user names, host names and domain names everywhere in a string."""
    names = set()
    for h in hostnames:
        if not h: continue
        h = h.lower(); names.add(h)
        parts = h.split('.')
        if len(parts) > 1:
            names.add('.'.join(parts[1:]))          # domain, e.g. corp.example.com
            names.add(parts[1])                     # NetBIOS-style domain, e.g. hartfield-law
            names.add(parts[0])
    names = {n for n in names if len(n) >= 4 and n not in ('local', 'corp', 'com', 'lan')}
    hosts = sorted(names, key=len, reverse=True)
    host_re = re.compile('|'.join(re.escape(h) for h in hosts)) if hosts else None
    generic = {'system', 'null', 'backup', 'admin', 'administrator', 'guest', 'root', 'eve', 'user', 'service'}
    users = sorted({u.lower() for u in usernames if u and len(u) >= 3 and u.lower() not in generic}, key=len, reverse=True)
    user_re = re.compile(r'(?<![a-z0-9])(' + '|'.join(re.escape(u) for u in users) + r')(?![a-z0-9])') if users else None
    def mask(s):
        if s is None or (isinstance(s, float) and np.isnan(s)):
            return None
        s = str(s).lower()
        s = re.sub(r'c:\\users\\[^\\"\s]+', r'c:\\users\\<user>', s)
        s = re.sub(r'c:\\\\users\\\\[^\\"\s]+', r'c:\\\\users\\\\<user>', s)   # double-escaped paths
        s = re.sub(r'/home/[^/\s"]+', '/home/<user>', s)
        if host_re:
            s = host_re.sub('<host>', s)
        if user_re:
            s = user_re.sub('<user>', s)
        return s
    return mask


def mask_user(u):
    if u is None or (isinstance(u, float) and np.isnan(u)) or str(u).strip() in ('', '-'):
        return None
    lu = str(u).lower()
    if lu.startswith('nt authority') or lu in ('root', 'system', 'local service', 'network service'):
        return lu
    return '<host>\\<user>'


def folder_of(path):
    if path is None or pd.isna(path):
        return None
    s = str(path).lower()
    if '/' in s and '\\' not in s:                                 # Linux path
        s = re.sub(r'/[^/]*$', '', s) or '/'
        return '/'.join(s.split('/')[:5])
    s = re.sub(r'\\[^\\]*$', '', s)
    m = re.match(r'^((?:[^\\]*\\){0,4}[^\\]*)', s)
    return m.group(1) if m else s


def ext_of(path):
    m = re.search(r'\.([A-Za-z0-9]{1,6})$', str(path)) if path is not None and pd.notna(path) else None
    return m.group(1).lower() if m else ''


def assign_views(df):
    """Decide which events become process rows, file rows and network rows.
    Mirrors ATLASv2: process rows = process start/stop only; file and network rows are summaries."""
    v = pd.Series(None, index=df.index, dtype=object)
    sysmon, sec = df.source.eq('sysmon'), df.source.eq('security')
    has_sysmon_proc = (sysmon & df.event_id.isin([1, 5])).any()
    v[sysmon & df.event_id.isin([1, 5])] = 'proc'
    if not has_sysmon_proc:                                         # fall back to Security process events
        v[sec & df.event_id.isin([4688, 4689])] = 'proc'
    if (sec & df.event_id.eq(4663)).any():
        v[sec & df.event_id.eq(4663)] = 'file'
    else:
        v[sysmon & df.event_id.isin([11, 23, 26])] = 'file'
    if (sec & df.event_id.isin([5156, 5157])).any():
        v[sec & df.event_id.isin([5156, 5157])] = 'net'
    else:
        v[sysmon & df.event_id.eq(3)] = 'net'
    linux = df.source.isin(['audit', 'auth'])
    v[linux & df.event_type.isin(['process_create', 'process_terminate'])] = 'proc'
    v[linux & df.event_type.eq('file_access')] = 'file'
    v[linux & df.event_type.eq('network_connect')] = 'net'
    df['view'] = v
    return df


def finish_events(rows, hostnames, usernames=()):
    """Rows -> clean event table with masking, host codes and views."""
    df = pd.DataFrame(rows)
    for c in EVENT_COLS:
        if c not in df.columns:
            df[c] = None
    df['time'] = pd.to_datetime(df['time'], utc=True, format='ISO8601', errors='coerce')
    df = df.dropna(subset=['time'])
    mask = make_masker(hostnames, usernames)
    for c in ['process', 'parent_process', 'command_line', 'target']:
        df[c] = df[c].map(mask)
    df['user'] = df['user'].map(mask_user)
    codes = {h: f'h{i+1}' for i, h in enumerate(sorted(df.host.dropna().unique()))}   # anonymous host codes
    df['host'] = df.host.map(codes)
    df = assign_views(df)
    df = df.sort_values(['host', 'scenario', 'time']).reset_index(drop=True)
    df['day'] = df.time.dt.date.astype(str)
    return df[EVENT_COLS + ['day']], codes


def build_windows(df, group_of=lambda scenario: scenario):
    """Event table -> one row per 2-minute window, same columns as ATLASv2 windows_2min.parquet."""
    df = df.copy()
    df['win'] = df.time.dt.floor(WINDOW)
    key = ['split', 'host', 'scenario', 'win']
    meta = (df.groupby(key)
              .agg(n_all=('event_id', 'size'),
                   n_sysmon=('source', lambda s: int(s.isin(['sysmon', 'audit']).sum())),
                   n_file_access=('view', lambda s: int((s == 'file').sum())),
                   is_attack=('label', lambda s: int((s == 'attack').any())),
                   has_contaminated=('label', lambda s: int((s == 'contaminated').any())))
              .reset_index())
    proc = df[df.view == 'proc']
    files = df[df.view == 'file'].assign(p=lambda d: d.process.map(basename), folder=lambda d: d.target.map(folder_of),
                                         ext=lambda d: d.target.map(ext_of))
    fg = (files.groupby(key + ['p', 'folder', 'ext'], dropna=False)
               .agg(n=('event_id', 'size'), n_attack=('label', lambda s: int((s == 'attack').sum()))).reset_index())
    net = df[df.view == 'net'].assign(p=lambda d: d.process.map(basename),
                                      action=lambda d: np.where(d.event_id.eq(5157), 'blocked', 'allowed'))
    ng = (net.groupby(key + ['p', 'target', 'action'], dropna=False)
             .agg(n=('event_id', 'size'), n_attack=('label', lambda s: int((s == 'attack').sum()))).reset_index())

    def cap_proc(g):
        if len(g) <= CAP_PROC: return g, 0
        imp = g[g.label != 'benign']
        keep = pd.concat([imp, g[g.label == 'benign'].head(max(CAP_PROC - len(imp), 0))]).sort_values('time')
        return keep, len(g) - len(keep)

    def cap_sum(g, k):
        g = g.sort_values('n', ascending=False)
        att = g[g.n_attack > 0]
        keep = pd.concat([att, g[g.n_attack == 0].head(max(k - len(att), 0))]).sort_values('n', ascending=False)
        return keep, int(g.n.sum() - keep.n.sum())

    clean = lambda d: d.astype(object).where(d.notna(), None)
    pg, fgd, ngd = (dict(tuple(x.groupby(key))) for x in (proc, fg, ng))
    E_P, E_F, E_N = proc.iloc[0:0], fg.iloc[0:0], ng.iloc[0:0]
    out = []
    for r in meta.itertuples(index=False):
        k = (r.split, r.host, r.scenario, r.win)
        p, p_drop = cap_proc(pg.get(k, E_P).sort_values('time'))
        f, f_other = cap_sum(fgd.get(k, E_F), CAP_FILE)
        n, n_other = cap_sum(ngd.get(k, E_N), CAP_NET)
        p, f, n = clean(p), clean(f), clean(n)
        out.append(dict(
            window_id=f'{r.host}_{r.scenario}_{r.win:%m%d_%H%M}', split=r.split, host=r.host,
            scenario=r.scenario, cve_group=group_of(r.scenario), day=str(r.win.date()), start=r.win,
            label='attack' if r.is_attack else ('contaminated' if r.has_contaminated else 'benign'),
            n_events=int(r.n_all), n_sysmon=int(r.n_sysmon), n_file_access=int(r.n_file_access),
            n_proc_rows=len(p), n_file_rows=len(f), n_net_rows=len(n),
            proc_dropped=p_drop, file_other_count=f_other, net_other_count=n_other,
            proc_json=json.dumps([dict(t=round((x.time - r.win).total_seconds(), 1), event=x.event_type,
                                       process=x.process, parent=x.parent_process or '-', cmd=x.command_line,
                                       user=x.user, label=x.label) for x in p.itertuples()]),
            file_json=json.dumps([dict(process=x.p, folder=x.folder, ext=x.ext or '', count=int(x.n),
                                       attack_count=int(x.n_attack)) for x in f.itertuples()]),
            net_json=json.dumps([dict(process=x.p, destination=x.target, action=x.action, count=int(x.n),
                                      attack_count=int(x.n_attack)) for x in n.itertuples()])))
    win = pd.DataFrame(out).sort_values(['host', 'scenario', 'start']).reset_index(drop=True)
    empty = (win.n_proc_rows + win.n_file_rows + win.n_net_rows) == 0
    if empty.any():
        print(f'Dropped {int(empty.sum()):,} empty windows (no process, file or network rows)')
    win = win[~empty].reset_index(drop=True)
    win['approx_tokens'] = (win.proc_json.str.len() + win.file_json.str.len() + win.net_json.str.len()) // 4
    return win


def add_splits(w):
    """Same condition flags as ATLASv2 (Step 9). External datasets are training sources, so no twins are generated."""
    w = w.copy()
    w['y'] = w.label.map({'attack': 1, 'benign': 0})
    w['in_B'] = w.split.eq('benign')
    w['in_BM'] = w.split.eq('attack')
    w['in_M'] = w.label.eq('attack')

    def mview(r):
        p = [x for x in json.loads(r.proc_json) if x['label'] == 'attack']
        f = [{**x, 'count': x['attack_count']} for x in json.loads(r.file_json) if x['attack_count'] > 0]
        n = [{**x, 'count': x['attack_count']} for x in json.loads(r.net_json) if x['attack_count'] > 0]
        return pd.Series([json.dumps(p), json.dumps(f), json.dumps(n)])
    for c in ['m_proc_json', 'm_file_json', 'm_net_json']:
        w[c] = None
    if w.in_M.any():
        w.loc[w.in_M, ['m_proc_json', 'm_file_json', 'm_net_json']] = w[w.in_M].apply(mview, axis=1).values
    # benign train/test: first half of the benign time range trains, second half tests
    if w.in_B.any():
        cut = w.loc[w.in_B, 'start'].sort_values().iloc[w.in_B.sum() // 2]
        w['benign_split'] = np.where(w.in_B, np.where(w.start < cut, 'train', 'test'), None)
    else:
        w['benign_split'] = None
    for c in ['gen_B', 'gen_B_rq2_heldout', 'gen_BM', 'gen_M']:
        w[c] = False
    return w


def leftover_names(w, names):
    """Count windows that still contain any of the given real names as whole words (should be 0)."""
    blob = (w.proc_json + w.file_json + w.net_json).str.lower()
    skip = {'system', 'null', 'backup', 'admin', 'administrator', 'guest', 'root', 'eve', 'sources', 'host', 'user'}
    out = {}
    for n in names:
        if not n or n.lower() in skip or len(n) < 4: continue
        c = int(blob.str.contains(r'(?<![a-z0-9])' + re.escape(n.lower()) + r'(?![a-z0-9])', regex=True).sum())
        if c: out[n] = c
    return out


def summarize(w, name):
    print(f'\n===== {name}: {len(w):,} windows =====')
    print(w.groupby(['split', 'label']).size().to_string())
    print(f"B {int(w.in_B.sum())} | BM {int(w.in_BM.sum())} | M {int(w.in_M.sum())} | "
          f"tokens median {int(w.approx_tokens.median())}, p95 {int(w.approx_tokens.quantile(.95))}")

# ===== cell 20
# EvidenceForge: parse Windows Sysmon + Security XML and label events from GROUND_TRUTH.json
from lxml import etree

def _parse_xml(path, source):
    rows = []
    for _, ev in etree.iterparse(path, tag='{*}Event', huge_tree=True):
        sysn = ev.find('{*}System')
        eid = to_int(sysn.findtext('{*}EventID'))
        ed = ev.find('{*}EventData')
        d = {x.get('Name'): (x.text or '').strip() for x in ed} if ed is not None else {}
        host = (sysn.findtext('{*}Computer') or '').split('.')[0].lower()
        base = dict(source=source, host=host, time=sysn.find('{*}TimeCreated').get('SystemTime'),
                    record_id=to_int(sysn.findtext('{*}EventRecordID')) or 0, event_id=eid,
                    guid=d.get('ProcessGuid'), parent_guid=d.get('ParentProcessGuid'), logon_id=d.get('TargetLogonId'))
        if source == 'sysmon':
            if eid not in SYSMON_TYPES:
                ev.clear(); continue
            tgt = (f"{d.get('DestinationIp','')}:{d.get('DestinationPort','')}" if eid == 3 else
                   d.get('TargetFilename') or d.get('TargetObject') or d.get('QueryName') or d.get('TargetImage'))
            base.update(event_type=SYSMON_TYPES[eid], pid=to_int(d.get('ProcessId')), process=d.get('Image'),
                        parent_pid=to_int(d.get('ParentProcessId')), parent_process=d.get('ParentImage'),
                        command_line=d.get('CommandLine'), target=tgt, user=d.get('User'))
        else:
            if eid not in SEC_TYPES:
                ev.clear(); continue
            base.update(event_type=SEC_TYPES[eid], pid=to_int(d.get('ProcessId')), process=d.get('ProcessName'),
                        parent_pid=None, parent_process=None, command_line=None, target=None,
                        user=d.get('SubjectUserName'))
            if eid == 4688:
                base.update(pid=to_int(d.get('NewProcessId')), process=d.get('NewProcessName'),
                            parent_pid=to_int(d.get('ProcessId')), parent_process=d.get('ParentProcessName'),
                            command_line=d.get('CommandLine'))
            elif eid == 4663:
                base.update(target=d.get('ObjectName'), detail=f"{d.get('ObjectType')}|{d.get('AccessMask')}")
            elif eid in (5156, 5157):
                base.update(pid=to_int(d.get('ProcessID')), process=d.get('Application'), user=None,
                            target=f"{d.get('DestAddress')}:{d.get('DestPort')}")
            elif eid in (4624, 4625, 4648):
                base.update(user=d.get('TargetUserName'), target=d.get('IpAddress'))
            elif eid == 4698:
                base.update(target=d.get('TaskName'))
        rows.append(base)
        ev.clear()
        while ev.getprevious() is not None:
            del ev.getparent()[0]
    return rows


def parse_evidenceforge_bundle(bundle, scenario):
    """Return labeled event rows for one generated bundle, plus the real host names (for masking)."""
    rows = []
    for path in sorted(glob.glob(f'{bundle}/data/*/windows_event_sysmon.xml')):
        rows += _parse_xml(path, 'sysmon')
    for path in sorted(glob.glob(f'{bundle}/data/*/windows_event_security.xml')):
        rows += _parse_xml(path, 'security')
    gt = json.load(open(f'{bundle}/GROUND_TRUTH.json'))
    story = [e for e in gt.get('events', []) if e.get('ground_truth_section') == 'storyline' and e.get('emitted')]
    split = 'attack' if story else 'benign'
    df = pd.DataFrame(rows)
    df['t'] = pd.to_datetime(df.time, utc=True, format='ISO8601')
    df['label'] = 'benign'

    # 1. seed attack processes: (host, pid) from storyline events that name a process
    seeds = []
    for e in story:
        a = e.get('attributes', {}) or {}
        if a.get('pid') is not None:
            seeds.append((e['system'].split('.')[0].lower(), int(a['pid']), pd.Timestamp(e['time']),
                          basename(a.get('process_name'))))
    attack_guids, attack_pids = set(), set()
    pc = df[(df.source == 'sysmon') & (df.event_id == 1)]
    for host, pid, t0, pname in seeds:
        m = pc[(pc.host == host) & (pc.pid == pid) & (pc.t >= t0 - pd.Timedelta('5min'))]
        if pname:
            m = m[m.process.map(basename) == pname] if (m.process.map(basename) == pname).any() else m
        attack_pids.add((host, pid))
        attack_guids |= set(m.guid.dropna())
    # 2. forward trace: every descendant of an attack process is also attack (like REAPr)
    children = pc.groupby('parent_guid').guid.apply(list).to_dict()
    stack = list(attack_guids)
    while stack:
        g = stack.pop()
        for c in children.get(g, []):
            if c and c not in attack_guids:
                attack_guids.add(c); stack.append(c)
    guid_pid = pc[pc.guid.isin(attack_guids)][['host', 'pid']].dropna()
    attack_pids |= set(zip(guid_pid.host, guid_pid.pid.astype(int)))
    t_first = min((s[2] for s in seeds), default=None)
    by_guid = df.guid.isin(attack_guids)
    by_pid = [(h, p) in attack_pids for h, p in zip(df.host, df.pid.fillna(-1).astype(int))]
    after = df.t >= (t_first - pd.Timedelta('5min')) if t_first is not None else False
    df.loc[by_guid | (pd.Series(by_pid, index=df.index) & after), 'label'] = 'attack'
    # 3. storyline connections (host, ip, port, near the stated time) and logons (logon id)
    for e in story:
        a = e.get('attributes', {}) or {}
        host, t0 = e['system'].split('.')[0].lower(), pd.Timestamp(e['time'])
        if a.get('dst_ip') and a.get('dst_port'):
            dst = f"{a['dst_ip']}:{a['dst_port']}"
            near = (df.t - t0).abs() <= pd.Timedelta('2min')
            df.loc[(df.host == host) & df.target.eq(dst) & near, 'label'] = 'attack'
        if a.get('logon_id'):
            df.loc[(df.host == host) & df.logon_id.eq(a['logon_id']), 'label'] = 'attack'
    df['split'], df['scenario'] = split, scenario
    hostnames = set(df.host) | set(os.listdir(f'{bundle}/data'))
    users = set()
    rs = f'{bundle}/RESOLVED_SCENARIO.yaml'
    if os.path.exists(rs):
        users = set(re.findall(r'username:\s*"?([A-Za-z0-9._-]+)"?', open(rs, errors='ignore').read()))
    return (df.drop(columns=['t', 'guid', 'parent_guid', 'logon_id']).to_dict('records'),
            hostnames, users, len(seeds), len(story))


EF_DIR, EF_OUT = f'{DL}/ef/EvidenceForge', f'{D}/evidenceforge'
EF_SCENARIOS = {'baseline-only': 'tests/fixtures/scenarios/baseline-only.yaml',          # benign only (2 h)
                'credential-attack': 'tests/fixtures/scenarios/attack.yaml',             # stolen creds, lateral movement, exfil (4 h)
                'apt': 'tests/fixtures/scenarios/full-coverage-apt.yaml',                 # multi-stage APT on 11 hosts (6 h)
                'branch-office': 'scenarios/branch-office-example/scenario.yaml'}        # scan, beacon, RDP/SSH (6 h)

def step_evidenceforge():
    os.makedirs(EF_OUT, exist_ok=True)
    if not os.path.exists(EF_DIR):
        subprocess.run(['git', 'clone', '-q', '--depth', '1', '--branch', 'v2.1.2',
                        'https://github.com/Cisco-Talos/EvidenceForge.git', EF_DIR], check=True)
    subprocess.run([UV, 'sync', '-q'], cwd=EF_DIR, check=True)
    rows, hosts, users = [], set(), set()
    for name, yml in EF_SCENARIOS.items():
        bundle = f'{DL}/ef/out/{name}'
        if not os.path.exists(f'{bundle}/GROUND_TRUTH.json'):
            r = subprocess.run([UV, 'run', 'eforge', 'generate', yml, '-o', bundle, '--overwrite'],
                               cwd=EF_DIR, capture_output=True, text=True)
            assert os.path.exists(f'{bundle}/GROUND_TRUTH.json'), f'{name} failed:\n{r.stderr[-1500:]}'
        r, h, u, n_seed, n_story = parse_evidenceforge_bundle(bundle, name)
        rows += r; hosts |= h; users |= u
        print(f'{name:18s} events {len(r):>7,} | storyline events {n_story:3d} | attack processes {n_seed:3d} | '
              f'attack-labeled {sum(x["label"] == "attack" for x in r):5d}')
    df, codes = finish_events(rows, hosts, users)
    df.to_parquet(f'{EF_OUT}/events_clean.parquet', index=False)
    w = add_splits(build_windows(df))
    w.to_parquet(f'{EF_OUT}/windows_splits.parquet', index=False)
    summarize(w, 'EvidenceForge')
    print('leftover names:', leftover_names(w, list(hosts) + list(users)) or 'none')

# print('skip') if done(f'{D}/evidenceforge/windows_splits.parquet') else step_evidenceforge()   (run from main() below)

# ===== cell 22
# Mordor / OTRF Security Datasets: recordings of one attack technique each.
# There are no per-event labels, so we label the attack process tree: the technique's own program
# (the "seed"), every process it starts, and the launcher that started it if that launcher is a
# script host. Everything else in the recording (Windows services, other hosts) stays benign.

MORDOR_BASE = 'https://raw.githubusercontent.com/OTRF/Security-Datasets/master/datasets/atomic/windows'
MORDOR_SETS = {   # name: (path under MORDOR_BASE, seed programs)
    'regsvr32_sct':     ('defense_evasion/host/empire_launcher_sct_regsvr32.zip',       {'regsvr32.exe'}),
    'mshta_vbscript':   ('defense_evasion/host/cmd_mshta_vbscript_execute_psh.zip',     {'mshta.exe'}),
    'mshta_hta':        ('defense_evasion/host/psh_mshta_html_application_execution.zip', {'mshta.exe'}),
    'hh_html_payload':  ('defense_evasion/host/psh_hh_local_html_payload.zip',          {'hh.exe'}),
    'bitsadmin_dl':     ('defense_evasion/host/cmd_bitsadmin_download_psh_script.zip',  {'bitsadmin.exe'}),
    'vbs_launcher':     ('execution/host/empire_launcher_vbs.zip',                      {'wscript.exe', 'cscript.exe'}),
    'python_webserver': ('execution/host/psh_python_webserver.zip',                     {'python.exe', 'netsh.exe'}),
}
LAUNCHERS = {'powershell.exe', 'cmd.exe', 'wscript.exe', 'cscript.exe', 'mshta.exe', 'rundll32.exe', 'regsvr32.exe'}


def _g(o, *keys):
    for k in keys:
        if o.get(k) not in (None, ''):
            return o[k]
    return None


def parse_mordor_file(path, scenario, seeds):
    raw = []
    for line in open(path, errors='ignore'):
        line = line.strip()
        if not line:
            continue
        try:
            raw.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    rows = []
    for o in raw:
        eid = to_int(_g(o, 'EventID'))
        chan = str(_g(o, 'Channel') or '').lower()
        host = str(_g(o, 'Hostname', 'host') or 'host').split('.')[0].lower()
        base = dict(host=host, time=_g(o, '@timestamp', 'TimeCreated', 'UtcTime'),
                    record_id=to_int(_g(o, 'RecordNumber', 'EventRecordID')) or 0, event_id=eid,
                    guid=_g(o, 'ProcessGuid'), parent_guid=_g(o, 'ParentProcessGuid'))
        if 'sysmon' in chan and eid in SYSMON_TYPES:
            tgt = (f"{_g(o,'DestinationIp') or ''}:{_g(o,'DestinationPort') or ''}" if eid == 3 else
                   _g(o, 'TargetFilename', 'TargetObject', 'QueryName', 'TargetImage'))
            base.update(source='sysmon', event_type=SYSMON_TYPES[eid], pid=to_int(_g(o, 'ProcessId')),
                        process=_g(o, 'Image'), parent_pid=to_int(_g(o, 'ParentProcessId')),
                        parent_process=_g(o, 'ParentImage'), command_line=_g(o, 'CommandLine'),
                        target=tgt, user=_g(o, 'User'))
        elif chan == 'security' and eid in SEC_TYPES:
            base.update(source='security', event_type=SEC_TYPES[eid], pid=to_int(_g(o, 'ProcessId')),
                        process=_g(o, 'ProcessName'), user=_g(o, 'SubjectUserName'))
            if eid == 4688:
                base.update(pid=to_int(_g(o, 'NewProcessId')), process=_g(o, 'NewProcessName'),
                            parent_pid=to_int(_g(o, 'ProcessId')), parent_process=_g(o, 'ParentProcessName'),
                            command_line=_g(o, 'CommandLine'))
            elif eid == 4663:
                base.update(target=_g(o, 'ObjectName'), detail=f"{_g(o,'ObjectType')}|{_g(o,'AccessMask')}")
            elif eid in (5156, 5157):
                base.update(pid=to_int(_g(o, 'ProcessID')), process=_g(o, 'Application'), user=None,
                            target=f"{_g(o,'DestAddress')}:{_g(o,'DestPort')}")
            elif eid in (4624, 4625, 4648):
                base.update(user=_g(o, 'TargetUserName'), target=_g(o, 'IpAddress'))
            elif eid == 4698:
                base.update(target=_g(o, 'TaskName'))
        else:
            continue
        rows.append(base)
    df = pd.DataFrame(rows)
    df['t'] = pd.to_datetime(df.time, utc=True, format='ISO8601', errors='coerce')
    pc = df[(df.source == 'sysmon') & (df.event_id == 1)]
    seed_rows = pc[pc.process.map(basename).isin(seeds)]
    attack = set(seed_rows.guid.dropna())
    # launcher that started the seed (e.g. powershell -> regsvr32) is part of the attack too
    by_guid = pc.set_index('guid')
    for g in list(attack):
        par = by_guid.loc[g, 'parent_guid'] if g in by_guid.index else None
        par = par.iloc[0] if isinstance(par, pd.Series) else par
        par_img = pc.loc[pc.guid == par, 'process'].map(basename)
        par_name = par_img.iloc[0] if len(par_img) else basename(by_guid.loc[g, 'parent_process'] if g in by_guid.index else None)
        if par and par_name in LAUNCHERS:
            attack.add(par)
    children = pc.groupby('parent_guid').guid.apply(list).to_dict()
    stack = list(attack)
    while stack:                                   # forward trace through child processes
        for c in children.get(stack.pop(), []):
            if c and c not in attack:
                attack.add(c); stack.append(c)
    hp = pc[pc.guid.isin(attack)][['host', 'pid']].dropna()
    attack_pids = set(zip(hp.host, hp.pid.astype(int)))
    t0 = seed_rows.t.min() - pd.Timedelta('1min') if len(seed_rows) else None
    by_pid = pd.Series([(h, p) in attack_pids for h, p in zip(df.host, df.pid.fillna(-1).astype(int))], index=df.index)
    df['label'] = np.where(df.guid.isin(attack) | (by_pid & (df.t >= t0) if t0 is not None else False),
                           'attack', 'benign')
    df['split'], df['scenario'] = 'attack', scenario
    return df.drop(columns=['t', 'guid', 'parent_guid']).to_dict('records'), set(df.host), len(seed_rows)


M_OUT = f'{D}/mordor'
def step_mordor():
    os.makedirs(M_OUT, exist_ok=True); os.makedirs(f'{DL}/mordor', exist_ok=True)
    rows, hosts = [], set()
    for name, (rel, seeds) in MORDOR_SETS.items():
        z, dest = f'{DL}/mordor/{name}.zip', f'{DL}/mordor/{name}'
        if not os.path.exists(z):
            subprocess.run(['curl', '-sfL', '-o', z, f'{MORDOR_BASE}/{rel}'], check=True)
        safe_extract(z, dest, keep=r'\.json$')
        f = glob.glob(f'{dest}/**/*.json', recursive=True)[0]
        r, h, n_seed = parse_mordor_file(f, name, seeds)
        rows += r; hosts |= h
        print(f'{name:18s} events {len(r):>6,} | seed processes {n_seed} | attack-labeled {sum(x["label"] == "attack" for x in r):5d}')
    df, codes = finish_events(rows, hosts | {'mordor.local', 'mordordc'}, ['wardog', 'pgustavo'])
    df.to_parquet(f'{M_OUT}/events_clean.parquet', index=False)
    w = add_splits(build_windows(df))
    w.to_parquet(f'{M_OUT}/windows_splits.parquet', index=False)
    summarize(w, 'Mordor')
    print('leftover names:', leftover_names(w, list(hosts) + ['mordor.local', 'wardog', 'pgustavo']) or 'none')

# print('skip') if done(f'{D}/mordor/windows_splits.parquet') else step_mordor()   (run from main() below)

# ===== cell 24
# Linux audit + auth logs (AIT-LDS v2.1 and CAM-LDS). Mapped onto the same event categories as Windows:
# execve -> process_create, systemd service start/stop -> process_create/terminate,
# PATH records -> file_access, SOCKADDR (IPv4) -> network_connect, PAM/sshd sessions -> logon/logoff.
import socket, struct

_HDR = re.compile(r'type=(?P<type>\S+)\s+msg=audit\((?P<ts>\d+\.\d+):(?P<serial>\d+)\):\s?(?P<body>.*)')
_KV = re.compile(r'(\w+)=("[^"]*"|\'[^\']*\'|\S+)')
_AUTH = re.compile(r'^(?P<mon>\w{3})\s+(?P<day>\d+)\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+(?P<proc>[^:\[]+)(\[(?P<pid>\d+)\])?:\s*(?P<msg>.*)')
_MON = {m: i for i, m in enumerate(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], 1)}


def _kv(body):
    return {k: v.strip('"\'') for k, v in _KV.findall(body)}


def _ipv4(saddr):
    """Decode an auditd IPv4 sockaddr hex string into ip:port (None for other families)."""
    try:
        b = bytes.fromhex(saddr[:16])
        if struct.unpack('<H', b[:2])[0] != 2:
            return None
        return f"{socket.inet_ntoa(b[4:8])}:{struct.unpack('>H', b[2:4])[0]}"
    except (ValueError, struct.error, OSError):
        return None


def parse_audit(path, host, skip_lines=frozenset()):
    """Group audit records by event serial and turn each event into at most a few rows."""
    events = {}
    for i, line in enumerate(open(path, errors='ignore'), start=1):
        if i in skip_lines:
            continue
        m = _HDR.match(line)
        if not m:
            continue
        e = events.setdefault(m['serial'], {'ts': float(m['ts']), 'recs': []})
        e['recs'].append((m['type'], _kv(m['body']), i))
    rows, exe_of_pid = [], {}
    for serial, e in sorted(events.items(), key=lambda x: x[1]['ts']):
        recs = {t: kv for t, kv, _ in e['recs']}
        t = pd.to_datetime(e['ts'], unit='s', utc=True)
        sc = recs.get('SYSCALL', {})
        base = dict(source='audit', host=host, time=t, record_id=int(serial), event_id=0,
                    pid=to_int(sc.get('pid')), parent_pid=to_int(sc.get('ppid')),
                    process=sc.get('exe') or sc.get('comm'), user=sc.get('UID') or sc.get('uid'))
        if sc.get('syscall') in ('59', 'execve'):
            args = recs.get('EXECVE', {})
            argv = ' '.join(args[k] for k in sorted((k for k in args if re.fullmatch(r'a\d+', k)), key=lambda k: int(k[1:])))
            rows.append({**base, 'event_type': 'process_create', 'command_line': argv or None,
                         'parent_process': exe_of_pid.get(base['parent_pid'])})
            if base['pid'] is not None:
                exe_of_pid[base['pid']] = base['process']
        for typ, kv, _ in e['recs']:
            if typ == 'PATH' and kv.get('name') and kv.get('nametype') in ('NORMAL', 'CREATE', 'DELETE'):
                rows.append({**base, 'event_type': 'file_access', 'target': kv['name']})
            elif typ == 'SOCKADDR' and _ipv4(kv.get('saddr', '')):
                rows.append({**base, 'event_type': 'network_connect', 'target': _ipv4(kv['saddr'])})
            elif typ in ('SERVICE_START', 'SERVICE_STOP'):
                unit = kv.get('unit') or kv.get('msg', '')
                rows.append({**base, 'event_type': 'process_create' if typ == 'SERVICE_START' else 'process_terminate',
                             'process': f'/lib/systemd/system/{unit}.service', 'parent_process': '/lib/systemd/systemd',
                             'command_line': f'unit={unit}', 'user': 'root'})
            elif typ in ('USER_START', 'USER_END', 'USER_LOGIN'):
                rows.append({**base, 'event_type': 'logon' if typ != 'USER_END' else 'logoff',
                             'process': kv.get('exe'), 'user': kv.get('acct')})
    return rows


def parse_auth(path, host, year, skip_lines=frozenset()):
    rows = []
    for i, line in enumerate(open(path, errors='ignore'), start=1):
        if i in skip_lines:
            continue
        m = _AUTH.match(line)
        if not m:
            continue
        try:
            t = pd.Timestamp(year=year, month=_MON[m['mon']], day=int(m['day']), hour=int(m['time'][:2]),
                             minute=int(m['time'][3:5]), second=int(m['time'][6:8]), tz='UTC')
        except (KeyError, ValueError):
            continue
        msg = m['msg'].lower()
        etype = 'logon' if ('accepted' in msg or 'session opened' in msg) else \
                'logoff' if 'session closed' in msg else 'logon_failed' if 'failed' in msg else 'auth'
        rows.append(dict(source='auth', host=host, time=t, record_id=i, event_id=0, event_type=etype,
                         process=m['proc'].strip(), pid=to_int(m['pid'])))
    return rows


def ait_label_lines(labels_root, rel):
    p = os.path.join(labels_root, rel)
    s = set()
    if os.path.exists(p):
        for line in open(p):
            try: s.add(int(json.loads(line)['line']))
            except (json.JSONDecodeError, KeyError, ValueError): pass
    return frozenset(s)

# ===== cell 26
import yaml
AIT_URL, AIT_OUT, AIT_DIR = 'https://zenodo.org/records/19483937/files/russellmitchell_no-pcaps.zip?download=1', f'{D}/ait', f'{DL}/ait'
def step_ait():
    os.makedirs(AIT_OUT, exist_ok=True); os.makedirs(AIT_DIR, exist_ok=True)
    z = f'{AIT_DIR}/russellmitchell.zip'
    if not os.path.exists(z): subprocess.run(['curl', '-sfL', '-o', z, AIT_URL], check=True)
    safe_extract(z, AIT_DIR, keep=r'^(dataset\.yaml|labels/.*|gather/[^/]+/logs/(audit/audit\.log.*|auth\.log.*))$')
    spec = yaml.safe_load(open(f'{AIT_DIR}/dataset.yaml'))
    s0, s1 = pd.Timestamp(spec['start'], tz='UTC'), pd.Timestamp(spec['end'], tz='UTC')
    rows, hosts = [], set()
    for ap in sorted(glob.glob(f'{AIT_DIR}/gather/*/logs/audit/audit.log*')):
        host, rel = ap.split('/gather/')[1].split('/')[0], ap.split('/gather/')[1]; hosts.add(host)
        rows += parse_audit(ap, host, ait_label_lines(f'{AIT_DIR}/labels', rel))
    for ap in sorted(glob.glob(f'{AIT_DIR}/gather/*/logs/auth.log*')):
        host, rel = ap.split('/gather/')[1].split('/')[0], ap.split('/gather/')[1]
        rows += parse_auth(ap, host, s0.year, ait_label_lines(f'{AIT_DIR}/labels', rel))
    rows = [dict(r, split='benign', scenario='benign', label='benign') for r in rows if s0 <= pd.Timestamp(r['time']) <= s1]
    df, codes = finish_events(rows, hosts | {'russellmitchell.com', 'smith.russellmitchell.com'})
    df.to_parquet(f'{AIT_OUT}/events_clean.parquet', index=False)
    w = add_splits(build_windows(df))
    w.to_parquet(f'{AIT_OUT}/windows_splits.parquet', index=False)
    summarize(w, 'AIT-LDS v2.1')
    print('leftover names:', leftover_names(w, list(hosts) + ['russellmitchell']) or 'none')

# print('skip') if done(f'{D}/ait/windows_splits.parquet') else step_ait()   (run from main() below)

# ===== cell 28
CAM_URL = 'https://zenodo.org/records/18861762/files/manifestations_filtered.zip?download=1'
CAM_LABELS = 'https://raw.githubusercontent.com/ait-aecid/attack-manifestations-interpretation/main/labels.json'
CAM_OUT, CAM_DIR = f'{D}/camlds', f'{DL}/camlds'
def step_camlds():
    os.makedirs(CAM_OUT, exist_ok=True); os.makedirs(CAM_DIR, exist_ok=True)
    z = f'{CAM_DIR}/manifestations_filtered.zip'
    if not os.path.exists(z): subprocess.run(['curl', '-sfL', '-o', z, CAM_URL], check=True)
    safe_extract(z, CAM_DIR, keep=r'^manifestations_filtered/steps/[^/]+/[^/]+/logs/.*(audit\.log|auth\.log)')
    if not os.path.exists(f'{CAM_DIR}/labels.json'):
        subprocess.run(['curl', '-sfL', '-o', f'{CAM_DIR}/labels.json', CAM_LABELS], check=True)
    labels = json.load(open(f'{CAM_DIR}/labels.json'))
    rows, hosts = [], set()
    for sd in sorted(glob.glob(f'{CAM_DIR}/manifestations_filtered/steps/*')):
        step = os.path.basename(sd)
        tech = '|'.join(sorted((labels.get(step, {}) or {}).get('metadata', {}).keys())) or None
        srows = []
        for ap in glob.glob(f'{sd}/*/logs/**/audit.log*', recursive=True):
            host = ap.split(f'{step}/')[1].split('/')[0]; hosts.add(host)
            srows += parse_audit(ap, host)
        years = [pd.Timestamp(r['time']).year for r in srows] or [2025]
        for ap in glob.glob(f'{sd}/*/logs/**/auth.log*', recursive=True):
            host = ap.split(f'{step}/')[1].split('/')[0]
            srows += parse_auth(ap, host, max(set(years), key=years.count))
        rows += [dict(r, split='attack', scenario=step, label='attack', detail=tech) for r in srows]
    df, codes = finish_events(rows, hosts | {'attackbed.com'})
    df.to_parquet(f'{CAM_OUT}/events_clean.parquet', index=False)
    w = add_splits(build_windows(df, group_of=lambda s: s.rsplit('-', 1)[0]))
    w.to_parquet(f'{CAM_OUT}/windows_splits.parquet', index=False)
    summarize(w, 'CAM-LDS')
    print('leftover names:', leftover_names(w, list(hosts) + ['attackbed']) or 'none')

# print('skip') if done(f'{D}/camlds/windows_splits.parquet') else step_camlds()   (run from main() below)

# =====================================================================================================
# Evaluation (finalproject.ipynb F1 jaccard_sets / groups_for and G1 g1_run, via structure_aware/common.py)
# =====================================================================================================
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'structure_aware'))
import common as C

NAMES = {'evidenceforge': 'EvidenceForge', 'mordor': 'Mordor', 'ait': 'AIT-LDS', 'camlds': 'CAM-LDS'}


def jaccard_sets(df):
    S = dict(process=Counter(), parent_child=Counter(), seq3=Counter(), cmd_token=Counter())
    for r in df.itertuples():
        pr = sorted(C._rows(r.proc_json), key=lambda x: float(x.get('t') or 0))
        seq = [f"{'c' if x.get('event') == 'process_create' else 't'}:{C._exe(x.get('process'))}" for x in pr]
        for x in pr:
            p = C._exe(x.get('process')); S['process'][p] += 1
            if x.get('event') == 'process_create':
                S['parent_child'][f"{C._exe(x.get('parent')) or '-'}>{p}"] += 1
            if x.get('cmd'):
                S['cmd_token'].update(re.findall(r'[a-z][a-z0-9_.-]{2,}', str(x['cmd']).lower()))
        S['seq3'].update('|'.join(seq[i:i + 3]) for i in range(len(seq) - 2))
    return S


def jrow(src, group, s, r):
    A, B = jaccard_sets(s), jaccard_sets(r)
    row = dict(source=src, group=group, n_source=len(s), n_real=len(r))
    for k in A: row[f'J_{k}'] = C.jac(A[k], B[k])
    row['J_mean'] = float(pd.Series([row[f'J_{k}'] for k in A]).mean())   # pandas mean skips NaN, like the notebook
    return row


# ---- X2 grouped validation (explorer_eval/extras.py, unchanged). The paper's RQ3 numbers come from this rerun. ----
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import f1_score
VALIDATIONS = ['grouped', 'random']      # grouped = X2 (paper figure); random = original G1, kept for comparison
VAL_SPLIT_USED = Counter()

def val_groups(df):
    """Group = host_scenario_day (one attack run, or one benign host-day). A twin goes with its seed's group."""
    wid = df['window_id'].astype(str) if 'window_id' in df.columns else pd.Series(np.arange(len(df)).astype(str), index=df.index)
    if 'seed_id' in df.columns:
        wid = df['seed_id'].astype(str).where(df['seed_id'].notna(), wid)
    return wid.str.rsplit('_', n=1).str[0].values

def g_fit_predict(name, seed, Xtr, ytr, Xtests, groups=None):
    """Fit on ~80%, pick the F1-best threshold on ~20%. With groups: grouped split; random split if a side lacks a class.
    groups=None is exactly the original G1 g_fit_predict (random stratified 80/20 split)."""
    ytr = np.asarray(ytr).astype(int)
    pos_w = max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))
    fair = (ytr == 1).sum() >= 5 and (ytr == 0).sum() >= 5
    i_fit = i_val = None
    if fair and groups is not None:
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr, groups):
            if ytr[b].sum() >= 1 and (ytr[b] == 0).sum() >= 1 and ytr[a].sum() >= 2:
                i_fit, i_val = a, b; VAL_SPLIT_USED['grouped'] += 1; break
    if fair and i_fit is None:
        i_fit, i_val = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
        VAL_SPLIT_USED['random' if groups is None else 'random (fallback)'] += 1
    if fair:
        clf = C.g_model(name, seed, pos_w).fit(Xtr[i_fit], ytr[i_fit])
        pv = clf.predict_proba(Xtr[i_val])[:, 1]
        cands = np.unique(np.r_[pv, 0.5])
        thr = float(cands[int(np.argmax([f1_score(ytr[i_val], (pv >= c).astype(int), zero_division=0) for c in cands]))])
    else:
        clf = C.g_model(name, seed, pos_w).fit(Xtr, ytr); thr = 0.5; VAL_SPLIT_USED['no validation (too few attacks)'] += 1
    return [clf.predict_proba(X)[:, 1] for X in Xtests], thr, fair, clf


def evaluate(bench, w, seeds, tag):
    J = []
    for b, t in bench.items():
        if (t.y == 0).any(): J.append(jrow(b, 'benign', t[t.y == 0], w[w.in_B]))
        if (t.y == 1).any(): J.append(jrow(b, 'attack-day attack', t[t.y == 1], w[w.in_BM & (w.y == 1)]))
    J = pd.DataFrame(J)
    print(f'\n[{tag}] RQ1 Jaccard\n' + J.round(3).to_string(index=False), flush=True)

    w = C.add_docs(w); bench = {b: C.add_docs(t) for b, t in bench.items()}

    def train_sets(tr_real):
        sets = {'real': tr_real}
        for b, t in bench.items():
            t = t[t.y.notna()]
            if t.y.nunique() == 2: sets[b] = t
            elif (t.y == 1).all(): sets[f'{b} + real benign'] = pd.concat([t, tr_real[tr_real.y == 0]], ignore_index=True)
            elif (t.y == 0).all(): sets[f'{b} + real attacks'] = pd.concat([t, tr_real[tr_real.y == 1]], ignore_index=True)
        return sets

    rows = []
    for g in C.FOLDS:
        tr_real, te = C.real_fold(w, g); te = te[te.y.notna()]
        if not (te.y == 1).any(): continue
        for src, tr in train_sets(tr_real).items():
            tr = tr[tr.y.notna()]
            if (tr.y == 0).sum() < 5 or (tr.y == 1).sum() < 3:
                print(f'   {g} {src}: skipped (too few windows of one class)'); continue
            vec = C.g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            grp = val_groups(tr)
            for val in VALIDATIONS:
                for det in C.G_DETECTORS:
                    for seed in ([0] if det == 'logreg' else range(seeds)):
                        (s,), thr, fair, _ = g_fit_predict(det, seed, Xtr, tr.y, [Xte], groups=grp if val == 'grouped' else None)
                        rows.append(dict(validation=val, fold=g, train_on=src, detector=det, seed=seed, threshold=thr,
                                         fair_threshold=fair, n_train=len(tr), n_train_attacks=int((tr.y == 1).sum()),
                                         n_test=len(te), n_test_attacks=int((te.y == 1).sum()), **C.g_metrics(te.y, s, thr)))
        print(f'[{tag}] {g}: done ({len(rows)} runs)', flush=True)
    G = pd.DataFrame(rows)
    per_round = G.groupby(['validation', 'train_on', 'fold']).AUPRC.mean().unstack()
    pooled = per_round.mean(axis=1).unstack(0)
    per_det = G.groupby(['validation', 'train_on', 'detector', 'fold']).AUPRC.mean().groupby(['validation', 'train_on', 'detector']).mean().unstack()
    print(f'\n[{tag}] AUPRC (LR/RF/XGB pooled; columns = validation split)\n' + pooled.round(4).to_string(), flush=True)
    return J, G, per_round, pooled, per_det


def window_counts(t):
    return dict(windows=len(t), benign=int((t.y == 0).sum()), attack=int((t.y == 1).sum()),
                unlabeled=int(t.y.isna().sum()), by_split_label={f'{a}/{b}': int(n) for (a, b), n in t.groupby(['split', 'label']).size().items()},
                B=int(t.in_B.sum()), BM=int(t.in_BM.sum()), M=int(t.in_M.sum()))


def main():
    t0 = time.time()
    steps = dict(evidenceforge=step_evidenceforge, mordor=step_mordor, ait=step_ait, camlds=step_camlds)
    status = {}
    for b, f in steps.items():
        if done(f'{D}/{b}/windows_splits.parquet'):
            print(f'{b}: already built'); status[b] = 'built'; continue
        try:
            f(); status[b] = 'built'
        except Exception as e:                       # report, never invent: a failed dataset is left out
            print(f'{b}: FAILED: {e!r}'); status[b] = f'failed: {e!r}'
    bench = {b: pd.read_parquet(f'{D}/{b}/windows_splits.parquet') for b in steps if status[b] == 'built'}
    w = C.load_real()
    J, G, per_round, pooled, per_det = evaluate(bench, w, args.seeds, 'rebuilt')
    G.to_csv(os.path.join(os.path.dirname(os.path.abspath(args.out)), 'published_runs.csv'), index=False)

    key = {'evidenceforge': 'evidenceforge', 'mordor': 'mordor', 'ait': 'ait + real attacks', 'camlds': 'camlds + real benign'}
    paper = dict(J_mean_benign={'evidenceforge': 0.05, 'mordor': 0.00, 'ait': 0.00},
                 AUPRC={'evidenceforge': 0.023, 'mordor': 0.046, 'camlds': 0.079, 'ait': 0.103}, real_AUPRC=0.813)
    f = lambda v: None if v is None or pd.isna(v) else float(v)

    def auprc_block(pooled, per_round, per_det, k):
        out = {}
        for val in VALIDATIONS:
            out[val] = dict(mean=f(pooled[val].get(k)) if val in pooled else None,
                            per_round={r: f(v) for r, v in per_round.loc[(val, k)].items()} if (val, k) in per_round.index else None,
                            per_detector={d: f(v) for d, v in per_det.loc[(val, k)].items()} if (val, k) in per_det.index else None)
        return out

    res = dict(
        description=__doc__,
        procedure=dict(
            jaccard='finalproject.ipynb F1 jaccard_sets/jac: sets of process names, parent>child pairs (process_create), '
                    'ordered triples of create/terminate events (seq3), command-line words [a-z][a-z0-9_.-]{2,}; '
                    'plain set Jaccard per feature; J_mean = mean of the four. Group benign = dataset windows with y=0 vs all '
                    'real windows with in_B (5,832); group attack-day attack = dataset windows with y=1 vs real in_BM & y=1 (68).',
            auprc_paper='explorer_eval/extras.py X2 (g1g_run): same as notebook G1 but the 20% threshold-validation split is '
                        'StratifiedGroupKFold(5, shuffle, random_state=seed) over host_scenario_day groups (first fold with both '
                        'classes in validation and >=2 attacks in fit; random stratified split as fallback). LR seed 0, RF and '
                        'XGBoost seeds 0-4; TF-IDF min_df=2 fitted per round on the training set; leave-one-CVE-group-out G1..G6; '
                        'test = real attack-day windows of the held-out group + real benign test days; AUPRC = '
                        'average_precision_score. Value = mean of the 11 runs of a round, then mean over the 6 rounds '
                        '(equal runs per round, so identical to the plain mean the notebook printed).',
            auprc_random='notebook Part G1 (g1_run): identical except a random stratified 80/20 validation split.',
            training_sets='notebook train_sets: dataset alone if it has both classes (EvidenceForge, Mordor); CAM-LDS (attacks only) '
                          '+ real benign training windows of the round; AIT-LDS (benign only) + real attack training windows of the round.'),
        environment=dict(python=platform.python_version(), platform=platform.platform(),
                         sklearn=__import__('sklearn').__version__, xgboost=__import__('xgboost').__version__,
                         seeds_rf_xgb=args.seeds, real_windows=C.WINDOWS, n_real_windows=len(w)),
        build_status=status,
        validation_split_counts=dict(VAL_SPLIT_USED),
        real_AUPRC_LR_RF_XGB=auprc_block(pooled, per_round, per_det, 'real'),
        paper_values=paper,
        datasets={})
    for b, t in bench.items():
        jb = J[(J.source == b)]
        res['datasets'][NAMES[b]] = dict(
            window_counts=window_counts(t),
            jaccard={r.group: {k: f(getattr(r, k)) for k in ['n_source', 'n_real', 'J_process', 'J_parent_child', 'J_seq3', 'J_cmd_token', 'J_mean']}
                     for r in jb.itertuples()},
            train_on=key[b],
            AUPRC_LR_RF_XGB=auprc_block(pooled, per_round, per_det, key[b]),
            paper=dict(J_mean_benign=paper['J_mean_benign'].get(b), AUPRC=paper['AUPRC'].get(b)))
    if args.check_against:
        a = pd.read_parquet(args.check_against)
        orig = {b: a[a.dataset == b].drop(columns='dataset').reset_index(drop=True) for b in steps}
        Jo, Go, pro, po, pdo = evaluate(orig, w, args.seeds, 'original Colab windows')
        res['original_colab_windows'] = dict(
            file=args.check_against,
            window_counts={NAMES[b]: window_counts(t) for b, t in orig.items()},
            jaccard=Jo.to_dict('records'),
            AUPRC_LR_RF_XGB={NAMES[b]: auprc_block(po, pro, pdo, key[b]) for b in orig},
            real_AUPRC_LR_RF_XGB=auprc_block(po, pro, pdo, 'real'))
    res['runtime_min'] = round((time.time() - t0) / 60, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('saved', args.out)


if __name__ == '__main__':
    main()
