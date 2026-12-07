"""The graph detector (GraphSAGE over each window's process tree), as a module.

This is the same model, graph construction, validation split and threshold rule as explorer_eval/gnn_final.py,
pulled out so the full-metrics run can import it instead of running the whole cluster script.
Only the unmasked setting is used here (MASK = False), which is what the paper reports.
"""
import json, re, zlib
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 40
MASK, VOCAB = False, set()

def mk(kind, val):
    """Return val, or 'RARE' if masking is on and val never appeared in real benign training windows."""
    return val if (not MASK or val in ('', '-') or f'{kind}:{val}' in VOCAB) else 'RARE'

def real_fold(w, g):
    train = w[(w.in_BM & (w.cve_group != g) & w.y.notna()) | (w.in_B & (w.benign_split == 'train'))]
    test = w[(w.in_BM & (w.cve_group == g) & w.y.notna()) | (w.in_B & (w.benign_split == 'test'))]
    return train, test

def twin_train(t, g):
    """Twins allowed in training when group g is the test group (same rule as the notebook)."""
    return t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != g))]

def val_groups(df):
    wid = df['window_id'].astype(str)
    if 'seed_id' in df.columns:
        wid = df['seed_id'].astype(str).where(df['seed_id'].notna(), wid)
    return wid.str.rsplit('_', n=1).str[0].values

def attack_runs(test):
    return np.where(test.y == 1, test.scenario.astype(str) + '|' + test.host.astype(str), None)

# ---------------------------------------------------------------- window -> graph
NV = 2 ** 15
WORD = re.compile(r'[a-z][a-z0-9_.-]{2,}')
def _rows(j): return json.loads(j) if isinstance(j, str) and j else []
def _exe(p): return mk('x', re.sub(r'^.*[\\/]', '', str(p).lower())) if p not in (None, '', '-') and pd.notna(p) else ''
def _dir(p): return mk('d', re.sub(r'[\\/][^\\/]*$', '', str(p).lower())) if p not in (None, '', '-') and pd.notna(p) else ''
def h(tok): return zlib.crc32(tok.encode()) % (NV - 1) + 1          # 0 is never used
def num_(v):
    """Safe float: None, text or NaN in a twin's output become 0 (otherwise NaN reaches the model)."""
    try:
        v = float(v)
        return v if np.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0
NUM = ['first_t', 'last_t', 'n_create', 'n_term', 'child_before_parent', 'stop_before_start',
       'parent_in_window', 'is_proc', 'is_file', 'is_net', 'log_count']
TIME_COLS = [0, 1, 4, 5]                                              # zeroed in the "no timing" ablation

def window_graph(r):
    nodes, tokens, num, edges = {}, [], [], []
    def node(key, kind):
        if key not in nodes:
            nodes[key] = len(nodes); tokens.append(set()); v = np.zeros(len(NUM), np.float32)
            v[NUM.index('is_' + kind)] = 1; v[0] = 1.0; num.append(v)
        return nodes[key]
    proc = sorted(_rows(r.proc_json), key=lambda x: num_(x.get('t')))
    first_create = {}
    for x in proc:
        p, t = _exe(x.get('process')), min(max(num_(x.get('t')), 0), 120) / 120
        if not p: continue
        i = node('p:' + p, 'proc'); tk = tokens[i]
        tk |= {h('p:' + p), h('pd:' + _dir(x.get('process'))), h('e:' + str(x.get('event')))}
        pp = _exe(x.get('parent'))
        if pp: tk.add(h('pp:' + pp))
        if x.get('cmd'): tk |= {h('c:' + mk('c', c)) for c in WORD.findall(str(x['cmd']).lower())[:30]}
        v = num[i]; v[0] = min(v[0], t); v[1] = max(v[1], t)
        if x.get('event') == 'process_create':
            v[2] += 0.1; first_create.setdefault(p, t)
            if pp:
                j = node('p:' + pp, 'proc'); tokens[j].add(h('p:' + pp)); edges.append((j, i))
        elif x.get('event') == 'process_terminate':
            v[3] += 0.1
            if p not in first_create and any(y.get('event') == 'process_create' and _exe(y.get('process')) == p for y in proc):
                v[5] = 1                                              # stops before it starts
    for x in proc:                                                    # child starts before its parent was created here
        p, pp = _exe(x.get('process')), _exe(x.get('parent'))
        if p and x.get('event') == 'process_create' and pp in first_create:
            num[nodes['p:' + p]][6] = 1
            if first_create[p] < first_create[pp]: num[nodes['p:' + p]][4] = 1
    for x in _rows(r.file_json):
        p = _exe(x.get('process')); i = node(f'f:{len(nodes)}', 'file')
        tokens[i] |= {h('f:' + str(x.get('ext') or '-')), h('fd:' + mk('fd', str(x.get('folder') or '-').lower())), h('fp:' + p)}
        num[i][10] = np.log1p(max(num_(x.get('count')), 0)) / 10
        if p: j = node('p:' + p, 'proc'); tokens[j].add(h('p:' + p)); edges.append((j, i))
    for x in _rows(r.net_json):
        p = _exe(x.get('process')); dst = mk('nd', str(x.get('destination') or '')); i = node(f'n:{len(nodes)}', 'net')
        tokens[i] |= {h('n:' + dst.rsplit(':', 1)[-1]), h('nd:' + dst), h('na:' + str(x.get('action'))), h('np:' + p)}
        num[i][10] = np.log1p(max(num_(x.get('count')), 0)) / 10
        if p: j = node('p:' + p, 'proc'); tokens[j].add(h('p:' + p)); edges.append((j, i))
    for v in num:                                                     # nodes never timed: first_t back to 0
        if v[0] == 1.0 and v[1] == 0: v[0] = 0
    if not nodes:
        tokens, num = [{h('empty')}], [np.zeros(len(NUM), np.float32)]
    return dict(tok=[sorted(t) for t in tokens], num=np.nan_to_num(np.stack(num), nan=0.0, posinf=1.0, neginf=0.0), edges=np.array(edges, np.int64).reshape(-1, 2))

_GRAPH = {}
def graphs(df):
    out = []
    for r in df.itertuples():
        k = (r.window_id, MASK)
        if k not in _GRAPH: _GRAPH[k] = window_graph(r)
        out.append(_GRAPH[k])
    return out

def collate(gs, no_time=False):
    tok, off, num, ei, batch, n0 = [], [], [], [], [], 0
    for b, g in enumerate(gs):
        for t in g['tok']: off.append(len(tok)); tok += t
        x = g['num'].copy()
        if no_time: x[:, TIME_COLS] = 0
        num.append(x)
        e = g['edges'] + n0
        if len(e): ei += [e, e[:, ::-1]]
        n = len(g['tok']); ei.append(np.stack([np.arange(n0, n0 + n)] * 2, 1))   # self loops
        batch += [b] * n; n0 += n
    return (torch.tensor(tok, device=DEV), torch.tensor(off, device=DEV),
            torch.tensor(np.concatenate(num), device=DEV), torch.tensor(np.concatenate(ei).T.copy(), device=DEV),
            torch.tensor(batch, device=DEV), len(gs))

# ---------------------------------------------------------------- model
class GraphSAGE(nn.Module):
    def __init__(self, hid=64, layers=3):
        super().__init__()
        self.emb = nn.EmbeddingBag(NV, hid, mode='mean')
        self.inp = nn.Linear(hid + len(NUM), hid)
        self.convs = nn.ModuleList([nn.Linear(2 * hid, hid) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, 1))
    def forward(self, tok, off, num, ei, batch, G):
        x = torch.relu(self.inp(torch.cat([self.emb(tok, off), num], 1)))
        deg = torch.bincount(ei[1], minlength=len(x)).clamp(min=1).unsqueeze(1).float()
        for conv in self.convs:
            agg = torch.zeros_like(x).index_add_(0, ei[1], x[ei[0]]) / deg
            x = torch.relu(conv(torch.cat([x, agg], 1))) + x
        cnt = torch.bincount(batch, minlength=G).clamp(min=1).unsqueeze(1).float()
        mean = torch.zeros(G, x.shape[1], device=x.device).index_add_(0, batch, x) / cnt
        mx = torch.full((G, x.shape[1]), -1e9, device=x.device).scatter_reduce(0, batch.unsqueeze(1).expand_as(x), x, 'amax')
        return self.out(torch.cat([mean, mx], 1)).squeeze(1)

def predict(model, gs, no_time, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(gs), bs):
            out.append(torch.nan_to_num(torch.sigmoid(model(*collate(gs[i:i + bs], no_time))), nan=0.5).cpu().numpy())
    return np.concatenate(out) if out else np.array([])

def split(y, groups, seed):
    """Grouped 80/20 split with both classes on each side; random stratified split if impossible; None if < 5 attacks."""
    if y.sum() < 5 or (y == 0).sum() < 5: return None
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups):
        if y[b].sum() >= 1 and (y[b] == 0).sum() >= 1 and y[a].sum() >= 2: return a, b
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)

def best_threshold(y, p):
    c = np.unique(np.r_[p, 0.5])
    return float(c[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in c]))])

def fit_gnn(gs, y, groups, seed, no_time=False, bs=64):
    torch.manual_seed(seed); np.random.seed(seed)
    sp = split(y, groups, seed)
    fit_i, val_i = (sp if sp is not None else (np.arange(len(y)), None))
    model = GraphSAGE().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    pos_w = torch.tensor(max(1.0, (y[fit_i] == 0).sum() / max(1, y[fit_i].sum())), device=DEV)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    best, best_state, bad, rng = -1, None, 0, np.random.default_rng(seed)
    for ep in range(EPOCHS):
        model.train()
        for i in np.array_split(rng.permutation(fit_i), max(1, len(fit_i) // bs)):
            opt.zero_grad()
            loss = lossf(model(*collate([gs[j] for j in i], no_time)), torch.tensor(y[i], dtype=torch.float32, device=DEV))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if val_i is not None:
            pv = predict(model, [gs[j] for j in val_i], no_time)
            score = average_precision_score(y[val_i], pv)
            if score > best + 1e-4: best, best_state, bad = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    if best_state is not None: model.load_state_dict(best_state)
    thr = best_threshold(y[val_i], predict(model, [gs[j] for j in val_i], no_time)) if val_i is not None else 0.5
    return model, thr, val_i is not None

