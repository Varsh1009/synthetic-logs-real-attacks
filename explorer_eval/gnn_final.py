"""Graph neural network detector for 2-minute windows (structure-aware, unlike the TF-IDF detectors).

Each window becomes a graph:
  - process nodes (one per program): name, parent, folder, command-line words, event types,
    first/last time, number of starts/stops, and timing flags (child starts before its parent, stops before it starts)
  - file nodes and network nodes, each linked to the program that made them
  - edges: parent -> child process, program -> file, program -> network destination
Row labels ('label', 'attack_count') are NEVER used as features.

Model: 3-layer GraphSAGE (mean aggregation, residual) + mean/max pooling + MLP, plain PyTorch (no PyG needed).
Same folds as the notebook: leave one CVE group out, test always on REAL held-out windows.
Validation: grouped 80/20 split (one attack run / one benign host-day stays on one side) for early stopping + threshold.

Experiments (results appended to data/eval/*.csv; rerunning skips finished rows, so the job can resume):
  T  transfer : train on real / twins / real + twins            -> test on real     (GNN and TF-IDF logreg)
  A  ablation : GNN with vs without timing features              (do the twins' timing errors matter?)
  S  scarcity : only k real attacks (+ copies / + twins)         -> test on real

FINAL RUN additions (writes NEW files *_final.csv, the earlier results stay untouched):
  - attack-day-only metrics (suffix _attackday): test only on windows from the attack days (attacks vs benign windows of
    the SAME host and day). A detector cannot score well here just by telling attack days from benign days.
  - masked variant: every name (program, parent, folder, command word, file folder, network destination) that never
    appears in REAL BENIGN TRAINING windows becomes the generic token RARE. The detector still sees "something unusual",
    but cannot memorise attacker-specific names (attacker IP, payload.exe) that twins copy from their prompts.
  - scarcity: TF-IDF logreg runs on the same training sets as the GNN; the strict test is also run masked.

Usage:  python gnn_final.py --data /path/to/synthlogs/data --part T|S [--quick]
"""
import argparse, json, os, re, time, zlib
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--models', nargs='*', default=['mistral:7b', 'qwen2.5:7b', 'gpt-4.1-mini'])
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--quick', action='store_true', help='1 fold, 1 seed, few epochs: checks that everything runs')
ap.add_argument('--part', choices=['T', 'S', 'both'], default='both', help='T = transfer, S = scarcity (run as two jobs in parallel)')
args = ap.parse_args()

D = os.path.abspath(args.data)
EVAL = f'{D}/eval/gnn_quick_test' if args.quick else f'{D}/eval'   # --quick never mixes into the real results
os.makedirs(EVAL, exist_ok=True)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FOLDS = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']
SEEDS = 1 if args.quick else args.seeds
EPOCHS = 5 if args.quick else args.epochs
if args.quick: FOLDS = FOLDS[:1]
print(f'device: {DEV} | folds: {FOLDS} | seeds: {SEEDS} | epochs: {EPOCHS}', flush=True)

# ---------------------------------------------------------------- data
w = pd.read_parquet(f'{D}/windows_splits.parquet')
TWINS = {}
for m in args.models:
    f = f'{D}/synthetic/{m.replace(":", "_")}/windows_splits.parquet'
    if os.path.exists(f): TWINS[m] = pd.read_parquet(f)
    else: print('missing (run the notebook C4 cell first):', f)
print('real windows:', len(w), '| twins:', {m: len(t) for m, t in TWINS.items()}, flush=True)
# Prompt example of each twin: every ATTACK twin's prompt also contained one OTHER real attack window (same CVE group).
EXAMPLE = {}
for m in TWINS:
    f = f'{D}/synthetic/{m.replace(":", "_")}/twins.jsonl'
    if os.path.exists(f):
        r = pd.read_json(f, lines=True)
        EXAMPLE[m] = {(x.seed_id, x.condition): x.example_id for x in r.itertuples()}

# Benign vocabulary: names seen in REAL benign TRAINING windows (same for every fold; test days are never used).
BENIGN = w[w.in_B & (w.benign_split == 'train')]

def _vocab(df):
    v = set()
    for r in df.itertuples():
        for x in json.loads(r.proc_json) if isinstance(r.proc_json, str) and r.proc_json else []:
            for k in ('process', 'parent'):
                v |= {'x:' + re.sub(r'^.*[\\/]', '', str(x.get(k) or '').lower()), 'd:' + re.sub(r'[\\/][^\\/]*$', '', str(x.get(k) or '').lower())}
            v |= {'c:' + c for c in re.findall(r'[a-z][a-z0-9_.-]{2,}', str(x.get('cmd') or '').lower())}
        for x in json.loads(r.file_json) if isinstance(r.file_json, str) and r.file_json else []:
            v.add('fd:' + str(x.get('folder') or '-').lower())
        for x in json.loads(r.net_json) if isinstance(r.net_json, str) and r.net_json else []:
            v.add('nd:' + str(x.get('destination') or ''))
    return v
VOCAB = _vocab(BENIGN)
print('benign vocabulary size (for masking):', len(VOCAB), flush=True)
MASK = False                                                          # switched on per experiment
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

# ---------------------------------------------------------------- TF-IDF logreg baseline (same split rules)
def window_doc(r):
    toks = []
    for x in _rows(r.proc_json):
        p, pp = _exe(x.get('process')), _exe(x.get('parent'))
        toks += [f'p:{p}', f'e:{x.get("event")}:{p}']
        if pp: toks.append(f'pc:{pp}>{p}')
        if x.get('cmd'): toks += ['c:' + mk('c', t) for t in WORD.findall(str(x['cmd']).lower())[:30]]
    for x in _rows(r.file_json): toks += [f"f:{_exe(x.get('process'))}:{x.get('ext') or '-'}", f"fd:{mk('fd', str(x.get('folder') or '-').lower())}"]
    for x in _rows(r.net_json):
        dst = mk('nd', str(x.get('destination') or ''))
        toks += [f"n:{_exe(x.get('process'))}:{dst.rsplit(':', 1)[-1]}", f"na:{x.get('action')}", f'nd:{dst}']
    return ' '.join(re.sub(r'\s+', '_', t) for t in toks) or 'empty'

def fit_logreg(tr, te, seed):
    y = tr.y.astype(int).values
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=2)
    X = vec.fit_transform([window_doc(r) for r in tr.itertuples()]); Xte = vec.transform([window_doc(r) for r in te.itertuples()])
    sp = split(y, val_groups(tr), seed)
    clf = LogisticRegression(class_weight='balanced', max_iter=3000, random_state=seed)
    if sp is None: return clf.fit(X, y).predict_proba(Xte)[:, 1], 0.5
    clf.fit(X[sp[0]], y[sp[0]])
    return clf.predict_proba(Xte)[:, 1], best_threshold(y[sp[1]], clf.predict_proba(X[sp[1]])[:, 1])

# ---------------------------------------------------------------- metrics + resumable results
def metrics(y, s, thr, runs=None, attack_day=None):
    """All metrics on the full test set, plus the same on attack-day windows only (suffix _attackday)."""
    out = _metrics(y, s, thr, runs)
    if attack_day is not None:
        a = np.asarray(attack_day, bool); ya = np.asarray(y).astype(int)[a]
        if ya.sum() and (ya == 0).sum():
            sub = _metrics(ya, np.asarray(s)[a], thr, None if runs is None else np.asarray(runs)[a])
            out.update({f'{k}_attackday': v for k, v in sub.items()}); out['n_benign_attackday'] = int((ya == 0).sum())
    return out

def _metrics(y, s, thr, runs=None):
    y = np.asarray(y).astype(int); yh = (s >= thr).astype(int); fpr, tpr, _ = roc_curve(y, s)
    out = dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s), F1=f1_score(y, yh, zero_division=0),
               precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh, zero_division=0),
               recall_at_1pct_FPR=float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
               FPR_at_90pct_recall=float(fpr[tpr >= 0.9].min()), FAR_real_benign=float(yh[y == 0].mean()))
    if runs is not None:
        out['attacks_caught'] = float(pd.Series(yh[y == 1]).groupby(np.asarray(runs)[y == 1]).max().mean())
    return out

class Results:
    def __init__(self, name, keys):
        self.path, self.keys = f'{EVAL}/{name}.csv', keys
        self.df = pd.read_csv(self.path) if os.path.exists(self.path) else pd.DataFrame()
        self.done = set(map(tuple, self.df[keys].astype(str).values)) if len(self.df) else set()
    def has(self, **k): return tuple(str(k[c]) for c in self.keys) in self.done
    def add(self, row):
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True); self.df.to_csv(self.path, index=False)
        self.done.add(tuple(str(row[c]) for c in self.keys))

# ---------------------------------------------------------------- T + A: transfer and timing ablation
t0 = time.time()
RT = Results('gnn_transfer_final', ['fold', 'train_on', 'detector', 'seed'])
for g in (FOLDS if args.part in ('T', 'both') else []):
    tr_real, te = real_fold(w, g)
    te = te[te.y.notna()]; tr_real = tr_real[tr_real.y.notna()]
    gte, runs, aday = graphs(te), attack_runs(te), te.in_BM.values
    sets = {'real': tr_real}
    for m, t in TWINS.items():
        sets[f'llm_{m}'] = twin_train(t, g)
        sets[f'real + llm_{m}'] = pd.concat([tr_real, twin_train(t, g)], ignore_index=True)
    for src, tr in sets.items():
        tr = tr[tr.y.notna()]; y = tr.y.astype(int).values
        for seed in range(SEEDS):
            for det, no_time in (('gnn', False), ('gnn_no_timing', True)):
                if RT.has(fold=g, train_on=src, detector=det, seed=seed): continue
                model, thr, fair = fit_gnn(graphs(tr), y, val_groups(tr), seed, no_time)
                RT.add(dict(fold=g, train_on=src, detector=det, seed=seed, fair_threshold=fair, n_train=len(tr),
                            n_train_attacks=int(y.sum()), **metrics(te.y, predict(model, gte, no_time), thr, runs, aday)))
            if not RT.has(fold=g, train_on=src, detector='tfidf_logreg', seed=seed):
                s, thr = fit_logreg(tr, te, seed)
                RT.add(dict(fold=g, train_on=src, detector='tfidf_logreg', seed=seed, fair_threshold=True, n_train=len(tr),
                            n_train_attacks=int(y.sum()), **metrics(te.y, s, thr, runs, aday)))
        print(f'T {g} {src}: done ({(time.time() - t0) / 60:.0f} min)', flush=True)

T = RT.df
if len(T):
    cols = ['AUPRC', 'F1', 'recall_at_1pct_FPR', 'FPR_at_90pct_recall', 'FAR_real_benign']
    print('\nT · Train on X, test on REAL held-out windows (mean over folds and seeds):')
    print(T.groupby(['train_on', 'detector'])[cols].mean().round(3).to_string())

    def paired(df, a_filter, b_filter, keys=('fold', 'seed')):
        a = df.query(a_filter).set_index(list(keys)).AUPRC; b = df.query(b_filter).set_index(list(keys)).AUPRC
        d = (a - b).dropna().values
        return (d.mean(), wilcoxon(d).pvalue if len(d) > 2 and (d != 0).any() else np.nan, len(d)) if len(d) else (np.nan, np.nan, 0)

    rows = []
    for src in T.train_on.unique():
        q = f'train_on == "{src}"'
        for name, a, b in (('GNN - TF-IDF logreg', 'detector == "gnn"', 'detector == "tfidf_logreg"'),
                           ('GNN with timing - without timing', 'detector == "gnn"', 'detector == "gnn_no_timing"')):
            mdiff, p, n = paired(T, f'{q} and {a}', f'{q} and {b}')
            rows.append(dict(train_on=src, comparison=name, mean_AUPRC_diff=mdiff, p_wilcoxon=p, n_pairs=n))
    CMP = pd.DataFrame(rows); CMP.to_csv(f'{EVAL}/gnn_comparisons_final.csv', index=False)
    ad = [c for c in ['AUPRC_attackday', 'recall_at_1pct_FPR_attackday', 'FAR_real_benign_attackday'] if c in T]
    print('\nT · ATTACK-DAY ONLY (attacks vs benign windows of the same day):')
    print(T.groupby(['train_on', 'detector'])[ad].mean().round(3).to_string())
    print('\nT/A · Paired comparisons (AUPRC):'); print(CMP.round(4).to_string(index=False))
    print('If timing helps real-trained GNNs but hurts twin-trained ones, the twins\' timing errors are teaching wrong structure.')

# ---------------------------------------------------------------- S: scarcity (FINAL, fair version)
# Training sets per (fold, k, rep), each trained with the GNN and with TF-IDF logreg:
#   real k                          only k real attack windows
#   real k + copies                 k windows copied up to 110 (no new information)
#   real k + own twins (m)          + only the twins generated FROM the k picked windows (fair)
#   real k + all twins (m)          + twins of every real attack in the training groups (NOT fair: more real seeds)
#   real k + prompt-example windows (m)              + the real windows shown as examples when making the own twins
#   real k + prompt-example windows + own twins (m)  same real data as the line above, plus the twins  -> STRICT TEST
# The two STRICT sets also run MASKED (attacker-specific names -> RARE).
RS = Results('gnn_scarcity_final', ['fold', 'k', 'rep', 'train_on', 'detector', 'masked'])
for g in (FOLDS if args.part in ('S', 'both') else []):
    tr_real, te = real_fold(w, g)
    te = te[te.y.notna()]; tr_real = tr_real[tr_real.y.notna()]
    runs, aday = attack_runs(te), te.in_BM.values
    ben, att = tr_real[tr_real.y == 0], tr_real[tr_real.y == 1]
    for k in [1, 2, 5, 10]:
        for rep in range(SEEDS):
            pick = att.sample(min(k, len(att)), random_state=rep)
            sets = {'real k': (pd.concat([ben, pick]), False),
                    'real k + copies (oversample)': (pd.concat([ben, pick, pick.sample(110, replace=True, random_state=rep)]), False)}
            for m, t in TWINS.items():
                ben_tw = t[t.in_B & (t.benign_split == 'train')]
                own = t[(t.y == 1) & t.seed_id.isin(pick.window_id)]
                ex_ids = {EXAMPLE.get(m, {}).get((x.seed_id, 'M' if x.in_M else 'BM')) for x in own.itertuples()} - {None}
                ex = tr_real[tr_real.window_id.isin(ex_ids - set(pick.window_id))]
                sets[f'real k + own twins ({m})'] = (pd.concat([ben, pick, ben_tw, own]), False)
                sets[f'real k + all twins ({m})'] = (pd.concat([ben, pick, ben_tw, t[(t.y == 1) & (t.cve_group != g)]]), False)
                for masked in (False, True):
                    sets[(f'real k + prompt-example windows ({m})', masked)] = (pd.concat([ben, pick, ex]), masked)
                    sets[(f'real k + prompt-example windows + own twins ({m})', masked)] = (pd.concat([ben, pick, ex, ben_tw, own]), masked)
            for key, (tr, masked) in sets.items():
                src = key[0] if isinstance(key, tuple) else key
                MASK = masked
                y = tr.y.astype(int).values
                real_row = tr.window_id.isin(w.window_id)
                base = dict(fold=g, k=k, rep=rep, train_on=src, masked=masked,
                            n_real_attacks=int(((tr.y == 1) & real_row).sum()), n_twin_attacks=int(((tr.y == 1) & ~real_row).sum()))
                if not RS.has(fold=g, k=k, rep=rep, train_on=src, detector='gnn', masked=masked):
                    model, thr, fair = fit_gnn(graphs(tr), y, val_groups(tr), rep)
                    RS.add(dict(base, detector='gnn', fair_threshold=fair, **metrics(te.y, predict(model, graphs(te), False), thr, runs, aday)))
                if not RS.has(fold=g, k=k, rep=rep, train_on=src, detector='tfidf_logreg', masked=masked):
                    s, thr = fit_logreg(tr, te, rep)
                    RS.add(dict(base, detector='tfidf_logreg', fair_threshold=True, **metrics(te.y, s, thr, runs, aday)))
            MASK = False
        print(f'S {g} k={k}: done ({(time.time() - t0) / 60:.0f} min)', flush=True)

S = RS.df
if len(S):
    S['arm'] = S.train_on + np.where(S.masked.astype(str) == 'True', ' [masked]', '')
    for metric in ('AUPRC', 'AUPRC_attackday'):
        if metric in S:
            print(f'\nS · {metric} by number of real attack windows k:')
            print(S.pivot_table(index=['detector', 'arm'], columns='k', values=metric, aggfunc='mean').round(3).to_string())
    # FOLD-LEVEL tests (each of the 6 test groups counts once): mean over k<=5 and reps per fold, then paired over folds
    rows = []
    def fold_test(det, a, b, metric):
        q = S[(S.detector == det) & (S.k <= 5)]
        A = q[q.arm == a].groupby('fold')[metric].mean(); B = q[q.arm == b].groupby('fold')[metric].mean()
        d = (A - B).dropna()
        if len(d) < 3: return
        rows.append(dict(detector=det, metric=metric, a=a, b=b, n_folds=len(d), mean_a=A[d.index].mean(), mean_b=B[d.index].mean(),
                         gain=d.mean(), folds_better=int((d > 0).sum()), p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0,
                         per_fold=' '.join(f'{x:+.3f}' for x in d)))
    for det in S.detector.unique():
        for metric in ('AUPRC', 'AUPRC_attackday'):
            if metric not in S: continue
            fold_test(det, 'real k + copies (oversample)', 'real k', metric)
            for m in TWINS:
                fold_test(det, f'real k + own twins ({m})', 'real k', metric)
                fold_test(det, f'real k + own twins ({m})', 'real k + copies (oversample)', metric)
                fold_test(det, f'real k + all twins ({m})', f'real k + own twins ({m})', metric)
                fold_test(det, f'real k + prompt-example windows + own twins ({m})', f'real k + prompt-example windows ({m})', metric)
                fold_test(det, f'real k + prompt-example windows + own twins ({m}) [masked]', f'real k + prompt-example windows ({m}) [masked]', metric)
    SG = pd.DataFrame(rows); SG.to_csv(f'{EVAL}/gnn_scarcity_final_tests.csv', index=False)
    print('\nS · FOLD-LEVEL paired tests, k <= 5 (n = 6 folds, smallest possible p = 0.031):')
    print(SG.drop(columns='per_fold').round(3).to_string(index=False) if len(SG) else '(needs at least 3 folds)')
    print('STRICT test = "prompt-example windows + own twins" vs "prompt-example windows" (same real data, only the twins differ).')
print(f'\nFINAL RUN DONE in {(time.time() - t0) / 3600:.2f} h. Files: eval/gnn_transfer_final.csv, gnn_scarcity_final.csv, gnn_scarcity_final_tests.csv')
