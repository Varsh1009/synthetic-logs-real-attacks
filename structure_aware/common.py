"""Shared pieces for the structure-aware generation experiment.

Everything here is copied from 3_evaluation.ipynb / generate_gpt.py (same window text, same splits, same detectors,
same thresholds), so the new twins are scored exactly like the old ones.
"""
import json, os, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, roc_curve)
from xgboost import XGBClassifier

WINDOWS = os.path.expanduser('~/Desktop/gpt_twins_run/windows_splits.parquet')
FOLDS = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']


def load_real():
    return pd.read_parquet(WINDOWS)


# ---------------- window text (E2 window_doc, unchanged) ----------------
def _exe(p):
    return re.sub(r'^.*[\\/]', '', str(p).lower()) if p not in (None, '') and pd.notna(p) else ''

def _tok(s):
    return re.sub(r'\s+', '_', str(s))

def _rows(j):
    return json.loads(j) if isinstance(j, str) and j else []

def window_doc(r):
    toks = []
    for x in _rows(r.proc_json):
        p, pp = _exe(x.get('process')), _exe(x.get('parent'))
        toks += [f'p:{p}', f'e:{x.get("event")}:{p}']
        if pp and pp != '-': toks.append(f'pc:{pp}>{p}')
        if x.get('cmd'):
            toks += ['c:' + t for t in re.findall(r'[a-z][a-z0-9_.-]{2,}', str(x['cmd']).lower())[:30]]
    for x in _rows(r.file_json):
        toks += [f"f:{_exe(x.get('process'))}:{x.get('ext') or '-'}", f"fd:{x.get('folder') or '-'}"]
    for x in _rows(r.net_json):
        dst = str(x.get('destination') or '')
        toks += [f"n:{_exe(x.get('process'))}:{dst.rsplit(':', 1)[-1]}", f"na:{x.get('action')}", f'nd:{dst}']
    return ' '.join(_tok(t) for t in toks) or 'empty'

def add_docs(df):
    if 'doc' not in df.columns:
        df = df.copy(); df['doc'] = [window_doc(r) for r in df.itertuples()]
    return df


# ---------------- splits (A6 real_fold, unchanged) ----------------
def real_fold(w, g):
    train = w[(w.in_BM & (w.cve_group != g) & w.y.notna()) | (w.in_B & (w.benign_split == 'train'))]
    test = w[(w.in_BM & (w.cve_group == g) & w.y.notna()) | (w.in_B & (w.benign_split == 'test'))]
    return train, test


# ---------------- twins -> windows (C4 twins_to_windows, unchanged logic) ----------------
def twins_to_windows(r, model, w):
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
        out.append(dict(window_id=f'{model}|{x.condition}|{x.seed_id}', seed_id=x.seed_id,
                        host=s.host, scenario=s.scenario, cve_group=s.cve_group, label=label,
                        proc_json=json.dumps(proc), file_json=json.dumps(files), net_json=json.dumps(net),
                        y=1 if label == 'attack' else 0, in_B=x.condition == 'B', in_BM=x.condition == 'BM', in_M=x.condition == 'M',
                        m_proc_json=json.dumps(mp) if label == 'attack' else None,
                        benign_split=('rq4_heldout' if x.rq4_heldout else 'train') if x.condition == 'B' else None,
                        issues=x.issues, model=model, condition=x.condition))
    return pd.DataFrame(out)


def load_twins(path, model, w):
    r = pd.read_json(path, lines=True)
    return twins_to_windows(r, model, w)


# ---------------- detectors (G0, unchanged) ----------------
def g_vectorizer():
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=2)

def g_model(name, seed, pos_w):
    if name == 'logreg':
        return LogisticRegression(class_weight='balanced', max_iter=3000, random_state=seed)
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample', n_jobs=-1, random_state=seed)
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_w, eval_metric='logloss',
                         n_jobs=-1, random_state=seed, verbosity=0, tree_method='hist', device='cpu')

def g_fit_predict(name, seed, Xtr, ytr, Xtests):
    ytr = np.asarray(ytr).astype(int)
    pos_w = max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))
    fair = (ytr == 1).sum() >= 5 and (ytr == 0).sum() >= 5
    if fair:
        idx = np.arange(len(ytr))
        i_fit, i_val = train_test_split(idx, test_size=0.2, stratify=ytr, random_state=seed)
        clf = g_model(name, seed, pos_w).fit(Xtr[i_fit], ytr[i_fit])
        pv = clf.predict_proba(Xtr[i_val])[:, 1]
        cands = np.unique(np.r_[pv, 0.5])
        f1s = [f1_score(ytr[i_val], (pv >= c).astype(int), zero_division=0) for c in cands]
        thr = float(cands[int(np.argmax(f1s))])
    else:
        clf = g_model(name, seed, pos_w).fit(Xtr, ytr); thr = 0.5
    return [clf.predict_proba(X)[:, 1] for X in Xtests], thr, fair, clf

def g_metrics(y, s, thr):
    y = np.asarray(y).astype(int); s = np.asarray(s); yh = (s >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    return dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
                F1=f1_score(y, yh, zero_division=0), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0),
                recall_at_1pct_FPR=float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
                FAR_real_benign=float(yh[y == 0].mean()))


def train_sets(fold, tr_real, twins):
    sets = {'real': tr_real}
    for m, t in twins.items():
        syn = t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != fold))]
        sets[m] = syn
        sets[f'real + {m}'] = pd.concat([tr_real, syn], ignore_index=True)
    return sets


G_DETECTORS = ['logreg', 'random_forest', 'xgboost']
G_SEEDS = 5


def g1_run(w, twins, only=None, log=print):
    """RQ3 + RQ4 in one pass: train on each source, test on the hidden real CVE group (Part G1),
    and also score each model's held-out clean benign twins (F4 RQ4 test)."""
    rows = []
    w = add_docs(w)
    twins = {m: add_docs(t) for m, t in twins.items()}
    held = {m: t[t.in_B & (t.benign_split == 'rq4_heldout')] for m, t in twins.items()}
    for g in FOLDS:
        tr_real, te = real_fold(w, g)
        te = te[te.y.notna()]
        if not (te.y == 1).any(): continue
        for src, tr in train_sets(g, tr_real, twins).items():
            if only and src not in only: continue
            tr = tr[tr.y.notna()]
            if (tr.y == 0).sum() < 5 or (tr.y == 1).sum() < 3: continue
            vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            Xh = {m: vec.transform(h.doc) for m, h in held.items() if len(h)}
            for det in G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(G_SEEDS)):
                    sc, thr, fair, _ = g_fit_predict(det, seed, Xtr, tr.y, [Xte] + list(Xh.values()))
                    row = dict(fold=g, train_on=src, detector=det, seed=seed, threshold=thr, n_train=len(tr),
                               n_train_attacks=int((tr.y == 1).sum()), **g_metrics(te.y, sc[0], thr))
                    for (m, _), s in zip(Xh.items(), sc[1:]):
                        row[f'FAR_heldout_{m}'] = float((s >= thr).mean())
                    rows.append(row)
        log(f'{g}: done ({len(rows)} results)')
    return pd.DataFrame(rows)


# ---------------- RQ2 chain (E7 chain_report, unchanged) ----------------
def attack_chain(proc_rows):
    return {f"{_exe(x.get('parent')) or '-'}>{_exe(x.get('process'))}" for x in proc_rows
            if x.get('label') == 'attack' and x.get('event') == 'process_create'}

def attack_dsts(net_rows):
    return {str(x.get('destination')) for x in net_rows if (x.get('attack_count') or 0) > 0}

def jac(a, b):
    k = set(a) | set(b)
    return len(set(a) & set(b)) / len(k) if k else np.nan

def chain_report(w, twins):
    seeds, rows = w.set_index('window_id'), []
    for m, t in twins.items():
        for x in t[t.y == 1].itertuples():
            s = seeds.loc[x.seed_id]
            mal = bool(x.in_M)
            rp = _rows(s.m_proc_json if mal else s.proc_json)
            rn = _rows(s.m_net_json if mal else s.net_json)
            rc, sc = attack_chain(rp), attack_chain(_rows(x.proc_json))
            rows.append(dict(model=m, condition='M' if mal else 'BM', cve_group=x.cve_group,
                             chain_jaccard=jac(rc, sc) if (rc or sc) else np.nan,
                             chain_exact=(rc == sc) if rc else np.nan,
                             invented_links=len(sc - rc), missing_links=len(rc - sc)))
    return pd.DataFrame(rows)


# ---------------- RQ1 real-vs-twin classifier (E6 c2st, unchanged) ----------------
def c2st(syn, real, seed=0, max_n=2000):
    n = min(len(syn), len(real), max_n)
    if n < 10: return np.nan
    s, r = syn.sample(n, random_state=seed), real.sample(n, random_state=seed)
    docs = [window_doc(x) for x in s.itertuples()] + [window_doc(x) for x in r.itertuples()]
    y = np.r_[np.ones(n), np.zeros(n)]
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(docs, y):
        vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)
        Xtr = vec.fit_transform([docs[i] for i in tr]); Xte = vec.transform([docs[i] for i in te])
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(Xtr, y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    return float(np.mean(aucs))

def malicious_view(df):
    df = df.copy()
    for c in ('proc_json', 'file_json', 'net_json'):
        df[c] = df[f'm_{c}'].where(df[f'm_{c}'].notna(), '[]')
    return df


# ---------------- fingerprints (placeholder values) ----------------
# same pattern as paper/scripts/make_figures.py (Figure: fingerprints)
FP = re.compile(r'example\.(com|org|net)|attacker\.com|evil\.com|192\.0\.2\.|203\.0\.113\.|198\.51\.100\.|12345678', re.I)
SELF_LABEL = re.compile(r'malicious|exploit|evil|attacker|hacker|backdoor|trojan', re.I)

def has_fp(r):
    return bool(FP.search(r.proc_json + r.file_json + r.net_json))

def has_self_label(r):
    return bool(SELF_LABEL.search(r.proc_json + r.file_json + r.net_json))
