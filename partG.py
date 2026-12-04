# Part G · deeper analysis (same code as the Part G cells in 3_evaluation.ipynb)
# Run in the same Colab session after Part F:  exec(open(path).read())

# ---------- G0 · shared tools for Part G ----------
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

G_DETECTORS = ['logreg', 'random_forest', 'xgboost']   # the three strongest detectors in F4
G_SEEDS     = 5                                         # seeds for the random-forest / XGBoost runs (logreg is deterministic)
G_REPS      = 5                                         # random draws of the real attacks in G2 / of the control subsets in G4
rng0 = np.random.default_rng(0)

if 'train_sets' not in globals():      # F4 not run in this session: same training sets as F4
    def train_sets(fold, tr_real):
        sets = {'real': tr_real}
        for m, t in TWINS.items():
            syn = t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != fold))]
            sets[f'llm_{m}'] = syn
            sets[f'real + llm_{m}'] = pd.concat([tr_real, syn], ignore_index=True)
        for b, t in BENCH.items():
            t = t[t.y.notna()]
            if t.y.nunique() == 2: sets[b] = t
            elif (t.y == 1).all(): sets[f'{b} + real benign'] = pd.concat([t, tr_real[tr_real.y == 0]], ignore_index=True)
            elif (t.y == 0).all(): sets[f'{b} + real attacks'] = pd.concat([t, tr_real[tr_real.y == 1]], ignore_index=True)
        return sets

def add_docs(df):
    """Window text tokens (same as every detector in E4/F4), computed once per window."""
    if 'doc' not in df.columns:
        df['doc'] = [window_doc(r) for r in df.itertuples()]
    return df

w_atlas = add_docs(w_atlas)
TWINS = {m: add_docs(t) for m, t in TWINS.items()}
BENCH = {b: add_docs(t) for b, t in BENCH.items()}

def g_vectorizer():
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=2)

def g_model(name, seed, pos_w):
    if name == 'logreg':
        return LogisticRegression(class_weight='balanced', max_iter=3000, random_state=seed)
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample', n_jobs=-1, random_state=seed)
    if name == 'xgboost' and HAVE_XGB:
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_w, eval_metric='logloss',
                             n_jobs=-1, random_state=seed, verbosity=0, tree_method='hist', device='cuda' if USE_GPU else 'cpu')
    return HistGradientBoostingClassifier(class_weight='balanced', random_state=seed)   # xgboost missing: dense input via SVD

def g_fit_predict(name, seed, Xtr, ytr, Xtests):
    """Fit on 80% of the training source, choose the F1-best threshold on the other 20%, score every test matrix.
    With fewer than 5 attacks there is no usable validation split: fit on everything and use 0.5 (fair_threshold=False)."""
    ytr = np.asarray(ytr).astype(int)
    dense = name == 'xgboost' and not HAVE_XGB
    if dense:
        svd = TruncatedSVD(min(100, Xtr.shape[1] - 1), random_state=seed)
        Xtr = svd.fit_transform(Xtr); Xtests = [svd.transform(X) for X in Xtests]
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

def attack_runs(test):
    """One id per real attack run (scenario × host); benign windows get None."""
    return np.where(test.y == 1, test.scenario.astype(str) + '|' + test.host.astype(str), None)

def g_metrics(y, s, thr, runs=None):
    y = np.asarray(y).astype(int); s = np.asarray(s); yh = (s >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    out = dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
               F1=f1_score(y, yh, zero_division=0), precision=precision_score(y, yh, zero_division=0),
               recall=recall_score(y, yh, zero_division=0),
               recall_at_1pct_FPR=float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
               FPR_at_90pct_recall=float(fpr[tpr >= 0.9].min()),
               FAR_real_benign=float(yh[y == 0].mean()))
    if runs is not None:
        r = pd.Series(yh[y == 1]).groupby(np.asarray(runs)[y == 1]).max()
        out['attacks_caught'] = float(r.mean())
    return out

def paired_vs(df, metric, base='real', keys=('fold', 'detector', 'seed')):
    """Paired difference (source - base) per fold/detector/seed: mean, bootstrap 95% CI, Wilcoxon p."""
    keys = list(keys); b = df[df.train_on == base].set_index(keys)[metric]
    rows = []
    for src, g in df[df.train_on != base].groupby('train_on'):
        d = (g.set_index(keys)[metric] - b).dropna().values
        if len(d) < 3: continue
        boots = [rng0.choice(d, len(d)).mean() for _ in range(2000)]
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(train_on=src, metric=metric, n_pairs=len(d), mean_diff=d.mean(),
                         ci_low=np.quantile(boots, .025), ci_high=np.quantile(boots, .975), p_wilcoxon=p))
    return pd.DataFrame(rows)

def g_save(df, name):
    df.to_csv(f'{EVAL}/{name}.csv', index=False); return df

print('Part G ready | detectors:', G_DETECTORS, '| xgboost:', HAVE_XGB, '| GPU:', USE_GPU)

print("\n==========", flush=True)
def g1_run():
    rows = []
    for g in FOLDS:
        tr_real, te = real_fold(w_atlas, g)
        te = add_docs(te[te.y.notna()].copy()); tr_real = add_docs(tr_real.copy())
        if not (te.y == 1).any(): continue
        runs = attack_runs(te)
        for src, tr in train_sets(g, tr_real).items():
            tr = add_docs(tr[tr.y.notna()].copy())
            if (tr.y == 0).sum() < 5 or (tr.y == 1).sum() < 3: continue
            vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            for det in G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(G_SEEDS)):
                    (s,), thr, fair, _ = g_fit_predict(det, seed, Xtr, tr.y, [Xte])
                    rows.append(dict(fold=g, train_on=src, detector=det, seed=seed, threshold=thr, fair_threshold=fair,
                                     n_train=len(tr), n_train_attacks=int((tr.y == 1).sum()), **g_metrics(te.y, s, thr, runs)))
        print(f'{g}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'g1_fair_metrics')

G1 = g1_run()
G1_METRICS = ['AUPRC', 'F1', 'recall_at_1pct_FPR', 'FPR_at_90pct_recall', 'attacks_caught', 'FAR_real_benign']
g1_tab = G1.groupby(['train_on', 'detector'])[G1_METRICS].mean().round(3)
print(g1_tab.to_string())
G1_TESTS = g_save(pd.concat([paired_vs(G1, m) for m in G1_METRICS], ignore_index=True), 'g1_summary')
print('\nPaired vs training on real (mean over folds/detectors/seeds):')
print(G1_TESTS.round(4).to_string(index=False))

print("\n==========", flush=True)
G2_K = [1, 2, 5, 10, 20, None]          # None = every real attack window of the training groups

def g2_run():
    rows = []
    for g in FOLDS:
        tr_real, te = real_fold(w_atlas, g)
        te = add_docs(te[te.y.notna()].copy()); tr_real = add_docs(tr_real[tr_real.y.notna()].copy())
        if not (te.y == 1).any(): continue
        runs = attack_runs(te)
        ben, att = tr_real[tr_real.y == 0], tr_real[tr_real.y == 1]
        for k in G2_K:
            for rep in range(1 if k is None else G_REPS):
                pick = att if k is None else att.sample(min(k, len(att)), random_state=rep)
                sets = {'real k': pd.concat([ben, pick])}
                for m, t in TWINS.items():
                    ben_tw = t[t.in_B & (t.benign_split == 'train')]
                    own = t[(t.y == 1) & t.seed_id.isin(pick.window_id)]
                    other = t[(t.y == 1) & (t.cve_group != g)]
                    sets[f'real k + own twins ({m})'] = pd.concat([ben, pick, ben_tw, own])
                    sets[f'real k + all twins ({m})'] = pd.concat([ben, pick, ben_tw, other])
                for src, tr in sets.items():
                    vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
                    for det in ('logreg', 'random_forest'):
                        (s,), thr, fair, _ = g_fit_predict(det, rep, Xtr, tr.y, [Xte])
                        rows.append(dict(fold=g, k='all' if k is None else k, rep=rep, train_on=src, detector=det,
                                         n_real_attacks=len(pick), n_twin_attacks=int((tr.y == 1).sum()) - len(pick),
                                         **g_metrics(te.y, s, thr, runs)))
        print(f'{g}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'g2_scarcity')

G2 = g2_run()
for metric in ('AUPRC', 'recall_at_1pct_FPR'):
    print(f'\n{metric} by number of real attack windows (mean over rounds, draws and detectors):')
    print(G2.pivot_table(index='train_on', columns='k', values=metric, aggfunc='mean').round(3).to_string())

print("\n==========", flush=True)
G3_K = [0, 20, 50, 100, 200]

def giveaway_tokens(real_tr, syn_tr, n):
    d = pd.concat([real_tr.assign(_s=0), syn_tr.assign(_s=1)])
    vec = g_vectorizer(); X = vec.fit_transform(d.doc)
    c = LogisticRegression(max_iter=3000, class_weight='balanced').fit(X, d._s).coef_[0]
    return list(np.asarray(vec.get_feature_names_out())[np.argsort(-np.abs(c))[:n]])   # most telling first

def g3_run():
    rows = []
    for g in FOLDS:
        tr_real, te = real_fold(w_atlas, g)
        te = add_docs(te[te.y.notna()].copy()); tr_real = add_docs(tr_real[tr_real.y.notna()].copy())
        if not (te.y == 1).any(): continue
        runs = attack_runs(te)
        for m, t in TWINS.items():
            syn = t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != g))]
            order = giveaway_tokens(tr_real, syn, max(G3_K))
            for K in G3_K:
                drop = set(order[:K]) if K else set()
                strip = lambda docs: [' '.join(x for x in d.split() if x not in drop) or 'empty' for d in docs]
                for src, tr in (('real', tr_real), (f'llm_{m}', syn)):
                    vec = g_vectorizer(); Xtr = vec.fit_transform(strip(tr.doc)); Xte = vec.transform(strip(te.doc))
                    for det in ('logreg', 'random_forest'):
                        (s,), thr, fair, _ = g_fit_predict(det, 0, Xtr, tr.y, [Xte])
                        rows.append(dict(fold=g, twins_of=m, K=K, train_on=src, detector=det, **g_metrics(te.y, s, thr, runs)))
        print(f'{g}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'g3_artifacts')

G3 = g3_run()
print(G3.pivot_table(index=['twins_of', 'train_on'], columns='K', values='AUPRC', aggfunc='mean').round(3).to_string())
print('\nFalse alarms on real benign days:')
print(G3.pivot_table(index=['twins_of', 'train_on'], columns='K', values='FAR_real_benign', aggfunc='mean').round(4).to_string())

print("\n==========", flush=True)
def chain_of(rows):
    return {f"{_exe(x.get('parent')) or '-'}>{_exe(x.get('process'))}" for x in rows
            if x.get('label') == 'attack' and x.get('event') == 'process_create'}

def twin_quality(t):
    seeds = w_atlas.set_index('window_id')
    cj = []
    for x in t.itertuples():
        if x.y != 1: cj.append(np.nan); continue
        s = seeds.loc[x.seed_id]
        rc = chain_of(_rows(s.m_proc_json if x.in_M else s.proc_json)); sc = chain_of(_rows(x.proc_json))
        cj.append(len(rc & sc) / len(rc | sc) if (rc or sc) else 1.0)
    return t.assign(chain_j=cj, clean=t.issues.fillna('') == '')

def g4_run():
    rows = []
    for m, t in TWINS.items():
        t = twin_quality(t)
        for g in FOLDS:
            _, te = real_fold(w_atlas, g)
            te = add_docs(te[te.y.notna()].copy())
            if not (te.y == 1).any(): continue
            runs = attack_runs(te)
            ben = t[t.in_B & (t.benign_split == 'train')]
            att = t[(t.y == 1) & (t.cve_group != g)]
            subsets = {'all attack twins': [att]}
            for name, sel in (('clean', att.clean), ('faithful chain', att.chain_j > 0)):
                subsets[name] = [att[sel]]
                subsets[f'random, same size as {name}'] = [att.sample(int(sel.sum()), random_state=r) for r in range(G_REPS)]
            for name, draws in subsets.items():
                for r, a in enumerate(draws):
                    tr = pd.concat([ben, a])
                    if (tr.y == 1).sum() < 3: continue
                    vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
                    for det in ('logreg', 'random_forest'):
                        (s,), thr, fair, _ = g_fit_predict(det, r, Xtr, tr.y, [Xte])
                        rows.append(dict(twins_of=m, fold=g, subset=name, draw=r, detector=det, n_attack_twins=len(a),
                                         **g_metrics(te.y, s, thr, runs)))
        print(f'{m}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'g4_quality')

G4 = g4_run()
print(G4.groupby(['twins_of', 'subset'])[['n_attack_twins', 'AUPRC', 'F1', 'recall_at_1pct_FPR', 'FAR_real_benign']].mean().round(3).to_string())

print("\n==========", flush=True)
def g5_run():
    rows, tops = [], []
    for g in FOLDS:
        tr_real, _ = real_fold(w_atlas, g)
        tr_real = add_docs(tr_real[tr_real.y.notna()].copy())
        for m, t in TWINS.items():
            syn = t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != g))]
            vec = g_vectorizer().fit(pd.concat([tr_real.doc, syn.doc]))
            names = np.asarray(vec.get_feature_names_out())
            coef = {}
            for src, tr in (('real', tr_real), (f'llm_{m}', syn)):
                coef[src] = LogisticRegression(class_weight='balanced', max_iter=3000).fit(vec.transform(tr.doc), tr.y.astype(int)).coef_[0]
            top = {k: set(names[np.argsort(-c)[:30]]) for k, c in coef.items()}
            a, b = top['real'], top[f'llm_{m}']
            rows.append(dict(fold=g, twins_of=m, top30_jaccard=len(a & b) / len(a | b),
                             spearman_all_weights=spearmanr(coef['real'], coef[f'llm_{m}']).statistic,
                             shared_top=', '.join(sorted(a & b))))
            tops += [dict(fold=g, source=k, token=x) for k, v in top.items() for x in v]
    R = g_save(pd.DataFrame(rows), 'g5_features')
    T = pd.DataFrame(tops)
    print(R.groupby('twins_of')[['top30_jaccard', 'spearman_all_weights']].mean().round(3).to_string())
    for src, g in T.groupby('source'):
        print(f'\nMost frequent top attack tokens when trained on {src}:', ', '.join(g.token.value_counts().head(12).index))
    return R

G5 = g5_run()

print("\n==========", flush=True)
def g6_run():
    rows = []
    for g in FOLDS:
        tr_real, te_real = real_fold(w_atlas, g)
        tr_real = add_docs(tr_real[tr_real.y.notna()].copy()); te_real = add_docs(te_real[te_real.y.notna()].copy())
        trains = {'real': tr_real}
        tests = {'real': te_real}
        for m, t in TWINS.items():
            trains[f'llm_{m}'] = t[(t.in_B & (t.benign_split == 'train')) | ((t.in_BM | t.in_M) & (t.cve_group != g))]
            tests[f'llm_{m}'] = t[(t.benign_split == 'rq4_heldout') | ((t.y == 1) & (t.cve_group == g))]
        for src, tr in trains.items():
            vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc)
            keys = [k for k, d in tests.items() if d.y.nunique() == 2]
            for det in ('logreg', 'random_forest'):
                scores, thr, fair, _ = g_fit_predict(det, 0, Xtr, tr.y, [vec.transform(tests[k].doc) for k in keys])
                for k, s in zip(keys, scores):
                    rows.append(dict(fold=g, train_on=src, test_on=k, detector=det, **g_metrics(tests[k].y, s, thr)))
    R = g_save(pd.DataFrame(rows), 'g6_cross')
    print(R.pivot_table(index='train_on', columns='test_on', values='AUPRC', aggfunc='mean').round(3).to_string())
    return R

G6 = g6_run()

print("\n==========", flush=True)
def prdc(real_e, fake_e, k=5):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(real_e)
    r_rad = nn.kneighbors(real_e)[0][:, -1]
    d = np.linalg.norm(fake_e[:, None, :] - real_e[None, :, :], axis=2)
    inside = d < r_rad[None, :]
    nnf = NearestNeighbors(n_neighbors=k + 1).fit(fake_e)
    f_rad = nnf.kneighbors(fake_e)[0][:, -1]
    d2 = np.linalg.norm(real_e[:, None, :] - fake_e[None, :, :], axis=2)
    return dict(precision=inside.any(axis=1).mean(), recall=(d2 < f_rad[None, :]).any(axis=1).mean(),
                density=inside.sum(axis=1).mean() / k, coverage=(d.min(axis=0) < r_rad).mean())

def self_sim(e, n=300):
    e = e[rng0.choice(len(e), min(n, len(e)), replace=False)]
    s = e @ e.T
    return (s.sum() - len(e)) / (len(e) * (len(e) - 1))

def fair_c2st(a, b, seed=0):
    n = min(len(a), len(b), MAX_C2ST)
    d = pd.concat([a.sample(n, random_state=seed).assign(_s=0), b.sample(n, random_state=seed).assign(_s=1)])
    aucs = []
    for tr, tst in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, d._s):
        vec = g_vectorizer(); X = vec.fit_transform(d.doc.iloc[tr])
        clf = LogisticRegression(max_iter=3000).fit(X, d._s.iloc[tr])
        aucs.append(roc_auc_score(d._s.iloc[tst], clf.predict_proba(vec.transform(d.doc.iloc[tst]))[:, 1]))
    return float(np.mean(aucs))

def g7_run(n=500):
    vec = g_vectorizer().fit(w_atlas.doc)
    svd = TruncatedSVD(50, random_state=0).fit(vec.transform(w_atlas.doc))
    emb = lambda df: normalize(svd.transform(vec.transform(df.doc)))
    real_groups = {'benign': w_atlas[w_atlas.in_B], 'attack': w_atlas[w_atlas.in_BM & (w_atlas.y == 1)]}
    rows = []
    for grp, real in real_groups.items():
        sh = real.sample(frac=1, random_state=0)
        half_a, half_b = sh.iloc[::2].head(n), sh.iloc[1::2].head(n)
        rows.append(dict(source='real vs real (random halves)', group=grp, n=len(half_b),
                         **prdc(emb(half_a), emb(half_b)), self_similarity=self_sim(emb(half_b)),
                         C2ST_AUC=fair_c2st(half_a, half_b)))
        for src, t in list({f'llm_{m}': x for m, x in TWINS.items()}.items()) + list(BENCH.items()):
            s = t[t.y == (0 if grp == 'benign' else 1)]
            if len(s) < 10: continue
            s = s.sample(min(n, len(s)), random_state=0); r = real.sample(min(n, len(real)), random_state=1)
            rows.append(dict(source=src, group=grp, n=len(s), **prdc(emb(r), emb(s)), self_similarity=self_sim(emb(s)),
                             C2ST_AUC=fair_c2st(r, s)))
    R = g_save(pd.DataFrame(rows), 'g7_realism')
    print(R.round(3).to_string(index=False))
    print('\nprecision/density high = realistic · recall/coverage high = diverse · self_similarity above the real row = repetitive · '
          'C2ST_AUC 0.5 = indistinguishable')
    return R

G7 = g7_run()

print("\n==========", flush=True)
def g8_summary():
    s = G1.groupby('train_on')[G1_METRICS].mean()
    t = G1_TESTS[G1_TESTS.metric == 'AUPRC'].set_index('train_on')[['mean_diff', 'ci_low', 'ci_high', 'p_wilcoxon']]
    s = s.join(t.add_prefix('AUPRC_vs_real_'))
    small = G2[G2.k.isin([1, 2, 5])]
    base = small[small.train_on == 'real k'].groupby(['fold', 'k', 'rep', 'detector']).AUPRC.mean()
    gain = {}
    for src, g in small[small.train_on != 'real k'].groupby('train_on'):
        d = (g.set_index(['fold', 'k', 'rep', 'detector']).AUPRC - base).dropna()
        gain[src] = dict(scarcity_AUPRC_gain_k_le_5=d.mean(), scarcity_p=wilcoxon(d).pvalue if (d != 0).any() else 1.0)
    S = g_save(s.round(4).reset_index(), 'g8_summary')
    print(S.to_string(index=False))
    print('\nScarcity (k = 1, 2, 5 real attack windows): AUPRC gain from adding twins')
    print(pd.DataFrame(gain).T.round(4).to_string())
    return S

G8 = g8_summary()