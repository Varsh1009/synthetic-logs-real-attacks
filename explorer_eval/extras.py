# Extra analyses run after 3_evaluation.ipynb (same namespace: uses w_atlas, TWINS, real_fold, train_sets, G1, G4, CHAIN ...)
#  X1 false alarms by timing · X2 grouped validation + G1 rerun · X3 scarcity with baselines
#  X4 Holm correction, quality-filter tests, RQ4 tests · X5 cost table
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import kruskal, chi2_contingency
try:
    from statsmodels.stats.multitest import multipletests
except ImportError:                      # Holm by hand if statsmodels is missing
    def multipletests(p, method='holm'):
        p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
        adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
        return None, adj


# ---------- X1 · Where do false alarms on real benign windows come from? ----------
def when_label(df):
    wid = df.window_id.astype(str).str.split('_')
    day = wid.str[-2]; hhmm = wid.str[-1].astype(int)
    key = df.scenario.astype(str) + '|' + df.host.astype(str) + '|' + day
    first_attack = pd.Series(hhmm.values, index=key.values)[df.y.values == 1].groupby(level=0).min()
    fa = key.map(first_attack)
    lab = np.where(fa.isna(), 'benign-only day',
          np.where(hhmm.values < fa.values, 'attack day, BEFORE attack', 'attack day, AFTER attack'))
    return pd.Series(lab, index=df.index)

rows = []
for g in FOLDS:
    tr_real, te = real_fold(w_atlas, g)
    te = add_docs(te[te.y.notna()].copy()); tr_real = add_docs(tr_real.copy())
    if not (te.y == 1).any(): continue
    te['when'] = when_label(te)
    sets = train_sets(g, tr_real)
    for src in ['real'] + [f'llm_{m}' for m in TWINS]:
        tr = add_docs(sets[src][sets[src].y.notna()].copy())
        vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
        for det in ('logreg', 'random_forest'):
            (s,), thr, _, _ = g_fit_predict(det, 0, Xtr, tr.y, [Xte])
            flag = s >= thr
            for w_, idx in te[te.y == 0].groupby('when').groups.items():
                rows.append(dict(fold=g, train_on=src, detector=det, when=w_, n=len(idx),
                                 false_alarm_rate=flag[te.index.get_indexer(idx)].mean()))
FA = g_save(pd.DataFrame(rows), 'x1_false_alarms_by_timing')
print('\nX1 · False alarms by timing:')
print(FA.groupby(['train_on', 'when']).agg(n=('n', 'mean'), false_alarm_rate=('false_alarm_rate', 'mean')).round(3).to_string())


# ---------- X2 · Grouped validation split + rerun G1 ----------
def val_groups(df):
    """Group = host_scenario_day (one attack run, or one benign host-day). A twin goes with its seed's group."""
    wid = df['window_id'].astype(str) if 'window_id' in df.columns else pd.Series(np.arange(len(df)).astype(str), index=df.index)
    if 'seed_id' in df.columns:
        wid = df['seed_id'].astype(str).where(df['seed_id'].notna(), wid)
    return wid.str.rsplit('_', n=1).str[0].values

VAL_SPLIT_USED = Counter()
def g_fit_predict(name, seed, Xtr, ytr, Xtests, groups=None):
    """Fit on ~80%, pick the F1-best threshold on ~20%. With groups: grouped split; random split if a side lacks a class."""
    ytr = np.asarray(ytr).astype(int)
    if name == 'xgboost' and not HAVE_XGB:
        svd = TruncatedSVD(min(100, Xtr.shape[1] - 1), random_state=seed)
        Xtr = svd.fit_transform(Xtr); Xtests = [svd.transform(X) for X in Xtests]
    pos_w = max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))
    fair = (ytr == 1).sum() >= 5 and (ytr == 0).sum() >= 5
    i_fit = i_val = None
    if fair and groups is not None:
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr, groups):
            if ytr[b].sum() >= 1 and (ytr[b] == 0).sum() >= 1 and ytr[a].sum() >= 2:
                i_fit, i_val = a, b; VAL_SPLIT_USED['grouped'] += 1; break
    if fair and i_fit is None:
        i_fit, i_val = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
        VAL_SPLIT_USED['random (fallback)'] += 1
    if fair:
        clf = g_model(name, seed, pos_w).fit(Xtr[i_fit], ytr[i_fit])
        pv = clf.predict_proba(Xtr[i_val])[:, 1]
        cands = np.unique(np.r_[pv, 0.5])
        thr = float(cands[int(np.argmax([f1_score(ytr[i_val], (pv >= c).astype(int), zero_division=0) for c in cands]))])
    else:
        clf = g_model(name, seed, pos_w).fit(Xtr, ytr); thr = 0.5; VAL_SPLIT_USED['no validation (too few attacks)'] += 1
    return [clf.predict_proba(X)[:, 1] for X in Xtests], thr, fair, clf

def g1g_run():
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
            grp = val_groups(tr)
            for det in G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(G_SEEDS)):
                    (s,), thr, fair, _ = g_fit_predict(det, seed, Xtr, tr.y, [Xte], groups=grp)
                    rows.append(dict(fold=g, train_on=src, detector=det, seed=seed, threshold=thr, fair_threshold=fair,
                                     n_train=len(tr), n_train_attacks=int((tr.y == 1).sum()), **g_metrics(te.y, s, thr, runs)))
        print(f'X2 {g}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'x2_g1_fair_metrics_grouped')

G1g = g1g_run()
G1g_TESTS = g_save(pd.concat([paired_vs(G1g, m) for m in G1_METRICS], ignore_index=True), 'x2_g1_summary_grouped')
print('\nX2 · Validation split used:', dict(VAL_SPLIT_USED))
cols = ['AUPRC', 'F1', 'recall_at_1pct_FPR', 'FAR_real_benign']
print(pd.concat({'random val (old)': G1.groupby('train_on')[cols].mean(),
                 'grouped val (new)': G1g.groupby('train_on')[cols].mean()}, axis=1).round(3).to_string())
print('\nX2 · AUPRC per fold (grouped):'); print(G1g.groupby(['train_on', 'fold']).AUPRC.mean().unstack().round(3).to_string())


# ---------- X3 · Scarcity with baselines ----------
G2_K2, N_COPY = [1, 2, 5, 10], 110      # 110 = about the number of attack twins added per fold

def dropout_copies(pick, n, rng, p=0.3):
    c = pick.sample(n, replace=True, random_state=int(rng.integers(1_000_000_000))).copy()
    c['doc'] = [' '.join(t for t in d.split() if rng.random() > p) or d for d in c.doc]
    return c

def g2b_run():
    rows = []
    for g in FOLDS:
        tr_real, te = real_fold(w_atlas, g)
        te = add_docs(te[te.y.notna()].copy()); tr_real = add_docs(tr_real[tr_real.y.notna()].copy())
        if not (te.y == 1).any(): continue
        runs = attack_runs(te)
        ben, att = tr_real[tr_real.y == 0], tr_real[tr_real.y == 1]
        for k in G2_K2:
            for rep in range(G_REPS):
                rng = np.random.default_rng(1000 * rep + k)
                pick = att.sample(min(k, len(att)), random_state=rep)
                sets = {'real k': pd.concat([ben, pick]),
                        'real k + copies (oversample)': pd.concat([ben, pick, pick.sample(N_COPY, replace=True, random_state=rep)]),
                        'real k + noisy copies (token dropout)': pd.concat([ben, pick, dropout_copies(pick, N_COPY, rng)])}
                for m, t in TWINS.items():
                    ben_tw = t[t.in_B & (t.benign_split == 'train')]
                    sets[f'real k + benign twins only ({m})'] = pd.concat([ben, pick, ben_tw])
                    sets[f'real k + own twins ({m})'] = pd.concat([ben, pick, ben_tw, t[(t.y == 1) & t.seed_id.isin(pick.window_id)]])
                    sets[f'real k + all twins ({m})'] = pd.concat([ben, pick, ben_tw, t[(t.y == 1) & (t.cve_group != g)]])
                for src, tr in sets.items():
                    vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
                    grp = val_groups(tr)
                    for det in ('logreg', 'random_forest'):
                        (s,), thr, fair, _ = g_fit_predict(det, rep, Xtr, tr.y, [Xte], groups=grp)
                        rows.append(dict(fold=g, k=k, rep=rep, train_on=src, detector=det, **g_metrics(te.y, s, thr, runs)))
        print(f'X3 {g}: done ({len(rows)} results)', flush=True)
    return g_save(pd.DataFrame(rows), 'x3_scarcity_baselines')

G2b = g2b_run()
for metric in ('AUPRC', 'recall_at_1pct_FPR', 'FAR_real_benign'):
    print(f'\nX3 · {metric} by number of real attack windows k:')
    print(G2b.pivot_table(index='train_on', columns='k', values=metric, aggfunc='mean').round(3).to_string())

def paired_gain(df, base, ks=(1, 2, 5)):
    d0 = df[df.k.isin(ks)]; keys = ['fold', 'k', 'rep', 'detector']
    b = d0[d0.train_on == base].set_index(keys).AUPRC; out = []
    for src, g in d0[d0.train_on != base].groupby('train_on'):
        d = (g.set_index(keys).AUPRC - b).dropna().values
        boots = [rng0.choice(d, len(d)).mean() for _ in range(2000)]
        out.append(dict(train_on=src, vs=base, mean_AUPRC_gain=d.mean(), ci_low=np.quantile(boots, .025),
                        ci_high=np.quantile(boots, .975), p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0, n_pairs=len(d)))
    return pd.DataFrame(out)

GAIN = pd.concat([paired_gain(G2b, 'real k'), paired_gain(G2b, 'real k + copies (oversample)'),
                  paired_gain(G2b, 'real k + noisy copies (token dropout)')])
GAIN['p_holm'] = multipletests(GAIN.p_wilcoxon, method='holm')[1]
g_save(GAIN, 'x3_scarcity_baseline_tests')
print('\nX3 · AUPRC gain at k <= 5 (paired):'); print(GAIN.round(4).to_string(index=False))


# ---------- X4 · Holm correction, quality-filter significance, RQ4 tests ----------
T = G1g_TESTS.copy(); T['p_holm'] = multipletests(T.p_wilcoxon, method='holm')[1]
g_save(T, 'x4_g1_tests_holm')
print('\nX4 · G1 paired tests with Holm correction (AUPRC):')
print(T[T.metric == 'AUPRC'][['train_on', 'mean_diff', 'ci_low', 'ci_high', 'p_wilcoxon', 'p_holm']].round(4).to_string(index=False))

rows = []
for m, g4 in G4.groupby('twins_of'):
    for name in ('faithful chain', 'clean'):
        a = g4[g4.subset == name].groupby(['fold', 'detector']).AUPRC.mean()
        r = g4[g4.subset == f'random, same size as {name}'].groupby(['fold', 'detector']).AUPRC.mean()
        d = (a - r).dropna().values
        rows.append(dict(twins_of=m, filter=name, mean_AUPRC_vs_random=d.mean(), n_pairs=len(d),
                         p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
Q = pd.DataFrame(rows); Q['p_holm'] = multipletests(Q.p_wilcoxon, method='holm')[1]
g_save(Q, 'x4_filter_tests'); print('\nX4 · Quality filter vs random subset of the same size:'); print(Q.round(4).to_string(index=False))

print('\nX4 · RQ4a chain match differs across CVE groups (Kruskal-Wallis, per model):')
for m, c in CHAIN.groupby('model'):
    grp = [x.chain_jaccard.dropna().values for _, x in c.groupby('cve_group') if x.chain_jaccard.notna().sum() > 1]
    print(f'  {m}: p = {kruskal(*grp).pvalue:.4f}')
print(f'X4 · RQ4b chain match differs across models: p = {kruskal(*[x.chain_jaccard.dropna().values for _, x in CHAIN.groupby("model")]).pvalue:.4f}')

err = []
for m in MODELS:
    r = pd.read_json(f'{D}/synthetic/{m.replace(":", "_")}/twins.jsonl', lines=True)
    for iss in r.issues.fillna(''):
        kinds = {s.split(':')[0].strip() for s in str(iss).split(';') if s.strip()} or {'no issue'}
        err += [dict(model=m, issue=k) for k in kinds]
err = pd.DataFrame(err); E = pd.crosstab(err.issue, err.model)
g_save(E.reset_index(), 'x4_rq4_error_profile')
print('\nX4 · RQ4c error profile (twins with each issue):'); print(E.to_string())
print(f'Error profiles differ across models (chi-square): p = {chi2_contingency(E.values)[1]:.4g}')


# ---------- X5 · Cost table ----------
PRICE_OUT_PER_M = 1.60   # USD per 1M output tokens for gpt-4.1-mini: check the OpenAI pricing page; exact bill = OpenAI usage dashboard
rows = []
for m in MODELS:
    r = pd.read_json(f'{D}/synthetic/{m.replace(":", "_")}/twins.jsonl', lines=True)
    tok = r.tokens_out.sum() if 'tokens_out' in r else np.nan
    rows.append(dict(model=m, twins=len(r), valid_json_pct=100 * r.valid_json.mean(),
                     first_try_pct=100 * (r.attempts == 1).mean(), mean_tries=r.attempts.mean(),
                     clean_pct=100 * (r.issues.fillna('') == '').mean(), sec_per_twin=r.seconds.mean(),
                     total_hours=r.seconds.sum() / 3600, output_tokens=tok,
                     where='OpenAI API' if m.startswith('gpt') else 'Explorer GPU (local Ollama)',
                     est_output_cost_usd=(tok / 1e6 * PRICE_OUT_PER_M) if m.startswith('gpt') else 0.0))
COST = g_save(pd.DataFrame(rows).round(3), 'x5_cost_table'); print('\nX5 · Cost table:'); print(COST.to_string(index=False))
