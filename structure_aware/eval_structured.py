"""Evaluate structure-aware GPT twins next to the original twins, with the paper's own code paths.

RQ1  real-vs-twin classifier (E6 c2st) on attack and benign twins vs their real seeds
RQ2  attack-chain overlap with the seed (E7) + the paper's original checker (C2 check) on the rendered rows
RQ3  Part G1: LR / RF / XGBoost, 6 leave-one-CVE-group-out rounds, test on real held-out windows
     + attack-day-only scoring of the same models
RQ4  false alarms on real benign test windows and on each model's held-out benign twins; placeholder rate

Usage:  python structure_aware/eval_structured.py [twins dir]     (default ~/Desktop/synthlogs_twins)
"""
import json, os, sys, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from common import _rows

TW = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/Desktop/synthlogs_twins')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'final_results', 'structure_aware')
os.makedirs(OUT, exist_ok=True)
w = load_real()

# ---- the paper's original checker (C2 cell of generate_gpt.py, unchanged) ----
src = open(os.path.expanduser('~/Desktop/finalproject_final/explorer_generation/generate_gpt.py')).read()
c2 = src.split('# ======================= C2 cell from finalproject.ipynb (unchanged) =======================')[1] \
        .split('# ======================= OpenAI model call')[0]
NS = {'w_atlas': w, 'CMD_MAX': 200, 'requests': None, 'pd': pd, 'np': np, 'json': json, 're': re, 'os': os}
exec(c2, NS)

def checker_issues(path, model):
    r = pd.read_json(path, lines=True)
    if 'accepted' in r: r = r[r.accepted]
    seeds = w.set_index('window_id'); rows = []
    for x in r[r.valid_json & r.output.notna()].itertuples():
        seed = seeds.loc[x.seed_id]
        iss = NS['check'](json.loads(x.output), x.condition, bool(x.has_attack), NS['short'](seed, x.condition == 'M'))
        rows.append(dict(model=model, n=1, clean=not iss, **{k: (k in iss) for k in
                    ['child starts before its parent', 'process stops before it starts', 'unmasked or odd user',
                     'bad network destination', 'time outside 0-120', 'times out of order', 'odd process paths',
                     'process row count off']}))
    return pd.DataFrame(rows)

MODELS = {
    'Mistral 7B': f'{TW}/mistral_7b/twins.jsonl',
    'Qwen 2.5 7B': f'{TW}/qwen2.5_7b/twins.jsonl',
    'GPT-4.1-mini': f'{TW}/gpt-4.1-mini/twins.jsonl',
    'GPT-4.1-mini + graph': f'{TW}/gpt-4.1-mini_graph/twins.jsonl',
}
raw = {m: pd.read_json(p, lines=True) for m, p in MODELS.items()}
acc = raw['GPT-4.1-mini + graph']
acc_ok = acc[acc.accepted]
print('graph twins: generated', len(acc), '| accepted', len(acc_ok), f'({len(acc_ok) / len(acc):.1%})',
      '| by condition', acc.groupby('condition').accepted.mean().round(3).to_dict())
print('repair rounds needed (accepted):', acc_ok.rounds.value_counts().sort_index().to_dict(),
      '| tokens in/out', int(acc.tokens_in.sum()), int(acc.tokens_out.sum()))
gen = dict(generated=len(acc), accepted=len(acc_ok), accept_rate=len(acc_ok) / len(acc),
           accept_by_condition=acc.groupby('condition').accepted.mean().to_dict(),
           rounds_accepted=acc_ok.rounds.value_counts().sort_index().to_dict(),
           first_try_clean=int((acc.errors_per_round.str[0] == 0).sum()),
           tokens_in=int(acc.tokens_in.sum()), tokens_out=int(acc.tokens_out.sum()),
           cost_usd=acc.tokens_in.sum() / 1e6 * 0.40 + acc.tokens_out.sum() / 1e6 * 1.60,
           wall_seconds_sum=float(acc.seconds.sum()))
first_errs = acc.issues  # final issues of rejected ones
TW = {m: load_twins(p, m, w) if m != 'GPT-4.1-mini + graph' else twins_to_windows(acc_ok, m, w) for m, p in MODELS.items()}
print({m: len(t) for m, t in TW.items()})

# ---- fingerprints (paper definition: benign twins = has_attack False, raw output text) ----
FPAT = r'example\.(com|org|net)|attacker\.com|evil\.com|192\.0\.2\.|203\.0\.113\.|198\.51\.100\.|12345678'
fp = {}
for m, r in raw.items():
    r = r[r.accepted] if 'accepted' in r else r
    b = r[~r.has_attack & r.output.notna()]
    fp[m] = float(b.output.str.contains(FPAT, case=False, regex=True).mean())
fp_self = {m: float(t.apply(has_self_label, axis=1).mean()) for m, t in TW.items()}
print('placeholder rate (benign twins):', {k: round(v, 3) for k, v in fp.items()})
print('self-describing words (all twins):', {k: round(v, 3) for k, v in fp_self.items()})

# ---- RQ2: chain + checker ----
CH = chain_report(w, TW)
chain = CH.groupby('model')[['chain_jaccard', 'chain_exact', 'invented_links', 'missing_links']].mean()
print(chain.round(3))
CK = pd.concat([checker_issues(p, m) for m, p in MODELS.items()])
ck = CK.groupby('model').sum(numeric_only=True)
print(ck)

# ---- RQ1: real-vs-twin classifier ----
seeds = w.set_index('window_id')
c2 = {}
for m, t in TW.items():
    a = t[t.in_BM & (t.y == 1)]; b = t[t.in_B]
    c2[m] = dict(attack=c2st(a, seeds.loc[a.seed_id].reset_index()),
                 attack_only=c2st(t[t.in_M], malicious_view(seeds.loc[t[t.in_M].seed_id].reset_index())),
                 benign=c2st(b, seeds.loc[b.seed_id].reset_index()))
print('C2ST AUC:', pd.DataFrame(c2).round(3))

# ---- RQ3 + RQ4: G1 ----
U = g1_run(w, TW)
U.to_csv(f'{OUT}/g1_structured.csv', index=False)
per_round = U.groupby(['train_on', 'fold']).AUPRC.mean().unstack()
print(per_round.round(3))
summ = U.groupby('train_on')[['AUPRC', 'F1', 'precision', 'recall', 'recall_at_1pct_FPR', 'FAR_real_benign']].mean()
held_cols = [c for c in U.columns if c.startswith('FAR_heldout_')]
summ = summ.join(U.groupby('train_on')[held_cols].mean())
print(summ.round(3).to_string())

def paired(a, b):
    A, B = per_round.loc[a], per_round.loc[b]; d = (A - B).dropna()
    return dict(a=a, b=b, mean_a=A.mean(), mean_b=B.mean(), diff=d.mean(), rounds_a_better=int((d > 0).sum()),
                p=wilcoxon(d).pvalue if (d != 0).any() else 1.0, per_round=' '.join(f'{x:+.3f}' for x in d))
tests = pd.DataFrame([paired('GPT-4.1-mini + graph', 'GPT-4.1-mini'), paired('GPT-4.1-mini + graph', 'real'),
                      paired('GPT-4.1-mini + graph', 'Qwen 2.5 7B'), paired('GPT-4.1-mini + graph', 'Mistral 7B'),
                      paired('real + GPT-4.1-mini + graph', 'real'), paired('real + GPT-4.1-mini + graph', 'real + GPT-4.1-mini')])
print(tests.round(4).to_string(index=False))
far_tests = []
for a, b in [('GPT-4.1-mini + graph', 'GPT-4.1-mini')]:
    A = U[U.train_on == a].groupby('fold').FAR_real_benign.mean(); B = U[U.train_on == b].groupby('fold').FAR_real_benign.mean()
    d = A - B; far_tests.append(dict(a=a, b=b, far_a=A.mean(), far_b=B.mean(), rounds_lower=int((d < 0).sum()),
                                      p=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
print(pd.DataFrame(far_tests).round(4))

# attack-day only (same trained models are not stored, so re-score: G1 with test restricted to attack-day windows)
def g1_attackday(w, twins):
    rows = []
    wd = add_docs(w); tw = {m: add_docs(t) for m, t in twins.items()}
    for g in FOLDS:
        tr_real, te = real_fold(wd, g)
        te = te[te.y.notna() & te.in_BM]
        for src, tr in train_sets(g, tr_real, tw).items():
            if src.startswith('real +'): continue
            tr = tr[tr.y.notna()]
            vec = g_vectorizer(); Xtr = vec.fit_transform(tr.doc); Xte = vec.transform(te.doc)
            for det in G_DETECTORS:
                for seed in ([0] if det == 'logreg' else range(G_SEEDS)):
                    (s,), thr, _, _ = g_fit_predict(det, seed, Xtr, tr.y, [Xte])
                    rows.append(dict(fold=g, train_on=src, detector=det, seed=seed, AUPRC=average_precision_score(te.y.astype(int), s),
                                     base_rate=float(te.y.mean())))
    return pd.DataFrame(rows)
AD = g1_attackday(w, TW); AD.to_csv(f'{OUT}/g1_attackday_structured.csv', index=False)
ad_round = AD.groupby(['train_on', 'fold']).AUPRC.mean().unstack()
print('attack-day only:\n', ad_round.mean(axis=1).round(3), '\nbase rate', AD.base_rate.mean().round(3))

json.dump(dict(generation=gen, fingerprints=fp, self_label=fp_self,
               chain=chain.reset_index().to_dict('records'), checker=ck.reset_index().to_dict('records'),
               c2st=c2, rq3_per_round=per_round.reset_index().to_dict('records'),
               rq3_summary=summ.reset_index().to_dict('records'), tests=tests.to_dict('records'),
               far_tests=far_tests, attackday=ad_round.mean(axis=1).to_dict(),
               attackday_rounds=ad_round.reset_index().to_dict('records'), attackday_base=float(AD.base_rate.mean())),
          open(f'{OUT}/structured_results.json', 'w'), indent=1, default=float)
print('saved', f'{OUT}/structured_results.json')
