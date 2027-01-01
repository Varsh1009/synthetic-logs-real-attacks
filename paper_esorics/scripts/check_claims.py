"""Check the headline numbers of the paper against the saved result files.

Each claim is (what the paper says, the value as printed, how to read it from final_results/, rounding).
A claim passes when the file value, rounded the way the paper rounds it, equals the printed value.
Run after any rerun: if a result file changes, the claims it backs fail here before the paper goes out.

    python paper_esorics/scripts/check_claims.py
"""
import json, sys
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parents[2] / 'final_results'
FM = RES / 'full_metrics'
sm = pd.read_csv(FM / 'summary.csv').set_index(['detector', 'train_on'])
pt = pd.read_csv(FM / 'paired_tests.csv')
rq = json.load(open(RES / 'bigger_models_rq12.json'))
la = json.load(open(RES / 'label_agreement.json'))
jac = {(r['source'], r['group']): r['J_mean']
       for r in json.load(open(RES / 'recomputed_rq1_overlap_and_bias.json'))['jaccard']}


def s(det, src, col): return lambda: sm.loc[(det, src), col]
def pct(f): return lambda: 100 * f()
def rounds_lost(det, a, metric='AUPRC'):
    r = pt[(pt.detector == det) & (pt.a == a) & (pt.b == 'real') & (pt.metric == metric)].iloc[0]
    return lambda: r.n_rounds - r.rounds_a_better
def p(det, a, col='p_wilcoxon', metric='AUPRC'):
    return lambda: pt[(pt.detector == det) & (pt.a == a) & (pt.b == 'real') & (pt.metric == metric)][col].iloc[0]


ab = json.load(open(RES / 'ablation' / 'shortcut_summary.json'))['per_generator_variant']
mix = pd.read_csv(RES / 'ablation' / 'mixing_summary.csv'); mix = mix[mix.factor > 0]
ru = json.load(open(RES / 'realism_vs_utility.json'))['spearman'].values()
GPTS = ('GPT-4.1-mini', 'GPT-4.1', 'GPT-5-mini')
TWINS = GPTS + ('Mistral 7B', 'Qwen 2.5 7B', 'Qwen 2.5 72B', 'Foundation-Sec 8B')
J, RS, FS = 'GPT-4.1-mini + judge', 'Real seeds', 'Foundation-Sec 8B'
def vs_control(det, g, metric='AUPRC'):
    return pt[(pt.detector == det) & (pt.a == g) & (pt.b == RS) & (pt.metric == metric)].iloc[0]
def vs_none(metric, col):
    return lambda: pt[(pt.detector == 'LR/RF/XGB') & (pt.a == J) & (pt.b == 'GPT-4.1-mini') & (pt.metric == metric)][col].iloc[0]
def fpr(g, v): return 100 * ab[f'{g} | {v}']['FPR']


W, G = 'LR/RF/XGB', 'graph'
cg = pd.read_csv(RES / 'cross_generator' / 'summary.csv').set_index(['threshold', 'train_on'])
g1 = json.load(open(RES / 'rq1_grouped.json'))
OTHERS = tuple(g for g in TWINS if g not in GPTS)
sw = pd.read_csv(RES / 'swap' / 'summary.csv').set_index(['generator', 'mix'])
def swv(mix, col, gens=TWINS): return [100 * sw.loc[(g, mix), col] for g in gens]
A1, A2 = 'GPT-5-mini + agents', 'GPT-5-mini + agents 2'
def vs_one(a, metric, col): return lambda: pt[(pt.detector == W) & (pt.a == a) & (pt.b == 'GPT-5-mini') & (pt.metric == metric)][col].iloc[0]
def cgv(thr, src, col): return 100 * cg.loc[(thr, src), col]
def _scar():
    d = pd.read_csv(RES / 'gnn_scarcity_final.csv')
    d = d[(d.detector == 'gnn') & (~d.masked) & (d.k <= 5) & d.train_on.str.startswith('real k + all twins')]
    return d.groupby(['train_on', 'k']).AUPRC.mean().groupby('train_on').mean()

# review experiments (Jan 2027): word attribution, unseen attacks, few-shot normal twins
fa = json.load(open(RES / 'feature_attribution' / 'summary.json'))
tp = json.load(open(RES / 'feature_attribution' / 'token_presence.json'))
rx = json.load(open(RES / 'review_experiments' / 'summary.json'))
ad = json.load(open(RES / 'adfa_mini' / 'summary.json'))
adm = ad['means']
def fav(det, key, k=None, f=min, gens=GPTS):
    vals = [fa[f'{g}|{det}'][key] if k is None else fa[f'{g}|{det}'][key][str(k)] for g in gens]
    return lambda: 100 * f(vals) if key.startswith(('share', 'FPR')) else f(vals)
def tpv(tok, f, kind='normal'): return lambda: f(tp[f'{g} {kind}'][tok] for g in GPTS)
_wm = pd.read_csv(FM / 'words_all_metrics.csv')
pcl = _wm.groupby(['train_on', 'detector', 'fold']).FPR.mean().groupby(['train_on', 'detector']).mean()
wsp = pd.read_parquet(Path.home() / 'Desktop' / 'gpt_twins_run' / 'windows_splits.parquet', columns=['in_B', 'benign_split'])
cgr = pd.concat([pd.read_csv(f) for f in sorted((RES / 'cross_generator').glob('rows_*.csv'))])
sa = json.load(open(RES / 'structure_aware' / 'summary.json'))
r1a = json.load(open(RES / 'rq1_artifacts.json'))
smk = json.load(open(RES / 'startmark' / 'summary.json'))
def _sm(g, m): return smk['mean'][f'{g} | start-mark, 3'][m]
pau = _wm.groupby(['train_on', 'detector', 'fold']).AUPRC.mean().groupby(['train_on', 'detector']).mean()
def _cvc(det):
    from scipy import stats
    import numpy as np
    p = pd.read_csv(FM / 'per_round.csv'); p = p[p.detector == det].set_index(['train_on', 'fold']).AUPRC
    out = []
    for g in TWINS:
        d = (p.loc['real + ' + g] - p.loc['real + ' + RS]).values; h = stats.t.ppf(.975, 5) * d.std(ddof=1) / np.sqrt(6)
        out += [d.mean() - h, d.mean() + h]
    return out
sma = json.load(open(RES / 'startmark' / 'attack_starts.json'))
SMA_SETS = ('gpt-4.1-mini_startmark3', 'gpt-4.1_startmark3', 'gpt-5-mini_startmark3')
CLAIMS = [
    # data and labels (Sec. 4)
    ('attack windows', 68, lambda: la['attack_windows'], 0),
    ('attack windows with Sysmon attacker processes', 58, lambda: la['with_sysmon_attack_processes'], 0),
    ('attack windows with Security attack events', 46, lambda: la['with_security_attack_events'], 0),
    ('normal windows with attacker rows', 0, lambda: la['normal_windows_with_attack_rows'], 0),
    # RQ1
    ('real-vs-real overlap', 0.35, lambda: jac[('real vs real', 'benign')], 2),
    ('GPT-4.1-mini overlap', 0.24, lambda: jac[('GPT-4.1-mini', 'benign')], 2),
    ('Mistral overlap', 0.12, lambda: jac[('Mistral 7B', 'benign')], 2),
    # RQ3 word-based
    ('real logs, word AUPRC', 0.80, s(W, 'real', 'AUPRC'), 2),
    ('GPT-4.1-mini twins, word AUPRC', 0.25, s(W, 'GPT-4.1-mini', 'AUPRC'), 2),
    ('Qwen 7B twins, word AUPRC', 0.35, s(W, 'Qwen 2.5 7B', 'AUPRC'), 2),
    ('GPT-4.1-mini loses rounds (word)', 6, rounds_lost(W, 'GPT-4.1-mini'), 0),
    ('smallest Wilcoxon p', 0.031, p(W, 'GPT-4.1-mini'), 3),
    # RQ3 graph
    ('real logs, graph AUPRC', 0.86, s(G, 'real', 'AUPRC'), 2),
    ('GPT-4.1-mini twins, graph AUPRC', 0.41, s(G, 'GPT-4.1-mini', 'AUPRC'), 2),
    # RQ4
    ('GPT-4.1-mini false alarms on real normal (%)', 29, pct(s(W, 'GPT-4.1-mini', 'FPR')), 0),
    ('GPT-4.1-mini false alarms on own twins (%)', 0.02, pct(s(W, 'GPT-4.1-mini', 'FAR_own_twins_GPT-4.1-mini')), 2),
    ('graph GPT-4.1-mini false alarms (%)', 1.3, pct(s(G, 'GPT-4.1-mini', 'FPR')), 1),
    # same-size real control
    ('control: word AUPRC', 0.55, s(W, RS, 'AUPRC'), 2),
    ('control: graph AUPRC', 0.65, s(G, RS, 'AUPRC'), 2),
    ('control: word false alarms (%)', 0.9, pct(s(W, RS, 'FPR')), 1),
    ('control: graph false alarms (%)', 0.45, pct(s(G, RS, 'FPR')), 2),
    ('control: programs only, false alarms (%)', 2.0, lambda: fpr(RS, 'only_proc'), 1),
    ('control: restricted detectors, highest (%)', 2.0, lambda: max(fpr(RS, v) for v in ('no_cmd_words', 'only_proc', 'only_cmd', 'only_file', 'only_net')), 1),
    ('real + copies, word AUPRC', 0.77, s(W, 'real + ' + RS, 'AUPRC'), 2),
    ('real + copies, graph AUPRC', 0.89, s(G, 'real + ' + RS, 'AUPRC'), 2),
    ('generators below control, word (of 7)', 7, lambda: sum(vs_control(W, g).rounds_a_better == 0 for g in TWINS), 0),
    ('generators below control, graph (of 7)', 7, lambda: sum(vs_control(G, g).rounds_a_better == 0 for g in TWINS), 0),
    ('largest BH p, twins vs control', 0.031, lambda: max(vs_control(d, g).p_bh for d in (W, G) for g in TWINS), 3),
    # security-tuned model
    ('Foundation-Sec word AUPRC', 0.27, s(W, FS, 'AUPRC'), 2),
    ('Foundation-Sec graph AUPRC', 0.40, s(G, FS, 'AUPRC'), 2),
    ('Foundation-Sec word false alarms (%)', 2.9, pct(s(W, FS, 'FPR')), 1),
    ('Foundation-Sec graph false alarms (%)', 1.8, pct(s(G, FS, 'FPR')), 1),
    ('Foundation-Sec own twins flagged (%)', 0.07, pct(s(W, FS, 'FAR_own_twins_' + FS)), 2),
    ('Foundation-Sec checker pass (%)', 35, lambda: 100 * rq[FS]['checker_clean'], 0),
    ('Foundation-Sec programs only (%)', 49, lambda: fpr(FS, 'only_proc'), 0),
    # judge loop
    ('judge: checker pass (%)', 67, lambda: 100 * rq[J]['checker_clean'], 0),
    ('judge: child before parent', 146, lambda: rq[J]['child_before_parent'], 0),
    ('judge: placeholders in normal twins (%)', 52, lambda: 100 * rq[J]['placeholders_normal'], 0),
    ('judge: word AUPRC', 0.28, s(W, J, 'AUPRC'), 2),
    ('judge: graph AUPRC', 0.44, s(G, J, 'AUPRC'), 2),
    ('judge: loses rounds (word)', 6, rounds_lost(W, J), 0),
    ('judge: loses rounds (graph)', 6, rounds_lost(G, J), 0),
    ('judge: false alarms on real normal (%)', 12.0, pct(s(W, J, 'FPR')), 1),
    ('judge: XGBoost false alarms (%)', 4, pct(s('xgboost', J, 'FPR')), 0),
    ('judge: RF false alarms (%)', 24, pct(s('random_forest', J, 'FPR')), 0),
    ('judge: graph false alarms (%)', 2.6, pct(s(G, J, 'FPR')), 1),
    ('judge: false alarms on own twins (%)', 0.29, pct(s(W, J, 'FAR_own_twins_' + J)), 2),
    ('judge vs none, false alarms, BH p', 0.0625, vs_none('FPR', 'p_bh'), 4),
    ('judge vs none, word AUPRC, BH p', 0.44, vs_none('AUPRC', 'p_bh'), 2),
    ('scarcity: all-twins arm, lowest mean GraphSAGE AUPRC (k<=5)', 0.52, lambda: _scar().min(), 2),
    ('scarcity: all-twins arm, highest mean GraphSAGE AUPRC (k<=5)', 0.68, lambda: _scar().max(), 2),
    ('graph-first vs none, word AUPRC, BH p', 0.31, lambda: pt[(pt.detector == W) & (pt.a == 'GPT-4.1-mini graph-first') & (pt.b == 'GPT-4.1-mini') & (pt.metric == 'AUPRC')]['p_bh'].iloc[0], 2),
    # larger generators
    ('GPT-4.1 word AUPRC', 0.24, s(W, 'GPT-4.1', 'AUPRC'), 2),
    ('Qwen 72B word AUPRC', 0.35, s(W, 'Qwen 2.5 72B', 'AUPRC'), 2),
    ('GPT-4.1 graph AUPRC', 0.41, s(G, 'GPT-4.1', 'AUPRC'), 2),
    ('Qwen 72B graph AUPRC', 0.41, s(G, 'Qwen 2.5 72B', 'AUPRC'), 2),
    ('GPT-4.1 false alarms on real normal (%)', 49, pct(s(W, 'GPT-4.1', 'FPR')), 0),
    ('GPT-4.1 graph false alarms (%)', 12.6, pct(s(G, 'GPT-4.1', 'FPR')), 1),
    ('GPT-4.1 checker pass (%)', 64, lambda: 100 * rq['GPT-4.1']['checker_clean'], 0),
    ('Qwen 72B checker pass (%)', 61, lambda: 100 * rq['Qwen 2.5 72B']['checker_clean'], 0),
    ('GPT-4.1-mini checker pass (%)', 46, lambda: 100 * rq['GPT-4.1-mini']['checker_clean'], 0),
    ('GPT-5-mini word AUPRC', 0.18, s(W, 'GPT-5-mini', 'AUPRC'), 2),
    ('GPT-5-mini graph AUPRC', 0.33, s(G, 'GPT-5-mini', 'AUPRC'), 2),
    ('GPT-5-mini false alarms on real normal (%)', 52, pct(s(W, 'GPT-5-mini', 'FPR')), 0),
    ('GPT-5-mini graph false alarms (%)', 9.5, pct(s(G, 'GPT-5-mini', 'FPR')), 1),
    ('GPT-5-mini checker pass (%)', 27, lambda: 100 * rq['GPT-5-mini']['checker_clean'], 0),
    ('GPT-5-mini placeholders in normal twins (%)', 86, lambda: 100 * rq['GPT-5-mini']['placeholders_normal'], 0),
    ('GPT-5-mini loses rounds (word)', 6, rounds_lost(W, 'GPT-5-mini'), 0),
    ('GPT-5-mini loses rounds (graph)', 6, rounds_lost(G, 'GPT-5-mini'), 0),
    # ablation (RQ4): 'original' must reproduce the main table, then the ranges quoted in the text
    # (LR and XGBoost match exactly; random forest differs slightly for the three oldest generators, whose main
    #  rows were made in an earlier Python environment: at most 0.02 points on the average)
    ('ablation original = main table, max gap (points)', 0, lambda: max(abs(fpr(g, 'original') - 100 * sm.loc[(W, g), 'FPR']) for g in TWINS), 1),
    ('largest change from fixing muuid/placeholders', 2, lambda: max(abs(fpr(g, v) - fpr(g, 'original')) for g in GPTS for v in ('muuid_fixed', 'no_placeholders')), 0),
    ('programs only, lowest (%)', 28, lambda: min(fpr(g, 'only_proc') for g in TWINS), 0),
    ('programs only, highest (%)', 62, lambda: max(fpr(g, 'only_proc') for g in TWINS), 0),
    ('restricted detector on real logs, highest (%)', 0.60, lambda: max(fpr('real', v) for v in ('no_cmd_words', 'only_proc', 'only_cmd', 'only_file', 'only_net')), 2),
    ('real words only, GPT-4.1 (%)', 41, lambda: fpr('GPT-4.1', 'real_vocab'), 0),
    ('real normal + twin attacks, highest FPR (%)', 0.05, lambda: max(fpr(g, 'real_normal') for g in TWINS), 2),
    ('... flags own normal twins, GPT lowest (%)', 89, lambda: min(100 * ab[f'{g} | real_normal']['FAR_own_twins'] for g in GPTS), 0),
    ('... flags own normal twins, GPT highest (%)', 92, lambda: max(100 * ab[f'{g} | real_normal']['FAR_own_twins'] for g in GPTS), 0),
    # RQ1 with seed and twin in one fold
    ('grouped folds, lowest ROC-AUC on attack windows', 0.994, lambda: min(v['attack']['auc_grouped'] for v in g1.values()), 3),
    # per classifier: every generator loses every round against the real seed windows
    ('classifier x generator pairs that win a round', 0, lambda: sum(vs_control(d, g).rounds_a_better > 0 for d in ('logreg', 'random_forest', 'xgboost') for g in TWINS), 0),
    # other generators' normal twins, and other thresholds
    ('GPT-4.1 detector on GPT/Qwen 72B twins, highest (%)', 2.4, lambda: max(cgv('f1', 'GPT-4.1', 'on ' + g) for g in GPTS + ('Qwen 2.5 72B',)), 1),
    ('GPT-4.1 detector on other twins, lowest (%)', 12, lambda: min(cgv('f1', 'GPT-4.1', 'on ' + g) for g in OTHERS if g != 'Qwen 2.5 72B'), 0),
    ('GPT-4.1 detector on other twins, highest (%)', 29, lambda: max(cgv('f1', 'GPT-4.1', 'on ' + g) for g in OTHERS if g != 'Qwen 2.5 72B'), 0),
    ('GPT-4.1 detector on the 50 real windows (%)', 47, lambda: cgv('f1', 'GPT-4.1', 'on ' + RS), 0),
    ('real-seed detector on GPT twins, lowest (%)', 34, lambda: min(cgv('f1', RS, 'on ' + g) for g in GPTS), 0),
    ('real-seed detector on GPT twins, highest (%)', 60, lambda: max(cgv('f1', RS, 'on ' + g) for g in GPTS), 0),
    ('real-seed detector on the 50 real windows (%)', 0, lambda: cgv('f1', RS, 'on ' + RS), 1),
    ('threshold 0.5, GPT lowest (%)', 36, lambda: min(cgv('fixed', g, 'real_test') for g in GPTS), 0),
    ('threshold 0.5, GPT highest (%)', 52, lambda: max(cgv('fixed', g, 'real_test') for g in GPTS), 0),
    ('threshold on real normal, highest false alarms (%)', 0.7, lambda: max(cgv('real_normal', g, 'real_test') for g in TWINS + (RS,)), 1),
    ('threshold on real normal, GPT recall lowest (%)', 27, lambda: min(cgv('real_normal', g, 'recall') for g in GPTS), 0),
    ('threshold on real normal, GPT recall highest (%)', 37, lambda: max(cgv('real_normal', g, 'recall') for g in GPTS), 0),
    ('threshold on real normal, other recall lowest (%)', 41, lambda: min(cgv('real_normal', g, 'recall') for g in OTHERS), 0),
    ('threshold on real normal, other recall highest (%)', 52, lambda: max(cgv('real_normal', g, 'recall') for g in OTHERS), 0),
    ('threshold on real normal, real seeds recall (%)', 63, lambda: cgv('real_normal', RS, 'recall'), 0),
    # RQ1 ranges
    ('grouped folds, attack, first three models (min)', 1.000, lambda: min(g1[m]['attack']['auc_grouped'] for m in ('Mistral 7B', 'Qwen 2.5 7B', 'GPT-4.1-mini')), 3),
    ('grouped folds, attack-only, lowest', 0.97, lambda: min(v['attack only']['auc_grouped'] for v in g1.values()), 2),
    ('grouped folds, normal, lowest', 1.000, lambda: min(v['normal']['auc_grouped'] for v in g1.values()), 3),
    # agent loop (RQ5)
    ('agents: checker pass after one round (%)', 48, lambda: 100 * rq[A1]['checker_clean'], 0),
    ('agents: checker pass after two rounds (%)', 61, lambda: 100 * rq[A2]['checker_clean'], 0),
    ('agents: child before parent', 21, lambda: rq[A2]['child_before_parent'], 0),
    ('GPT-5-mini: child before parent', 323, lambda: rq['GPT-5-mini']['child_before_parent'], 0),
    ('agents: placeholders in normal twins (%)', 82, lambda: 100 * rq[A2]['placeholders_normal'], 0),
    ('agents: word AUPRC', 0.17, s(W, A2, 'AUPRC'), 2),
    ('agents vs one prompt, word AUPRC, BH p', 0.56, vs_one(A2, 'AUPRC', 'p_bh'), 2),
    ('agents: graph AUPRC', 0.33, s(G, A2, 'AUPRC'), 2),
    ('agents: false alarms on real normal (%)', 57, pct(s(W, A2, 'FPR')), 0),
    ('agents: loses rounds to real seeds (word)', 6, lambda: 6 - vs_control(W, A2).rounds_a_better, 0),
    # swap test (RQ4)
    ('twin normal + real attacks, false alarms lowest (%)', 26, lambda: min(swv('TR', 'FPR')), 0),
    ('twin normal + real attacks, false alarms highest (%)', 94, lambda: max(swv('TR', 'FPR')), 0),
    ('... GPT lowest (%)', 81, lambda: min(swv('TR', 'FPR', GPTS)), 0),
    ('... recall lowest (%)', 95, lambda: min(swv('TR', 'recall')), 0),
    ('... recall highest (%)', 98, lambda: max(swv('TR', 'recall')), 0),
    ('real normal + twin attacks, false alarms highest (%)', 0.6, lambda: max(swv('RT', 'FPR')), 1),
    ('real normal + twin attacks, recall lowest (%)', 3, lambda: min(swv('RT', 'recall')), 0),
    ('real normal + twin attacks, recall highest (%)', 23, lambda: max(swv('RT', 'recall')), 0),
    ('real normal + twin attacks, AUPRC lowest', 0.08, lambda: min(swv('RT', 'AUPRC')) / 100, 2),
    ('real normal + twin attacks, AUPRC highest', 0.17, lambda: max(swv('RT', 'AUPRC')) / 100, 2),
    ('grouped split, GPT false alarms lowest (%)', 37, lambda: min(swv('TT', 'FPR', GPTS)), 0),
    ('grouped split, GPT false alarms highest (%)', 46, lambda: max(swv('TT', 'FPR', GPTS)), 0),
    ('grouped split, largest AUPRC change', 0.01, lambda: max(abs(sw.loc[(g, 'RR' if g == RS else 'TT'), 'AUPRC'] - sm.loc[(W, g), 'AUPRC']) for g in TWINS + (RS,)), 2),
    # mixing and realism
    ('mixing levels below real-only', 30, lambda: (mix.diff_vs_real < 0).sum(), 0),
    ('mixing, smallest BH p', 0.104, lambda: mix.p_bh.min(), 3),
    ('realism, lowest correlation', -0.38, lambda: min(v['rho'] for v in ru), 2),
    ('realism, highest correlation', 0.47, lambda: max(v['rho'] for v in ru), 2),
    ('realism, smallest exact p', 0.21, lambda: min(v['p_exact'] for v in ru), 2),
    ('GPT-4.1 loses rounds (word)', 6, rounds_lost(W, 'GPT-4.1'), 0),
    ('Qwen 72B loses rounds (graph)', 6, rounds_lost(G, 'Qwen 2.5 72B'), 0),
    # review experiments
    ('top-10 words share, LR, GPT lowest (%)', 53, fav('logreg', 'share_top10'), 0),
    ('top-10 words share, LR, GPT highest (%)', 64, fav('logreg', 'share_top10', f=max), 0),
    ('top-10 words share, XGB, GPT lowest (%)', 78, fav('xgboost', 'share_top10'), 0),
    ('top-10 words share, XGB, GPT highest (%)', 82, fav('xgboost', 'share_top10', f=max), 0),
    ('normal twins starting vmtoolsd/repmgr, lowest (%)', 94, lambda: min(min(tp[f'{g} normal'][t] for g in GPTS) for t in ('p:vmtoolsd.exe', 'p:repmgr.exe')), 0),
    ('normal twins starting vmtoolsd/repmgr, highest (%)', 98, lambda: max(max(tp[f'{g} normal'][t] for g in GPTS) for t in ('p:vmtoolsd.exe', 'p:repmgr.exe')), 0),
    ('real normal windows starting vmtoolsd/repmgr (%)', 0, lambda: max(tp['real normal'][t] for t in ('p:vmtoolsd.exe', 'p:repmgr.exe')), 0),
    ('GPT normal twins with muuid, lowest (%)', 1, tpv('c:muuid', min), 0),
    ('GPT normal twins with muuid, highest (%)', 8, tpv('c:muuid', max), 0),
    ('false alarms after removing 50 words, lowest (%)', 0.5, lambda: 100 * min(fa[f'{g}|{d}']['FPR_by_k']['50'] for g in GPTS for d in ('logreg', 'xgboost')), 1),
    ('false alarms after removing 50 words, highest (%)', 14, lambda: 100 * max(fa[f'{g}|{d}']['FPR_by_k']['50'] for g in GPTS for d in ('logreg', 'xgboost')), 0),
    ('LR AUPRC after removing 50 words, GPT lowest', 0.46, fav('logreg', 'AUPRC_by_k', 50), 2),
    ('LR AUPRC after removing 50 words, GPT highest', 0.50, fav('logreg', 'AUPRC_by_k', 50, max), 2),
    ('XGB AUPRC after removing 50 words, GPT lowest', 0.08, fav('xgboost', 'AUPRC_by_k', 50), 2),
    ('XGB AUPRC after removing 50 words, GPT highest', 0.22, fav('xgboost', 'AUPRC_by_k', 50, max), 2),
    ('LR AUPRC, real seeds', 0.69, s('logreg', RS, 'AUPRC'), 2),
    ('XGB AUPRC, real seeds', 0.44, s('xgboost', RS, 'AUPRC'), 2),
    ('unseen: real only AUPRC', 0.80, lambda: rx['unseen']['real only']['AUPRC'], 2),
    ('unseen: + described attacks AUPRC', 0.79, lambda: rx['unseen']['real + specific']['AUPRC'], 2),
    ('unseen: + generic attacks AUPRC', 0.78, lambda: rx['unseen']['real + generic']['AUPRC'], 2),
    ('unseen: described better than real only, rounds', 2, lambda: rx['unseen']['real + specific']['rounds_better'], 0),
    ('unseen: described beats generic, rounds', 6, lambda: rx['unseen']['specific_vs_generic']['rounds_better'], 0),
    ('few-shot: false alarms one example (%)', 29, lambda: 100 * rx['fewshot']['one example']['FPR'], 0),
    ('few-shot: false alarms three examples (%)', 4.1, lambda: 100 * rx['fewshot']['three examples']['FPR'], 1),
    ('few-shot: rounds with fewer false alarms', 6, lambda: rx['fewshot']['FPR_rounds_better'], 0),
    ('few-shot: AUPRC one example', 0.25, lambda: rx['fewshot']['one example']['AUPRC'], 2),
    ('few-shot: AUPRC three examples', 0.28, lambda: rx['fewshot']['three examples']['AUPRC'], 2),
    ('few-shot: recall one example (%)', 85, lambda: 100 * rx['fewshot']['one example']['recall'], 0),
    ('few-shot: recall three examples (%)', 59, lambda: 100 * rx['fewshot']['three examples']['recall'], 0),
    ('ADFA: twins AUPRC', 0.20, lambda: adm['Twins']['AUPRC'], 2),
    ('ADFA: real seeds AUPRC', 0.28, lambda: adm['Real seeds']['AUPRC'], 2),
    ('ADFA: all real AUPRC', 0.30, lambda: adm['All real']['AUPRC'], 2),
    ('ADFA: twins false alarms (%)', 26, lambda: 100 * adm['Twins']['FPR'], 0),
    ('ADFA: real seeds false alarms (%)', 17, lambda: 100 * adm['Real seeds']['FPR'], 0),
    ('ADFA: all real false alarms (%)', 14, lambda: 100 * adm['All real']['FPR'], 0),
    ('ADFA: twins flag own normal twins (%)', 8, lambda: 100 * adm['Twins']['FAR_own_twins'], 0),
    ('ADFA: rounds twins lower AUPRC', 6, lambda: ad['twins_vs_seeds']['rounds_twins_lower'], 0),
    ('ADFA: rounds twins more false alarms', 6, lambda: ad['twins_vs_seeds']['rounds_more_false_alarms'], 0),
    ('ADFA: attack traces', 746, lambda: ad['n']['attacks'], 0),
    ('ADFA: normal test traces', 4372, lambda: ad['n']['normal_test'], 0),
    # review round 2: per-classifier false alarms (Table 1), splits, checker range
    ('GPT twins, LR false alarms, lowest (%)', 6.3, lambda: min(100 * pcl[(g, 'logreg')] for g in GPTS), 1),
    ('GPT twins, LR false alarms, highest (%)', 10, lambda: max(100 * pcl[(g, 'logreg')] for g in GPTS), 0),
    ('real seeds, LR false alarms (%)', 0.35, lambda: 100 * pcl[(RS, 'logreg')], 2),
    ('GPT LR vs seeds, smallest ratio', 18, lambda: min(pcl[(g, 'logreg')] for g in GPTS) / pcl[(RS, 'logreg')], 0),
    ('GPT LR vs seeds, largest ratio', 29, lambda: max(pcl[(g, 'logreg')] for g in GPTS) / pcl[(RS, 'logreg')], 0),
    ('GPT twins, RF false alarms, lowest (%)', 8, lambda: min(100 * pcl[(g, 'random_forest')] for g in GPTS), 0),
    ('GPT twins, RF false alarms, highest (%)', 85, lambda: max(100 * pcl[(g, 'random_forest')] for g in GPTS), 0),
    ('GPT twins, XGB false alarms, lowest (%)', 56, lambda: min(100 * pcl[(g, 'xgboost')] for g in GPTS), 0),
    ('GPT twins, XGB false alarms, highest (%)', 70, lambda: max(100 * pcl[(g, 'xgboost')] for g in GPTS), 0),
    ('normal training windows July 15-17', 3534, lambda: (wsp.in_B & (wsp.benign_split == 'train')).sum(), 0),
    ('normal test windows July 18-19', 2298, lambda: (wsp.in_B & (wsp.benign_split == 'test')).sum(), 0),
    ('calibration windows (no twin written)', 3284, lambda: cgr.n_cal.iloc[0], 0),
    ('checker pass, seven LLMs, lowest (%)', 16, lambda: min(100 * rq[g]['checker_clean'] for g in TWINS), 0),
    ('checker pass, seven LLMs, highest (%)', 64, lambda: max(100 * rq[g]['checker_clean'] for g in TWINS), 0),
    ('graph-first checker pass (%)', 74, lambda: 100 * sa['graph']['clean'], 0),
    ('graph-first GraphSAGE AUPRC, separate run, one-prompt', 0.34, lambda: sa['text']['gnn'], 2),
    ('graph-first GraphSAGE AUPRC, separate run, graph-first', 0.21, lambda: sa['graph']['gnn'], 2),
    ('unseen: generic AUPRC', 0.78, lambda: rx['unseen']['real + generic']['AUPRC'], 2),
    # review round 3: RQ1 without artifact words, background programs, per-classifier AUPRC
    ('RQ1 AUC after removing artifacts/top-50, lowest', 0.994, lambda: min(v[k][m] for v in r1a['rq1'].values() for k in v for m in ('artifacts_removed', 'top50_removed')), 3),
    ('real normal: vmtoolsd/repmgr in file rows, lowest (%)', 97, lambda: min(r1a['real_normal_where'][b]['file rows'] for b in ('vmtoolsd.exe', 'repmgr.exe')), 0),
    ('real normal: vmtoolsd/repmgr in file rows, highest (%)', 99, lambda: max(r1a['real_normal_where'][b]['file rows'] for b in ('vmtoolsd.exe', 'repmgr.exe')), 0),
    ('three-example twins start background programs (%)', 99.6, lambda: max(r1a['GPT-4.1-mini, three examples: normal twins starting'].values()), 1),
    ('GPT LR AUPRC lowest', 0.34, lambda: min(pau[(g, 'logreg')] for g in GPTS), 2),
    ('GPT LR AUPRC highest', 0.35, lambda: max(pau[(g, 'logreg')] for g in GPTS), 2),
    ('GPT RF AUPRC lowest', 0.15, lambda: min(pau[(g, 'random_forest')] for g in GPTS), 2),
    ('GPT RF AUPRC highest', 0.25, lambda: max(pau[(g, 'random_forest')] for g in GPTS), 2),
    ('GPT XGB AUPRC lowest', 0.06, lambda: min(pau[(g, 'xgboost')] for g in GPTS), 2),
    ('GPT XGB AUPRC highest', 0.16, lambda: max(pau[(g, 'xgboost')] for g in GPTS), 2),
    ('seeds LR/RF/XGB AUPRC', 0.69, lambda: pau[(RS, 'logreg')], 2),
    ('seeds RF AUPRC', 0.51, lambda: pau[(RS, 'random_forest')], 2),
    ('seeds XGB AUPRC', 0.44, lambda: pau[(RS, 'xgboost')], 2),
    ('GraphSAGE GPT-5-mini false alarms (%)', 9.5, pct(s(G, 'GPT-5-mini', 'FPR')), 1),
    # review round 4: twins vs copies, 95% interval of the per-round difference
    ('twins - copies CI, TF-IDF, within +-0.03 (1 = yes)', 1, lambda: float(max(abs(b) for b in _cvc('LR/RF/XGB')) <= 0.03), 0),
    ('twins - copies CI, GraphSAGE, lowest bound', -0.03, lambda: min(_cvc('graph')), 2),
    ('twins - copies CI, GraphSAGE, highest bound', 0.06, lambda: max(_cvc('graph')), 2),
    ('judge false alarms, raw p', 0.031, vs_none('FPR', 'p_wilcoxon'), 3),
    # start-mark prompt (final_results/startmark)
    ('start-mark: background starts, max over GPT (%)', 0.4, lambda: max(max(v.values()) for k, v in smk['background_starts'].items() if 'start-mark, 3' in k), 1),
    ('start-mark: false alarms lowest (%)', 0.2, lambda: min(_sm(g, 'FPR') for g in GPTS) * 100, 1),
    ('start-mark: false alarms highest (%)', 0.3, lambda: max(_sm(g, 'FPR') for g in GPTS) * 100, 1),
    ('start-mark: AUPRC lowest', 0.12, lambda: min(_sm(g, 'AUPRC') for g in GPTS), 2),
    ('start-mark: AUPRC highest', 0.17, lambda: max(_sm(g, 'AUPRC') for g in GPTS), 2),
    ('start-mark: AUPRC lower than original in all rounds (GPT models)', 3, lambda: sum(smk['tests'][f'{g} | start-mark, 3 vs one example | AUPRC']['rounds_better'] == 0 for g in GPTS), 0),
    ('start-mark: recall lowest (%)', 7, lambda: min(_sm(g, 'recall') for g in GPTS) * 100, 0),
    ('start-mark: recall highest (%)', 10, lambda: max(_sm(g, 'recall') for g in GPTS) * 100, 0),
    ('start-mark: recall at real threshold lowest (%)', 29, lambda: min(_sm(g, 'recall_real_thr') for g in GPTS) * 100, 0),
    ('start-mark: recall at real threshold highest (%)', 33, lambda: max(_sm(g, 'recall_real_thr') for g in GPTS) * 100, 0),
    ('start-mark: attack twins starting background programs, lowest (%)', 50, lambda: min(sma[d]['attack twins'] for d in SMA_SETS), 0),
    ('start-mark: attack twins starting background programs, highest (%)', 51, lambda: max(sma[d]['attack twins'] for d in SMA_SETS), 0),
    ('real attack windows starting background programs (%)', 3, lambda: sma['real attack windows'], 0),
    ('real normal windows starting vmtoolsd/repmgr, highest (%)', 0.03, lambda: max(r1a['real_normal_where'][b]['started'] for b in ('vmtoolsd.exe', 'repmgr.exe')), 2),
    ('start-mark: real seeds recall at real threshold (%)', 63, lambda: smk['mean']['Real seeds | real']['recall_real_thr'] * 100, 0),
]

bad = 0
for name, printed, get, nd in CLAIMS:
    try:
        v = float(get()); ok = round(v, nd) == round(printed, nd)
    except Exception as e:
        v, ok = f'error: {e}', False
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:48s} paper {printed:<7} file {v if isinstance(v, str) else round(v, 4)}")
print(f'\n{len(CLAIMS) - bad}/{len(CLAIMS)} claims match')
sys.exit(1 if bad else 0)
