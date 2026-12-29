#!/usr/bin/env python3
"""Turn the raw full-metrics runs into the tables used in the paper.

Averaging: runs are averaged inside each round first, then the six rounds are averaged, so every round
counts equally. "LR/RF/XGB" pools the word-based runs of a round (LR once, RF and XGBoost with five seeds
each, so 11 runs), which is how the paper has always reported them.

Uncertainty: every mean comes with a 95% confidence interval over the six rounds (t distribution, 5 degrees
of freedom), written to summary_ci.csv as the half-width, so a value reads mean +- half-width.

Paired tests: for each metric we compare two training sets round by round (six pairs) and report the mean
difference with its 95% confidence interval, how many rounds A beats B, and the two-sided Wilcoxon signed-rank p. With six rounds the smallest possible p is 0.031.
p_bh is the Benjamini-Hochberg adjusted p (false discovery rate, Benjamini and Hochberg 1995). One family is
one detector, one metric and one kind of comparison (twins vs real, real + twins vs real, graph-first vs
free-text, judge loop vs no judge, twins vs real seeds, real + twins vs real + real seeds). The first two hold one test per generator; the last two hold two tests
(twins alone, and real + twins).
"Beats" respects the metric's direction (lower is better for FPR, FNR, Brier, log loss, FPR at 90% recall).

    python evaluation/summarize.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import ALL

R = os.path.join(HERE, '..', 'final_results', 'full_metrics')
LOWER_BETTER = {'FPR', 'FNR', 'brier', 'log_loss', 'FPR_at_90pct_recall'}
METRICS = ALL + ['ad_' + m for m in ALL]


def per_round(df):
    """(detector, train_on, fold) -> metric, seeds averaged. LR/RF/XGB is the mean of the three classifiers with EQUAL weight
    (seeds first, then classifiers), so that RF and XGBoost do not count five times as much as LR, which runs once."""
    cols = [c for c in df.columns if c in METRICS or c.startswith('FAR_own_twins_')]
    out = df.groupby(['detector', 'train_on', 'fold'])[cols].mean()
    if df.detector.isin(['logreg', 'random_forest', 'xgboost']).any():
        words = out[out.index.get_level_values('detector').isin(['logreg', 'random_forest', 'xgboost'])].groupby(level=['train_on', 'fold']).mean()
        words['detector'] = 'LR/RF/XGB'
        out = pd.concat([out, words.reset_index().set_index(['detector', 'train_on', 'fold'])])
    return out


def ci_half(x):
    """Half-width of the 95% t confidence interval of the mean of x (one value per round)."""
    x = pd.Series(x).dropna()
    return float(student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values (step-up, monotone, capped at 1), same order as p."""
    p = np.asarray(p, float); n = len(p)
    if n == 0: return p
    order = np.argsort(p)
    adj = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(adj, 1.0)
    return out


def family(a, b):
    if 'Real seeds' in a: return 'real seeds vs real'
    if b == 'real': return 'real + twins vs real' if a.startswith('real +') else 'twins vs real'
    if b == 'Real seeds': return 'twins vs real seeds'
    if b == 'real + Real seeds': return 'real + twins vs real + real seeds'
    if '+ agents' in a and 'GPT-5-mini' in b: return 'agent loop vs one prompt'
    if '+ judge' in a and 'GPT-4.1-mini' in b: return 'judge loop vs no judge'
    return 'graph-first vs free-text'


def paired(rounds, det, a, b):
    rows = []
    A, B = rounds.loc[(det, a)], rounds.loc[(det, b)]
    for m in METRICS:
        if m not in A: continue
        d = (A[m] - B[m]).dropna()
        sign = -1 if m.removeprefix('ad_') in LOWER_BETTER else 1
        better = int((sign * d > 0).sum())
        p = wilcoxon(d).pvalue if len(d) > 1 and (d != 0).any() else 1.0
        h = ci_half(d)
        rows.append(dict(detector=det, a=a, b=b, metric=m, mean_a=A[m].mean(), mean_b=B[m].mean(), diff=d.mean(),
                         diff_ci_low=d.mean() - h, diff_ci_high=d.mean() + h,
                         rounds_a_better=better, n_rounds=len(d), p_wilcoxon=p))
    return rows


import glob


def main():
    # fresh runs plus the saved graph-first runs (see import_graph_first.py)
    words = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'words_*.csv')))], ignore_index=True)
    graph = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, 'graph_*.csv')))], ignore_index=True)
    frames = [words, graph]
    rounds = pd.concat([per_round(f) for f in frames])
    rounds.reset_index().to_csv(os.path.join(R, 'per_round.csv'), index=False)

    summary = rounds.groupby(['detector', 'train_on']).mean()
    summary.reset_index().to_csv(os.path.join(R, 'summary.csv'), index=False)
    rounds.groupby(['detector', 'train_on']).agg(ci_half).reset_index().to_csv(os.path.join(R, 'summary_ci.csv'), index=False)

    gens = sorted({t for t in summary.index.get_level_values(1) if t != 'real' and not t.startswith('real +')})
    tests = []
    for det in summary.index.get_level_values(0).unique():
        have = set(summary.loc[det].index)
        for g in gens:
            if g in have: tests += paired(rounds, det, g, 'real')
            if g != 'Real seeds' and {g, 'Real seeds'} <= have:       # same windows, size and attack share as the twins
                tests += paired(rounds, det, g, 'Real seeds')
                tests += paired(rounds, det, f'real + {g}', 'real + Real seeds')
            if f'real + {g}' in have: tests += paired(rounds, det, f'real + {g}', 'real')
        if {'GPT-4.1-mini graph-first', 'GPT-4.1-mini'} <= have:
            tests += paired(rounds, det, 'GPT-4.1-mini graph-first', 'GPT-4.1-mini')
            tests += paired(rounds, det, 'real + GPT-4.1-mini graph-first', 'real + GPT-4.1-mini')
        if {'GPT-4.1-mini + judge', 'GPT-4.1-mini'} <= have:
            tests += paired(rounds, det, 'GPT-4.1-mini + judge', 'GPT-4.1-mini')
            tests += paired(rounds, det, 'real + GPT-4.1-mini + judge', 'real + GPT-4.1-mini')
        for ag in ('GPT-5-mini + agents', 'GPT-5-mini + agents 2'):           # one and two rounds of the agent loop
            if {ag, 'GPT-5-mini'} <= have:
                tests += paired(rounds, det, ag, 'GPT-5-mini')
                tests += paired(rounds, det, f'real + {ag}', 'real + GPT-5-mini')
    tests = pd.DataFrame(tests)
    tests['family'] = [family(a, b) for a, b in zip(tests.a, tests.b)]
    tests['p_bh'] = tests.groupby(['detector', 'metric', 'family']).p_wilcoxon.transform(lambda p: bh_adjust(p.values))
    tests.to_csv(os.path.join(R, 'paired_tests.csv'), index=False)

    # short readable view
    show = ['AUROC', 'AUPRC', 'F1', 'precision', 'recall', 'MCC', 'balanced_accuracy', 'accuracy', 'recall_at_1pct_FPR', 'FPR', 'ad_AUPRC']
    pd.set_option('display.width', 250)
    for det in ['LR/RF/XGB', 'logreg', 'random_forest', 'xgboost', 'graph']:
        if det in summary.index.get_level_values(0):
            print(f'\n== {det} (mean of six rounds) ==')
            print(summary.loc[det][[c for c in show if c in summary]].round(3).to_string())
    key = tests[tests.metric.isin(['AUPRC', 'F1', 'MCC', 'recall', 'precision', 'FPR', 'AUROC']) & tests.a.str.startswith('real +')]
    print('\n== real + twins vs real ==')
    print(key[['detector', 'a', 'metric', 'mean_a', 'mean_b', 'diff', 'diff_ci_low', 'diff_ci_high', 'rounds_a_better', 'p_wilcoxon']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
