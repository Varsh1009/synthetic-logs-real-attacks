"""Every score we report for a detector, computed in one place.

A detector gives each test window a score s in [0, 1] and a threshold thr (picked on a validation split,
never on the test set). Ranking metrics use s directly; the rest use the yes/no decision s >= thr.

ATLASv2 test folds have very few attack windows next to thousands of normal ones, so accuracy alone is
close to useless (flagging nothing already gets ~99%). We still report it, next to the metrics that
actually move: AUPRC, F1, MCC, recall at a fixed false-alarm rate and the false-alarm rate itself.
"""
import numpy as np, pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, confusion_matrix,
                             matthews_corrcoef, cohen_kappa_score, brier_score_loss, log_loss)

# order used in every table
THRESHOLD_FREE = ['AUROC', 'AUPRC', 'recall_at_1pct_FPR', 'recall_at_0.1pct_FPR', 'FPR_at_90pct_recall', 'brier', 'log_loss']
THRESHOLDED = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'NPV', 'F1', 'F2',
               'MCC', 'kappa', 'G_mean', 'FPR', 'FNR', 'attacks_caught']
ALL = THRESHOLD_FREE + THRESHOLDED


def _div(a, b):
    return float(a) / b if b else 0.0


def all_metrics(y, s, thr, runs=None):
    """y: 0/1 labels, s: scores, thr: decision threshold, runs: attack run id per attack window (optional).

    attacks_caught counts whole attacks, not windows: an attack run counts as caught if at least one of
    its windows is flagged. That is closer to what an analyst cares about.
    """
    y = np.asarray(y).astype(int)
    if len(y) == 0 or y.min() == y.max():
        raise ValueError(f'need both attack and normal windows in the test set, got {len(y)} rows with {y.sum()} attacks')
    s = np.clip(np.nan_to_num(np.asarray(s, float), nan=0.5), 0, 1)
    yh = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, spec = _div(tp, tp + fp), _div(tp, tp + fn), _div(tn, tn + fp)
    out = dict(
        AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
        recall_at_1pct_FPR=float(tpr[fpr <= 0.01].max()) if (fpr <= 0.01).any() else 0.0,
        **{'recall_at_0.1pct_FPR': float(tpr[fpr <= 0.001].max()) if (fpr <= 0.001).any() else 0.0},
        FPR_at_90pct_recall=float(fpr[tpr >= 0.9].min()) if (tpr >= 0.9).any() else np.nan,
        brier=brier_score_loss(y, s), log_loss=log_loss(y, np.clip(s, 1e-6, 1 - 1e-6), labels=[0, 1]),
        accuracy=_div(tp + tn, len(y)), balanced_accuracy=(rec + spec) / 2,
        precision=prec, recall=rec, specificity=spec, NPV=_div(tn, tn + fn),
        F1=_div(2 * prec * rec, prec + rec), F2=_div(5 * prec * rec, 4 * prec + rec),
        MCC=matthews_corrcoef(y, yh) if len(set(yh)) > 1 else 0.0,
        kappa=cohen_kappa_score(y, yh) if len(set(yh)) > 1 else 0.0,
        G_mean=float(np.sqrt(rec * spec)), FPR=1 - spec, FNR=1 - rec,
        TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))
    if runs is not None:
        r = np.asarray(runs)[y == 1]
        out['attacks_caught'] = float(pd.Series(yh[y == 1]).groupby(r).max().mean()) if len(r) else np.nan
    return out
