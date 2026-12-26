"""evaluation/metrics.py: every reported score on small cases whose answer is known by hand."""
import numpy as np, pytest
from metrics import all_metrics, ALL


def test_perfect_detector():
    y = [0, 0, 0, 1, 1]; s = [0.1, 0.2, 0.3, 0.9, 0.8]
    m = all_metrics(y, s, 0.5)
    assert m['AUROC'] == 1 and m['AUPRC'] == 1
    assert m['F1'] == 1 and m['MCC'] == 1 and m['kappa'] == 1
    assert m['FPR'] == 0 and m['FNR'] == 0 and m['recall_at_1pct_FPR'] == 1


def test_confusion_counts_by_hand():
    # threshold 0.5: TP=1 (0.9), FN=1 (0.4), FP=1 (0.7), TN=2
    y = [1, 1, 0, 0, 0]; s = [0.9, 0.4, 0.7, 0.1, 0.2]
    m = all_metrics(y, s, 0.5)
    assert (m['TP'], m['FN'], m['FP'], m['TN']) == (1, 1, 1, 2)
    assert m['precision'] == pytest.approx(0.5) and m['recall'] == pytest.approx(0.5)
    assert m['FPR'] == pytest.approx(1 / 3) and m['accuracy'] == pytest.approx(0.6)
    assert m['F1'] == pytest.approx(0.5)


def test_auprc_of_constant_score_is_attack_rate():
    # a detector that gives every window the same score is the 'no skill' baseline: AUPRC = share of attacks
    y = np.r_[np.ones(3), np.zeros(97)]
    m = all_metrics(y, np.full(100, 0.3), 0.5)
    assert m['AUPRC'] == pytest.approx(0.03) and m['AUROC'] == pytest.approx(0.5)


def test_attacks_caught_counts_runs_not_windows():
    y = [1, 1, 1, 0, 0]; s = [0.9, 0.1, 0.1, 0.0, 0.0]
    runs = ['a', 'a', 'b', None, None]          # run a has one flagged window, run b none
    assert all_metrics(y, s, 0.5, runs)['attacks_caught'] == pytest.approx(0.5)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        all_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5)


def test_metric_list_has_no_duplicates():
    assert len(ALL) == len(set(ALL)) == 21
