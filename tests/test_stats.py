"""evaluation/summarize.py: confidence intervals, Benjamini-Hochberg, test families."""
import numpy as np, pytest
from scipy.stats import wilcoxon
from summarize import bh_adjust, ci_half, family


def test_bh_by_hand():
    # sorted p: .005 .01 .03 .04 -> times 4/rank: .02 .02 .04 .04
    assert np.allclose(bh_adjust([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02])


def test_bh_never_below_raw_and_capped():
    p = np.array([0.031, 0.031, 0.031, 0.9, 0.5])
    a = bh_adjust(p)
    assert (a >= p - 1e-12).all() and (a <= 1).all()


def test_bh_all_equal_stays_equal():
    # every generator loses all six rounds -> all p = 0.031, and BH leaves them at 0.031
    assert np.allclose(bh_adjust([0.03125] * 5), 0.03125)


def test_smallest_wilcoxon_p_with_six_rounds():
    assert wilcoxon([1, 2, 3, 4, 5, 6]).pvalue == pytest.approx(0.03125)


def test_ci_half_matches_t_interval():
    x = [0.7, 0.8, 0.75, 0.85, 0.9, 0.8]
    assert ci_half(x) == pytest.approx(2.5706 * np.std(x, ddof=1) / np.sqrt(6), rel=1e-3)


def test_families():
    assert family('GPT-4.1', 'real') == 'twins vs real'
    assert family('real + GPT-4.1', 'real') == 'real + twins vs real'
    assert family('GPT-4.1-mini graph-first', 'GPT-4.1-mini') == 'graph-first vs free-text'
