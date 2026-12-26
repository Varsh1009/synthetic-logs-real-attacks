"""RQ2 helpers in structure_aware/common.py."""
import numpy as np
from common import attack_chain, jac


def test_attack_chain_keeps_only_attack_creates():
    rows = [dict(parent='c:\\a\\winword.exe', process='c:\\x\\eqnedt32.exe', label='attack', event='process_create'),
            dict(parent='c:\\a\\winword.exe', process='c:\\x\\eqnedt32.exe', label='attack', event='process_terminate'),
            dict(parent='c:\\a\\explorer.exe', process='c:\\x\\notepad.exe', label='benign', event='process_create')]
    assert attack_chain(rows) == {'winword.exe>eqnedt32.exe'}


def test_jaccard():
    assert jac({'a', 'b'}, {'b', 'c'}) == 1 / 3
    assert jac({'a'}, {'a'}) == 1
    assert np.isnan(jac(set(), set()))
