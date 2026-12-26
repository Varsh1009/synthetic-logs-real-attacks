"""Shared fixtures. Tests that need the ATLASv2 windows or twin files skip when those files are absent,
so the pure-code tests still run on a fresh clone."""
import os, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'evaluation'), os.path.join(ROOT, 'structure_aware')]
TWINS_DIR = os.path.expanduser(os.environ.get('TWINS_DIR', '~/Desktop/synthlogs_twins'))


@pytest.fixture(scope='session')
def windows():
    import common as C
    if not os.path.exists(C.WINDOWS):
        pytest.skip(f'windows file not found: {C.WINDOWS}')
    return C.load_real()


@pytest.fixture(scope='session')
def twins(windows):
    import pandas as pd, common as C
    out = {}
    for name, d in [('Mistral 7B', 'mistral_7b'), ('Qwen 2.5 7B', 'qwen2.5_7b'), ('GPT-4.1-mini', 'gpt-4.1-mini'),
                    ('GPT-4.1', 'gpt-4.1'), ('Qwen 2.5 72B', 'qwen2.5_72b')]:
        p = os.path.join(TWINS_DIR, d, 'twins.jsonl')
        if os.path.exists(p):
            out[name] = C.twins_to_windows(pd.read_json(p, lines=True), name, windows)
    if not out:
        pytest.skip(f'no twin files under {TWINS_DIR}')
    return out
