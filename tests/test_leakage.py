"""No test window, and no twin of a test window, ever reaches training. Needs the ATLASv2 windows file."""
import common as C


def _day(window_id):
    return window_id.split('_')[-2]          # ..._0718_1342 -> 0718


def test_real_train_and_test_are_disjoint(windows):
    for g in C.FOLDS:
        tr, te = C.real_fold(windows, g)
        assert not set(tr.window_id) & set(te.window_id), g


def test_held_out_exploit_never_in_real_training(windows):
    for g in C.FOLDS:
        tr, _ = C.real_fold(windows, g)
        assert not ((tr.y == 1) & (tr.cve_group == g)).any(), g


def test_normal_test_days_are_july_18_and_19(windows):
    test_normal = windows[windows.in_B & (windows.benign_split == 'test')]
    assert set(map(_day, test_normal.window_id)) <= {'0718', '0719'}
    train_normal = windows[windows.in_B & (windows.benign_split == 'train')]
    assert set(map(_day, train_normal.window_id)) <= {'0715', '0716', '0717'}


def test_no_twin_of_a_test_window_in_training(windows, twins):
    for g in C.FOLDS:
        tr_real, te = C.real_fold(windows, g)
        test_ids = set(te.window_id)
        for name, syn in C.train_sets(g, tr_real, twins).items():
            if name == 'real': continue
            if 'seed_id' in syn:
                leaked = set(syn.seed_id.dropna()) & test_ids
                assert not leaked, f'{g} {name}: {sorted(leaked)[:3]}'


def test_rq4_heldout_twins_never_trained_on(windows, twins):
    for g in C.FOLDS:
        tr_real, _ = C.real_fold(windows, g)
        for name, syn in C.train_sets(g, tr_real, twins).items():
            if name == 'real': continue
            assert not (syn.benign_split == 'rq4_heldout').any(), f'{g} {name}'
