"""
Regression tests for BenchMake 1.1.3.

Before 1.1.3, partition(..., return_indices=True) returned positions in the
internal hash-sorted order rather than positions in the caller's data, so
X[test_indices] was not the archetypal test set. The sequential path also
hashed its strings a second time and could misalign X and y.
"""

import numpy as np
import pandas as pd

from benchmake import BenchMake


def _split(X, y, data_type="tabular"):
    bm = BenchMake(n_jobs=1)
    train_idx, test_idx = bm.partition(X, y, test_size=0.2, data_type=data_type, return_indices=True)
    X_train, X_test, y_train, y_test = bm.partition(X, y, test_size=0.2, data_type=data_type, return_indices=False)
    return train_idx, test_idx, X_train, X_test, y_train, y_test


def test_tabular_indices_select_the_returned_rows():
    rng = np.random.default_rng(0)
    X = rng.random((60, 4)).astype(np.float32)
    y = np.arange(60)  # y records each row's original position
    train_idx, test_idx, _, X_test, _, y_test = _split(X, y)
    assert sorted(test_idx) == sorted(int(v) for v in y_test)
    assert np.array_equal(np.sort(X[test_idx], axis=0), np.sort(X_test, axis=0))
    assert sorted(train_idx + test_idx) == list(range(60))


def test_indices_do_not_depend_on_row_order():
    rng = np.random.default_rng(1)
    X = rng.random((50, 3)).astype(np.float32)
    y = np.arange(50)
    perm = rng.permutation(50)
    _, test_a, *_ = _split(X, y)
    _, test_b, *_ = _split(X[perm], y[perm])
    # The same original rows are chosen whatever order they arrive in.
    assert sorted(test_a) == sorted(int(perm[i]) for i in test_b)


def test_dataframe_input():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.random((40, 3)), columns=list("abc"))
    y = pd.Series(np.arange(40))
    _, test_idx, _, _, _, y_test = _split(X, y)
    assert sorted(test_idx) == sorted(y_test.tolist())


def test_sequential_strings_stay_aligned_with_y():
    words = [f"seq{'ACGT'[i % 4]}{i:03d}{'T' * (i % 5)}" for i in range(40)]
    y = np.arange(40)
    _, test_idx, _, X_test, _, y_test = _split(words, y, data_type="sequential")
    # Each returned string must be the one whose y came with it.
    assert [words[int(v)] for v in y_test] == list(X_test)
    assert sorted(test_idx) == sorted(int(v) for v in y_test)
