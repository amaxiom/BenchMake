"""Input containers for each data type, input checks, and the internal guards.

Containers: a DataFrame or a 1-D array must give the same split as the plain
NumPy array it holds. Input checks: malformed X or y raises a clear error.
Guards: the internal helpers refuse types and states that partition never
passes them, so a later change that does pass one fails loudly. 
"""

import sys

import numpy as np
import pandas as pd
import pytest

from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]


def _data(n=50, d=4, seed=17):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), np.arange(n)


@pytest.fixture
def bm(monkeypatch):
    monkeypatch.setattr(mod, "gpu_available", False)
    return BenchMake(n_jobs=1)


# --- Containers give the same split as the array they hold -------------------


@pytest.mark.parametrize("data_type", ["image", "signal", "graph"])
def test_dataframe_gives_the_same_split_as_its_array(bm, data_type):
    X, y = _data()
    frame = pd.DataFrame(X, columns=[f"c{j}" for j in range(X.shape[1])])
    from_array = bm.partition(X, y, test_size=0.2, data_type=data_type, return_indices=True)
    from_frame = bm.partition(frame, y, test_size=0.2, data_type=data_type, return_indices=True)
    assert from_frame == from_array


def test_one_dimensional_signal_is_one_feature(bm):
    X, y = _data(d=1)
    flat = bm.partition(X[:, 0], y, test_size=0.2, data_type="signal", return_indices=True)
    column = bm.partition(X, y, test_size=0.2, data_type="signal", return_indices=True)
    assert flat == column


def test_archetypal_analysis_accepts_a_dataframe(bm):
    X, _ = _data(n=30, d=3)
    from_array = bm._perform_archetypal_analysis(X, 0.2, 6, 100, use_gpu=False)
    from_frame = bm._perform_archetypal_analysis(pd.DataFrame(X), 0.2, 6, 100, use_gpu=False)
    assert np.array_equal(from_array[0], from_frame[0]) and from_array[1] == from_frame[1]


def test_sequential_series_gives_the_same_split_as_its_list(bm):
    strings = ["ab" * (i % 7 + 1) + "c" * (i % 5) for i in range(40)]
    y = np.arange(40)
    from_list = bm._partition_sequential(strings, y, 0.2, True)
    from_series = bm._partition_sequential(pd.Series(strings), y, 0.2, True)
    assert from_series == from_list


# --- Input checks -------------------------------------------------------------


def test_zero_dimensional_x_is_rejected(bm):
    with pytest.raises(ValueError, match="at least one dimension"):
        bm.partition(np.array(1.0), None)


def test_zero_dimensional_y_is_rejected(bm):
    X, _ = _data()
    with pytest.raises(ValueError, match="y must have at least one dimension"):
        bm.partition(X, np.array(1.0))


def test_tuple_x_is_rejected_for_numeric_data(bm):
    with pytest.raises(TypeError, match="tuple only for sequential"):
        bm.partition(((0.1, 0.2), (0.3, 0.4), (0.5, 0.6)), None)


def test_x_without_features_is_rejected(bm):
    with pytest.raises(ValueError, match="at least one feature"):
        bm.partition(np.empty((10, 0), dtype=np.float32), None)


@pytest.mark.parametrize("data_type", ["image", "graph"])
def test_one_dimensional_image_or_graph_is_rejected(bm, data_type):
    X, _ = _data()
    with pytest.raises(ValueError, match=f"{data_type} X must have at least 2 dimensions"):
        bm.partition(X[:, 0], None, data_type=data_type)


def test_non_numeric_array_is_rejected_without_column_names(bm):
    X = np.array([["a", "b"], ["c", "d"], ["e", "f"]])
    with pytest.raises(ValueError, match=r"X contains non-numeric values\. Encode"):
        bm.partition(X, None)


# --- Internal guards ------------------------------------------------------------


def test_image_partition_refuses_one_dimensional_input(bm):
    X, y = _data()
    with pytest.raises(ValueError, match="Unsupported image data shape"):
        bm._partition_image(X[:, 0], y, 0.2, True)


def test_sequential_partition_refuses_an_array(bm):
    with pytest.raises(ValueError, match="must be a list or Series"):
        bm._partition_sequential(np.array(["ab", "cd", "ef"]), None, 0.2, True)


def test_get_row_reads_each_container(bm):
    X, _ = _data(n=5, d=3)
    assert np.array_equal(bm._get_row(pd.DataFrame(X), 2), X[2])
    assert bm._get_row(pd.Series(["a", "b", "c"]), 1) == "b"
    assert np.array_equal(bm._get_row(X, 4), X[4])
    assert bm._get_row([[1.0], [2.0]], 1) == [2.0]
    with pytest.raises(TypeError, match="Unsupported type for X"):
        bm._get_row({"a": 1}, 0)


def test_row_to_bytes_for_each_kind_of_row(bm):
    assert bm._row_to_bytes("abc") == b"abc"
    assert bm._row_to_bytes([1.0, 2.0]) == np.array([1.0, 2.0], dtype=np.float32).tobytes()
    ragged = [[1.0, 2.0], [3.0]]  # cannot become a float array: hashed as text
    assert bm._row_to_bytes(ragged) == str(ragged).encode("utf-8")
    assert bm._row_to_bytes(7) == b"7"


def test_reindex_data_for_each_container(bm):
    frame = pd.DataFrame({"a": [10, 11, 12]}, index=[5, 6, 7])
    out = bm._reindex_data(frame, [2, 0])
    assert out["a"].tolist() == [12, 10] and out.index.tolist() == [0, 1]
    assert bm._reindex_data(pd.Series([1, 2, 3]), [1]).tolist() == [2]
    assert bm._reindex_data(np.array([4, 5, 6]), [0, 2]).tolist() == [4, 6]
    assert bm._reindex_data(["x", "y", "z"], [2]) == ["z"]
    with pytest.raises(TypeError, match="Unsupported data type in _reindex_data"):
        bm._reindex_data({"a": 1}, [0])


def test_split_data_refuses_an_empty_test_or_train_set(bm):
    X = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="No instances selected for the test set"):
        bm._split_data(X, None, [], True)
    with pytest.raises(ValueError, match="No instances left for the training set"):
        bm._split_data(X, None, [0, 1, 2, 3], True)


def test_split_data_maps_positions_through_the_order_only_when_given(bm):
    X = np.zeros((5, 2), dtype=np.float32)
    assert bm._split_data(X, None, [3, 1], True) == ([0, 2, 4], [1, 3])
    order = np.array([2, 0, 1, 4, 3])  # hash-ordered position i holds input row order[i]
    assert bm._split_data(X, None, [3, 1], True, order=order) == ([1, 2, 3], [0, 4])
