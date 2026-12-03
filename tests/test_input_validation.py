"""partition validates its inputs and names the argument at fault (B5, I2 to I9)."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from benchmake import BenchMake

NUMPY_2 = np.lib.NumpyVersion(np.__version__) >= "2.0.0"


def _bm():
    return BenchMake(n_jobs=1)


def _data(n=30, d=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), np.arange(n)


# --- B5: test_size ---


@pytest.mark.parametrize(
    "test_size", [0, 0.0, -0.2, 1, 1.0, 1.5, 20, float("nan"), float("inf"), Decimal("NaN")]
)
def test_out_of_range_test_size_raises(test_size):
    X, y = _data()
    with pytest.raises(ValueError, match="test_size"):
        _bm().partition(X, y, test_size=test_size, return_indices=True)


@pytest.mark.parametrize("test_size", ["0.2", None, [0.2], np.array([0.2]), True, False])
def test_non_numeric_test_size_raises(test_size):
    X, y = _data()
    with pytest.raises(TypeError, match="test_size"):
        _bm().partition(X, y, test_size=test_size, return_indices=True)


@pytest.mark.parametrize(
    "test_size",
    [Fraction(1, 5), Decimal("0.2"), np.float32(0.2), np.float64(0.2), np.array(0.2)],
)
def test_real_number_types_stay_valid(test_size):
    X, y = _data()
    # Before NumPy 2, n * np.float32 promotes to float64, so the count follows float(test_size).
    reference = float(test_size) if isinstance(test_size, np.float32) and not NUMPY_2 else 0.2
    _, expected = _bm().partition(X, y, test_size=reference, return_indices=True)
    _, got = _bm().partition(X, y, test_size=test_size, return_indices=True)
    assert got == expected


def test_test_size_type_is_not_coerced():
    # On NumPy 2, float32(0.07) * 100 rounds to exactly 7, while float(float32(0.07)) * 100
    # is above 7. NumPy 1 promotes the product to float64, which gives 8.
    X, y = _data(n=100)
    _, test = _bm().partition(X, y, test_size=np.float32(0.07), return_indices=True)
    assert len(test) == (7 if NUMPY_2 else 8)


# --- I2: list input for image and graph ---


@pytest.mark.parametrize("data_type", ["image", "graph"])
def test_list_input_matches_array_input(data_type):
    rng = np.random.default_rng(1)
    X = rng.random((30, 4, 2))
    y = np.arange(30)
    _, expected = _bm().partition(X, y, data_type=data_type, return_indices=True)
    _, got = _bm().partition(X.tolist(), y, data_type=data_type, return_indices=True)
    assert got == expected
    X_train, X_test, _, _ = _bm().partition(X.tolist(), y, data_type=data_type)
    assert X_train.shape == (24, 8) and X_test.shape == (6, 8)


@pytest.mark.parametrize("data_type", ["tabular", "signal"])
def test_list_input_keeps_returning_lists(data_type):
    X, y = _data()
    X_train, X_test, _, _ = _bm().partition(X.tolist(), y.tolist(), data_type=data_type)
    assert isinstance(X_train, list) and isinstance(X_test, list)


def test_ragged_list_raises():
    with pytest.raises(ValueError, match="X must be rectangular"):
        _bm().partition([[1.0, 2.0], [3.0]], [0, 1], data_type="graph")


# --- I3: sequential containers ---


WORDS = [f"seq{'ACGT'[i % 4]}{i:03d}{'T' * (i % 5)}" for i in range(40)]


@pytest.mark.parametrize(
    "convert", [tuple, np.array, pd.Series, lambda w: np.array(w, dtype=object)]
)
def test_sequential_accepts_any_string_sequence(convert):
    y = np.arange(40)
    _, expected = _bm().partition(WORDS, y, data_type="sequential", return_indices=True)
    _, got = _bm().partition(convert(WORDS), y, data_type="sequential", return_indices=True)
    assert got == expected


def test_sequential_bytes_stay_valid():
    y = np.arange(40)
    _, expected = _bm().partition(WORDS, y, data_type="sequential", return_indices=True)
    encoded = [w.encode("ascii") for w in WORDS]
    _, got = _bm().partition(encoded, y, data_type="sequential", return_indices=True)
    assert got == expected


@pytest.mark.parametrize("bad", [None, 3, 1.5, float("nan")])
def test_sequential_non_string_entry_raises(bad):
    words = list(WORDS)
    words[7] = bad
    with pytest.raises(TypeError, match="entry 7"):
        _bm().partition(words, np.arange(40), data_type="sequential")


def test_sequential_two_dimensional_array_raises():
    with pytest.raises(ValueError, match="Sequential X"):
        _bm().partition(np.array([["AC", "GT"]] * 10), np.arange(10), data_type="sequential")


# --- I4: y=None ---


@pytest.mark.parametrize("data_type", ["tabular", "image", "signal", "graph"])
def test_y_none_returns_none_labels(data_type):
    X, y = _data()
    X_train, X_test, y_train, y_test = _bm().partition(X, None, data_type=data_type)
    assert y_train is None and y_test is None
    X_train_ref, X_test_ref, _, _ = _bm().partition(X, y, data_type=data_type)
    assert np.array_equal(X_train, X_train_ref) and np.array_equal(X_test, X_test_ref)


def test_y_none_with_indices_and_sequences():
    X, y = _data()
    assert _bm().partition(X, None, return_indices=True) == _bm().partition(X, y, return_indices=True)
    *_, y_train, y_test = _bm().partition(WORDS, None, data_type="sequential")
    assert y_train is None and y_test is None


# --- I5: lengths ---


@pytest.mark.parametrize("y", [np.arange(25), list(range(35)), pd.Series(np.arange(5))])
def test_mismatched_lengths_raise(y):
    X, _ = _data()
    with pytest.raises(ValueError, match="same number of rows"):
        _bm().partition(X, y)


def test_unsupported_y_type_raises():
    X, _ = _data()
    with pytest.raises(TypeError, match="y must be"):
        _bm().partition(X, tuple(range(30)))


@pytest.mark.parametrize("X", [None, 5, {"a": 1}])
def test_unsupported_x_type_raises(X):
    with pytest.raises(TypeError, match="X must be"):
        _bm().partition(X, [0, 1])


def test_empty_x_raises():
    with pytest.raises(ValueError, match="X is empty"):
        _bm().partition(np.empty((0, 3)), np.empty(0))


# --- I6: 1-D tabular ---


@pytest.mark.parametrize("convert", [lambda v: v, list, pd.Series])
def test_one_dimensional_tabular_is_one_feature(convert):
    X, y = _data(d=1)
    _, expected = _bm().partition(X, y, return_indices=True)
    _, got = _bm().partition(convert(X.ravel()), y, return_indices=True)
    assert got == expected


def test_three_dimensional_tabular_raises():
    with pytest.raises(ValueError, match="tabular X"):
        _bm().partition(np.zeros((10, 2, 2)), np.arange(10))


# --- I7: non-numeric data ---


def test_string_column_is_named():
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, 5], "colour": list("vwxyz")})
    with pytest.raises(ValueError, match=r"colour.*[Ee]ncode"):
        _bm().partition(X, list(range(5)), return_indices=True)


def test_numeric_strings_stay_valid():
    numeric = pd.DataFrame({"a": [1.5, 2, 3, 4, 5, 6], "b": [6.0, 5, 4, 3, 2, 1]})
    as_text = numeric.assign(a=["1.5", "2", "3", "4", "5", "6"])
    y = np.arange(6)
    assert _bm().partition(as_text, y, return_indices=True) == _bm().partition(
        numeric, y, return_indices=True
    )


# --- I8: n_jobs ---


def test_n_jobs_none_means_one():
    X, y = _data()
    bm = BenchMake(n_jobs=None)
    assert bm.n_jobs == 1
    assert bm.partition(X, y, return_indices=True) == _bm().partition(X, y, return_indices=True)


def test_n_jobs_set_to_none_after_construction():
    X, y = _data()
    bm = _bm()
    bm.n_jobs = None
    assert bm.partition(X, y, return_indices=True) == _bm().partition(X, y, return_indices=True)


@pytest.mark.parametrize("n_jobs", ["2", 2.0, True])
def test_non_integer_n_jobs_raises(n_jobs):
    with pytest.raises(TypeError, match="n_jobs"):
        BenchMake(n_jobs=n_jobs)


def test_zero_n_jobs_raises():
    with pytest.raises(ValueError, match="n_jobs"):
        BenchMake(n_jobs=0)


def test_numpy_integer_n_jobs_is_accepted():
    assert BenchMake(n_jobs=np.int64(2)).n_jobs == 2


# --- I9: data_type ---


@pytest.mark.parametrize("data_type", ["text", None, 3, ["tabular"]])
def test_unknown_data_type_lists_allowed_values(data_type):
    X, y = _data()
    with pytest.raises(ValueError, match="data_type.*tabular.*image.*sequential.*signal.*graph"):
        _bm().partition(X, y, data_type=data_type)


# --- Order of the checks ---


def test_checks_run_in_the_documented_order():
    X = pd.DataFrame({"a": list("vwxyz")})
    with pytest.raises(ValueError, match="data_type"):
        _bm().partition(X, [0], test_size=5, data_type="text")
    with pytest.raises(ValueError, match="same number of rows"):
        _bm().partition(X, [0], test_size=5)
    with pytest.raises(ValueError, match="test_size"):
        _bm().partition(X, list(range(5)), test_size=5)
    with pytest.raises(ValueError, match="non-numeric"):
        _bm().partition(X, list(range(5)), test_size=0.2)
