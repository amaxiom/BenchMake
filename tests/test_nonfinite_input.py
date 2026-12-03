"""NaN or infinity in X raises instead of giving a meaningless split (B6)."""

import numpy as np
import pandas as pd
import pytest

from benchmake import BenchMake


def _data():
    rng = np.random.default_rng(0)
    return rng.random((40, 5)), np.arange(40)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("data_type", ["tabular", "image", "signal", "graph"])
def test_non_finite_cell_raises_with_count_and_position(bad, data_type):
    X, y = _data()
    X[3, 2] = bad
    with pytest.raises(ValueError, match=r"X contains 1 non-finite.*\(3, 2\)"):
        BenchMake(n_jobs=1).partition(X, y, data_type=data_type, return_indices=True)


def test_count_and_first_position_with_several_cells():
    X, y = _data()
    X[7, 1] = np.nan
    X[5, 4] = np.inf
    X[30, 0] = np.nan
    with pytest.raises(ValueError, match=r"X contains 3 non-finite.*\(5, 4\)"):
        BenchMake(n_jobs=1).partition(X, y, return_indices=True)


@pytest.mark.parametrize("convert", [pd.DataFrame, lambda a: a.tolist()])
def test_dataframe_and_list_input_are_checked(convert):
    X, y = _data()
    X[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        BenchMake(n_jobs=1).partition(convert(X), y, return_indices=True)


def test_shaped_input_reports_the_full_position():
    rng = np.random.default_rng(1)
    X = rng.random((20, 4, 2))
    X[6, 3, 1] = np.nan
    with pytest.raises(ValueError, match=r"\(6, 3, 1\)"):
        BenchMake(n_jobs=1).partition(X, np.arange(20), data_type="image")


def test_value_beyond_float32_range_raises():
    X, y = _data()
    X[3, 2] = 1e300  # finite in float64, infinite in the float32 the method uses
    with pytest.raises(ValueError, match="after conversion"):
        BenchMake(n_jobs=1).partition(X, y, return_indices=True)
