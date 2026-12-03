"""BenchMake must not touch the caller's global random state (B1)."""

import subprocess
import sys

import numpy as np
import pytest

from benchmake import BenchMake


def _data():
    rng = np.random.default_rng(0)
    return rng.random((80, 4)).astype(np.float32), np.arange(80)


@pytest.mark.parametrize("seed", [7, 123456])
def test_partition_leaves_global_numpy_rng_untouched(seed):
    X, y = _data()
    np.random.seed(seed)
    expected = np.random.rand(3)
    np.random.seed(seed)
    BenchMake(n_jobs=1).partition(X, y, test_size=0.2, return_indices=True)
    assert np.array_equal(np.random.rand(3), expected)


def test_import_leaves_global_numpy_rng_untouched():
    code = (
        "import numpy as np\n"
        "np.random.seed(7); a = np.random.rand()\n"
        "np.random.seed(7)\n"
        "import benchmake\n"
        "assert np.random.rand() == a\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_partition_leaves_global_cupy_rng_untouched():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("no CUDA device")
    X, y = _data()
    cp.random.seed(7)
    expected = cp.random.rand(3).get()
    cp.random.seed(7)
    BenchMake(n_jobs=1).partition(X, y, test_size=0.2, return_indices=True)
    assert np.array_equal(cp.random.rand(3).get(), expected)
