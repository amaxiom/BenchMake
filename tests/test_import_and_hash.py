"""Import is silent, fallbacks warn (R2), and hashing works on FIPS builds (R3)."""

import hashlib
import subprocess
import sys
import types

import numpy as np
import pytest

from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]


def _data():
    rng = np.random.default_rng(5)
    return rng.random((50, 4)).astype(np.float32), np.arange(50)


@pytest.mark.parametrize(
    "prelude",
    ["", "import sys; sys.modules['cupy'] = None\n"],
    ids=["environment_default", "cupy_missing"],
)
def test_import_prints_nothing_to_stdout(prelude):
    code = prelude + "import benchmake\n"
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert done.stdout == ""


def _low_memory_cupy():
    runtime = types.SimpleNamespace(memGetInfo=lambda: (1, 0, 0))
    memory = types.SimpleNamespace(OutOfMemoryError=MemoryError)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime, memory=memory))


def test_memory_fallback_warns_and_prints_nothing(monkeypatch, capsys):
    monkeypatch.setattr(mod, "cp", _low_memory_cupy())
    monkeypatch.setattr(mod, "gpu_available", True)
    X, y = _data()
    with pytest.warns(RuntimeWarning, match="GPU memory"):
        BenchMake(n_jobs=1).partition(X, y, return_indices=True)
    assert capsys.readouterr().out == ""


def test_no_warning_without_a_fallback(monkeypatch, recwarn):
    monkeypatch.setattr(mod, "gpu_available", False)
    X, y = _data()
    BenchMake(n_jobs=1).partition(X, y, return_indices=True)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_gpu_out_of_memory_in_distances_warns_and_matches_cpu(monkeypatch, capsys):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0 or not mod.gpu_available:
        pytest.skip("no usable CUDA device")
    X, _ = _data()
    H = X[:5]

    def out_of_memory(*args, **kwargs):
        raise cp.cuda.memory.OutOfMemoryError(1024, 1024)

    bm = BenchMake(n_jobs=1)
    expected = bm._compute_distances_cpu_batched(X, H, 100)
    with monkeypatch.context() as patch:
        patch.setattr(cp.linalg, "norm", out_of_memory)
        with pytest.warns(RuntimeWarning, match="GPU out of memory"):
            got = bm._compute_distances_gpu_batched(X, H, 100)
    assert np.array_equal(got, expected)
    assert capsys.readouterr().out == ""


def test_md5_is_declared_not_for_security(monkeypatch):
    real_md5 = hashlib.md5
    flags = []

    def spy(*args, **kwargs):
        flags.append(kwargs.get("usedforsecurity"))
        return real_md5(*args, **kwargs)

    monkeypatch.setattr(mod.hashlib, "md5", spy)
    X, y = _data()
    BenchMake(n_jobs=1).partition(X, y, return_indices=True)
    assert len(flags) == len(X)
    assert all(flag is False for flag in flags)


def test_digest_is_unchanged_by_the_flag():
    payload = np.arange(8, dtype=np.float32).tobytes()
    assert (
        hashlib.md5(payload, usedforsecurity=False).hexdigest()
        == hashlib.md5(payload).hexdigest()
    )
