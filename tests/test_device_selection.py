"""The device is decided per call (B2) and GPU memory errors fall back cleanly (B3)."""

import inspect
import sys
import types

import numpy as np
import pytest

from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]

# The fallback warnings themselves are tested in test_import_and_hash.py.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Estimated GPU memory:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:GPU out of memory:RuntimeWarning"),
]


class _FakeOOM(Exception):
    pass


def _fake_cupy(free_bytes):
    """Just enough of CuPy for the memory check, with adjustable free memory."""
    state = {"free": free_bytes}
    runtime = types.SimpleNamespace(memGetInfo=lambda: (state["free"], 0, 0))
    memory = types.SimpleNamespace(OutOfMemoryError=_FakeOOM)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime, memory=memory)), state


def _data():
    rng = np.random.default_rng(3)
    return rng.random((60, 4)).astype(np.float32), np.arange(60)


def test_large_dataset_does_not_switch_later_calls_to_cpu(monkeypatch):
    fake, state = _fake_cupy(free_bytes=1)
    monkeypatch.setattr(mod, "cp", fake)
    monkeypatch.setattr(mod, "gpu_available", True)
    gpu_calls = []

    def fake_gpu_nmf(self, X):
        gpu_calls.append("nmf")
        return self._fit_transform_cpu(X)

    def fake_gpu_distances(self, X_scaled, H_sorted, batch_size=1000):
        gpu_calls.append("distances")
        return self._compute_distances_cpu_batched(X_scaled, H_sorted, batch_size)

    monkeypatch.setattr(mod.NMF, "_fit_transform_gpu", fake_gpu_nmf)
    monkeypatch.setattr(BenchMake, "_compute_distances_gpu_batched", fake_gpu_distances)

    X, y = _data()
    bm = BenchMake(n_jobs=1)
    first = bm.partition(X, y, test_size=0.2, return_indices=True)
    assert gpu_calls == []
    assert mod.gpu_available is True

    state["free"] = 10 ** 12
    second = bm.partition(X, y, test_size=0.2, return_indices=True)
    assert gpu_calls == ["nmf", "distances"]
    assert mod.gpu_available is True
    assert first == second


def test_memory_check_reports_without_changing_module_state(monkeypatch):
    fake, _ = _fake_cupy(free_bytes=1)
    monkeypatch.setattr(mod, "cp", fake)
    monkeypatch.setattr(mod, "gpu_available", True)
    X, _ = _data()
    assert BenchMake(n_jobs=1)._check_gpu_memory(X, 0.2) is False
    assert mod.gpu_available is True


def test_private_cupy_memory_pool_is_not_used():
    assert "_default_memory_pool" not in inspect.getsource(mod).replace(
        "get_default_memory_pool", ""
    )


@pytest.fixture
def real_gpu():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0 or not mod.gpu_available:
        pytest.skip("no usable CUDA device")
    return cp


def _failing_maximum(cp, calls, fail_at=9):
    """cp.maximum that raises a real CuPy out-of-memory error on one call."""
    real_maximum = cp.maximum

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == fail_at:  # inside the iteration loop
            raise cp.cuda.memory.OutOfMemoryError(1024, 1024)
        return real_maximum(*args, **kwargs)

    return failing


def test_oom_during_nmf_iteration_returns_the_cpu_result(real_gpu, monkeypatch):
    cp = real_gpu
    X, _ = _data()
    calls = {"n": 0}
    with monkeypatch.context() as patch:
        patch.setattr(cp, "maximum", _failing_maximum(cp, calls))
        W, H = mod.NMF(n_components=6, max_iter=20).fit_transform(X)
    assert calls["n"] >= 9
    W_cpu, H_cpu = mod.NMF(n_components=6, max_iter=20)._fit_transform_cpu(X)
    assert isinstance(W, np.ndarray) and isinstance(H, np.ndarray)
    assert np.array_equal(W, W_cpu) and np.array_equal(H, H_cpu)


def test_oom_during_partition_still_returns_a_split(real_gpu, monkeypatch):
    cp = real_gpu
    X, y = _data()
    calls = {"n": 0}
    with monkeypatch.context() as patch:
        patch.setattr(cp, "maximum", _failing_maximum(cp, calls))
        train, test = BenchMake(n_jobs=1).partition(X, y, test_size=0.2, return_indices=True)
    assert calls["n"] >= 9
    assert len(test) == 12
    assert sorted(train + test) == list(range(60))
    assert mod.gpu_available is True
