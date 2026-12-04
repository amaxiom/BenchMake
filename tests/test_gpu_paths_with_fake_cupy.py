"""The GPU code paths, run without a GPU through a NumPy-backed stand-in for CuPy.

The stand-in implements only what BenchMake calls. Arrays it creates are NumPy
arrays with a .get() method, as CuPy arrays have. With the same random draws,
the GPU NMF and distance code must give exactly the CPU results, because both
paths implement the same steps. Tests with a real GPU are in
test_device_selection.py and are skipped without one.  
"""

import importlib.util
import sys
import types

import numpy as np
import pytest

from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]


class _DeviceArray(np.ndarray):
    """A host array standing in for a CuPy array."""

    def get(self):
        return np.array(self)


def _device(a, dtype=None):
    return np.asarray(a, dtype=dtype).view(_DeviceArray)


class _RandomState:
    """CuPy's RandomState interface, drawing NumPy's numbers."""

    def __init__(self, seed):
        self._rng = np.random.RandomState(seed)

    def rand(self, *shape, dtype=np.float64):
        return _device(self._rng.rand(*shape).astype(dtype))


class _FakeOOM(Exception):
    pass


def _numpy_cupy(fail_asarray_at=None, fail_maximum_at=None):
    """The parts of CuPy that BenchMake uses, with optional out-of-memory failures."""
    calls = {"asarray": 0, "maximum": 0, "free": 0}

    def asarray(a, dtype=None):
        calls["asarray"] += 1
        if calls["asarray"] == fail_asarray_at:
            raise _FakeOOM("out of memory")
        return _device(a, dtype)

    def maximum(a, b):
        calls["maximum"] += 1
        if calls["maximum"] == fail_maximum_at:
            raise _FakeOOM("out of memory")
        return _device(np.maximum(a, b))

    def free_all_blocks():
        calls["free"] += 1

    fake = types.SimpleNamespace(
        float32=np.float32,
        newaxis=np.newaxis,
        asarray=asarray,
        maximum=maximum,
        random=types.SimpleNamespace(RandomState=_RandomState),
        linalg=types.SimpleNamespace(norm=lambda *a, **k: _device(np.linalg.norm(*a, **k))),
        get_default_memory_pool=lambda: types.SimpleNamespace(free_all_blocks=free_all_blocks),
        cuda=types.SimpleNamespace(
            memory=types.SimpleNamespace(OutOfMemoryError=_FakeOOM),
            runtime=types.SimpleNamespace(memGetInfo=lambda: (10 ** 12, 10 ** 12)),
        ),
    )
    return fake, calls


def _data(n=60, d=5, seed=21):
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32), np.arange(n)


@pytest.fixture
def fake_gpu(monkeypatch):
    fake, calls = _numpy_cupy()
    monkeypatch.setattr(mod, "cp", fake)
    monkeypatch.setattr(mod, "gpu_available", True)
    return calls


# --- NMF ---------------------------------------------------------------------


def test_gpu_nmf_matches_cpu_nmf_exactly(fake_gpu):
    X, _ = _data()
    nmf = mod.NMF(n_components=7, max_iter=30)
    W_gpu, H_gpu = nmf.fit_transform(X)  # use_gpu=None picks the (stand-in) GPU
    W_cpu, H_cpu = nmf.fit_transform(X, use_gpu=False)
    assert type(W_gpu) is np.ndarray and type(H_gpu) is np.ndarray
    assert W_gpu.dtype == np.float32 and H_gpu.dtype == np.float32
    assert np.array_equal(W_gpu, W_cpu) and np.array_equal(H_gpu, H_cpu)


def test_gpu_nmf_out_of_memory_warns_and_returns_the_cpu_result(monkeypatch):
    fake, calls = _numpy_cupy(fail_maximum_at=5)  # inside the update loop
    monkeypatch.setattr(mod, "cp", fake)
    X, _ = _data()
    nmf = mod.NMF(n_components=7, max_iter=30)
    with pytest.warns(RuntimeWarning, match="GPU out of memory during NMF"):
        W, H = nmf.fit_transform(X, use_gpu=True)
    W_cpu, H_cpu = nmf._fit_transform_cpu(X)
    assert np.array_equal(W, W_cpu) and np.array_equal(H, H_cpu)
    assert calls["free"] == 1


def test_nmf_without_a_device_argument_uses_the_cpu_when_no_gpu(monkeypatch):
    monkeypatch.setattr(mod, "gpu_available", False)
    X, _ = _data()
    nmf = mod.NMF(n_components=4, max_iter=15)
    W, H = nmf.fit_transform(X)
    W_cpu, H_cpu = nmf._fit_transform_cpu(X)
    assert np.array_equal(W, W_cpu) and np.array_equal(H, H_cpu)


# --- Distances ---------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 7, 1000])
def test_gpu_distances_match_cpu_distances_exactly(fake_gpu, batch_size):
    X, _ = _data(n=45, d=6)
    H = (np.random.default_rng(4).random((9, 6)) * 0.1).astype(np.float32)
    bm = BenchMake(n_jobs=1)
    gpu = bm._compute_distances(X, H, batch_size)  # use_gpu=None picks the stand-in
    cpu = bm._compute_distances(X, H, batch_size, use_gpu=False)
    assert type(gpu) is np.ndarray and gpu.dtype == np.float32
    assert np.array_equal(gpu, cpu)
    batches = -(-45 // batch_size)
    assert fake_gpu["free"] == batches + 1  # after each batch, and at the end


@pytest.mark.parametrize("fail_at", [1, 3])  # the archetypes, or a later batch
def test_gpu_distances_out_of_memory_warn_and_return_the_cpu_result(monkeypatch, fail_at):
    fake, calls = _numpy_cupy(fail_asarray_at=fail_at)
    monkeypatch.setattr(mod, "cp", fake)
    X, _ = _data(n=30, d=4)
    H = (np.random.default_rng(8).random((5, 4)) * 0.1).astype(np.float32)
    bm = BenchMake(n_jobs=1)
    with pytest.warns(RuntimeWarning, match="GPU out of memory computing distances"):
        result = bm._compute_distances(X, H, 10, use_gpu=True)
    assert np.array_equal(result, bm._compute_distances_cpu_batched(X, H, 10))
    assert calls["free"] >= 1


# --- Whole partition ---------------------------------------------------------


@pytest.mark.parametrize("data_type", ["tabular", "image", "signal", "graph"])
def test_partition_on_the_stand_in_gpu_equals_the_cpu_partition(monkeypatch, data_type):
    X, y = _data(n=80, d=6, seed=33)
    bm = BenchMake(n_jobs=1)
    monkeypatch.setattr(mod, "gpu_available", False)
    cpu = bm.partition(X, y, test_size=0.2, data_type=data_type, return_indices=True)
    fake, _ = _numpy_cupy()
    monkeypatch.setattr(mod, "cp", fake)
    monkeypatch.setattr(mod, "gpu_available", True)
    gpu = bm.partition(X, y, test_size=0.2, data_type=data_type, return_indices=True)
    assert gpu == cpu


def test_archetypal_analysis_without_a_device_argument_uses_the_cpu_when_no_gpu(monkeypatch):
    monkeypatch.setattr(mod, "gpu_available", False)
    X, _ = _data(n=40, d=3)
    bm = BenchMake(n_jobs=1)
    default = bm._perform_archetypal_analysis(X, 0.2, 8, 100)
    explicit = bm._perform_archetypal_analysis(X, 0.2, 8, 100, use_gpu=False)
    assert np.array_equal(default[0], explicit[0]) and default[1] == explicit[1]


# --- Device detection at import ----------------------------------------------


def _import_with_cupy(monkeypatch, device_count, device_error=False):
    """Run BenchMake.py as a fresh module with a stand-in for CuPy installed."""

    class CUDARuntimeError(Exception):
        pass

    class Device:
        def __init__(self, index):
            self.index = index

        @property
        def compute_capability(self):
            if device_error:
                raise CUDARuntimeError("incompatible device")
            return "86"

    runtime = types.SimpleNamespace(getDeviceCount=lambda: device_count, CUDARuntimeError=CUDARuntimeError)
    cuda = types.ModuleType("cupy.cuda")
    cuda.runtime = runtime
    cuda.Device = Device
    cupy = types.ModuleType("cupy")
    cupy.cuda = cuda
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    spec = importlib.util.spec_from_file_location("_benchmake_import_probe", mod.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh, cupy


def test_import_uses_a_compatible_device(monkeypatch):
    fresh, cupy = _import_with_cupy(monkeypatch, device_count=1)
    assert fresh.gpu_available is True and fresh.cp is cupy
    assert fresh._gpu_usable() is True


def test_import_falls_back_to_cpu_when_the_device_is_incompatible(monkeypatch):
    fresh, _ = _import_with_cupy(monkeypatch, device_count=1, device_error=True)
    assert fresh.gpu_available is False and fresh.cp is None
    assert fresh._gpu_usable() is False


def test_import_falls_back_to_cpu_when_there_is_no_device(monkeypatch):
    fresh, _ = _import_with_cupy(monkeypatch, device_count=0)
    assert fresh.gpu_available is False and fresh.cp is None
    assert fresh._gpu_usable() is False
