"""The distance step has bounded temporaries (P1) and the greedy loop uses a mask (P2)."""

import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]


def _matrices(n=400, k=200, d=64):
    rng = np.random.default_rng(11)
    X = rng.random((n, d)).astype(np.float32)
    H = (rng.random((k, d)) * 0.1).astype(np.float32)
    return X, H


@pytest.mark.parametrize("cap", [1, 1024, 64 * 1024, 1024 * 1024, 3 * 1024 * 1024])
@pytest.mark.parametrize("batch_size", [1, 37, 100, 1000])
def test_capped_distances_equal_uncapped(monkeypatch, cap, batch_size):
    X, H = _matrices(n=120, k=60, d=16)
    bm = BenchMake(n_jobs=1)
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", 10 ** 12)
    uncapped = bm._compute_distances_cpu_batched(X, H, batch_size)
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", cap)
    capped = bm._compute_distances_cpu_batched(X, H, batch_size)
    assert capped.dtype == np.float32
    assert np.array_equal(capped, uncapped)


def test_capped_distances_equal_uncapped_in_parallel(monkeypatch):
    X, H = _matrices(n=300, k=80, d=16)
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", 10 ** 12)
    uncapped = BenchMake(n_jobs=1)._compute_distances_cpu_batched(X, H, 100)
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", 32 * 1024)
    capped = BenchMake(n_jobs=2)._compute_distances_cpu_batched(X, H, 100)
    assert np.array_equal(capped, uncapped)


def _peak_bytes(bm, X, H, batch_size):
    tracemalloc.start()
    try:
        bm._compute_distances_cpu_batched(X, H, batch_size)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_cap_bounds_the_temporary_memory(monkeypatch):
    X, H = _matrices()  # one uncapped tensor is 100 * 200 * 64 * 4 = 5.1 MB
    cap = 1024 * 1024
    bm = BenchMake(n_jobs=1)
    # raising=False so that code without a cap fails on the bound below.
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", 10 ** 12, raising=False)
    uncapped_peak = _peak_bytes(bm, X, H, 100)
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", cap, raising=False)
    capped_peak = _peak_bytes(bm, X, H, 100)
    # The result arrays (n * k * 4 bytes, held twice at most) are not temporaries.
    results = 2 * X.shape[0] * H.shape[0] * 4
    assert uncapped_peak > 3 * cap
    assert capped_peak <= cap + results


@pytest.mark.parametrize(
    "name",
    ["sklearn_wine_ts0.2", "synthetic_uniform_300x5_ts0.2", "synthetic_normal_800x50_ts0.1"],
)
def test_selection_with_a_tiny_cap_matches_golden(monkeypatch, name):
    import importlib.util

    golden_dir = Path(__file__).parent / "golden"
    spec = importlib.util.spec_from_file_location("benchmake_make_golden_p1", golden_dir / "make_golden.py")
    make_golden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_golden)
    with open(golden_dir / "golden_1.1.3.json", encoding="utf-8") as handle:
        expected = json.load(handle)["cases"][name]["test_indices"]
    X, y, test_size, data_type = make_golden.build_cases()[name]
    monkeypatch.setattr(mod, "_MAX_DISTANCE_TEMP_BYTES", 4096)
    assert make_golden.select(X, y, test_size, data_type) == expected


class _KeyRecorder(np.ndarray):
    """Records how the greedy loop masks rows that are already taken."""

    keys = []

    def __setitem__(self, key, value):
        _KeyRecorder.keys.append(key)
        super().__setitem__(key, value)


def test_greedy_loop_uses_a_boolean_mask(monkeypatch):
    rng = np.random.default_rng(13)
    X = rng.random((60, 4)).astype(np.float32)
    y = np.arange(60)
    bm = BenchMake(n_jobs=1)
    monkeypatch.setattr(mod, "gpu_available", False)
    expected = bm.partition(X, y, test_size=0.2, return_indices=True)

    real = BenchMake._compute_distances

    def recording(self, *args, **kwargs):
        return real(self, *args, **kwargs).view(_KeyRecorder)

    monkeypatch.setattr(BenchMake, "_compute_distances", recording)
    _KeyRecorder.keys = []
    got = bm.partition(X, y, test_size=0.2, return_indices=True)
    assert got == expected
    assert len(_KeyRecorder.keys) >= 11
    assert all(isinstance(k, np.ndarray) and k.dtype == bool for k in _KeyRecorder.keys)
