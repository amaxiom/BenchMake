"""Package version, import paths, NMF settings and the source header (I10, I11, K8)."""

import inspect
import re
import sys

import numpy as np

import benchmake
from benchmake import BenchMake

mod = sys.modules["benchmake.BenchMake"]


def test_version_is_exposed():
    assert re.fullmatch(r"\d+\.\d+\.\d+", benchmake.__version__)


def test_both_import_paths_give_the_class():
    from benchmake.BenchMake import BenchMake as from_module

    assert from_module is BenchMake
    assert inspect.isclass(benchmake.BenchMake)
    assert inspect.ismodule(mod)


def test_source_header_matches_the_version():
    source = inspect.getsource(mod)
    assert "Version 1.0," not in source
    assert f"# Version {benchmake.__version__}\n" in source


def test_nmf_docstring_states_the_real_settings():
    doc = inspect.getdoc(mod.NMF)
    assert doc is not None
    assert "tol is accepted" in doc and "unused" in doc
    assert "200 updates" in doc
    assert "no early stopping" in doc


def test_tol_has_no_effect():
    X = np.random.default_rng(17).random((30, 4)).astype(np.float32)
    W_a, H_a = mod.NMF(n_components=5, max_iter=20, tol=1.0)._fit_transform_cpu(X)
    W_b, H_b = mod.NMF(n_components=5, max_iter=20, tol=1e-12)._fit_transform_cpu(X)
    assert np.array_equal(W_a, W_b) and np.array_equal(H_a, H_b)


def test_partition_runs_exactly_200_updates(monkeypatch):
    seen = []
    real_init = mod.NMF.__init__

    def spy(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        seen.append(self.max_iter)

    monkeypatch.setattr(mod.NMF, "__init__", spy)
    X = np.random.default_rng(19).random((30, 4)).astype(np.float32)
    BenchMake(n_jobs=1).partition(X, np.arange(30), return_indices=True)
    assert seen == [200]
