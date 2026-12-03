"""Generate the golden record of which rows BenchMake selects.

The record is the reference for "selection unchanged": every case calls the
public BenchMake.partition on the CPU and stores the returned test indices.

Usage:
    python tests/golden/make_golden.py --out PATH [--force]

An existing file is never overwritten without --force. The committed file,
golden_1.1.3.json, must not be regenerated to make a failing test pass.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
)

from benchmake import BenchMake


def _module():
    return sys.modules["benchmake.BenchMake"]


def blas_name():
    try:
        return np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
    except Exception:
        return "unknown"


def _synthetic():
    """The six synthetic datasets of AUDIT_PROBES/probe3.py, in the same draw order."""
    rng = np.random.default_rng(2026)
    return {
        "uniform_300x5": rng.random((300, 5)),
        "uniform_1500x20": rng.random((1500, 20)),
        "normal_800x50": rng.normal(size=(800, 50)),
        "sparse_1000x30": rng.random((1000, 30)) * (rng.random((1000, 30)) < 0.15),
        "clusters_1200x8": np.vstack(
            [rng.normal(loc=c, scale=0.3, size=(300, 8)) for c in (0, 2, 4, 6)]
        ),
        "ints_600x12": rng.integers(0, 10, size=(600, 12)).astype(float),
    }


def build_cases():
    """Return {case name: (X, y, test_size, data_type)}."""
    cases = {}

    loaders = {
        "diabetes": load_diabetes,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
        "iris": load_iris,
        "digits": load_digits,
    }
    for name, loader in loaders.items():
        X = loader().data
        for test_size in (0.1, 0.2, 0.3):
            cases[f"sklearn_{name}_ts{test_size}"] = (
                X, np.arange(len(X)), test_size, "tabular",
            )

    for name, X in _synthetic().items():
        X = X.astype(np.float32)
        for test_size in (0.1, 0.2):
            cases[f"synthetic_{name}_ts{test_size}"] = (
                X, np.arange(len(X)), test_size, "tabular",
            )

    words = [f"seq{'ACGT'[i % 4]}{i:03d}{'T' * (i % 5)}" for i in range(200)]
    cases["sequential_rule_200_ts0.2"] = (words, np.arange(200), 0.2, "sequential")

    images = load_digits().images
    cases["image_digits_ts0.2"] = (images, np.arange(len(images)), 0.2, "image")

    rng = np.random.default_rng(2027)
    signal = rng.random((120, 16, 2))
    cases["signal_seeded_120x16x2_ts0.2"] = (signal, np.arange(120), 0.2, "signal")
    graph = rng.random((90, 6, 2))
    cases["graph_seeded_90x6x2_ts0.2"] = (graph, np.arange(90), 0.2, "graph")
    return cases


def select(X, y, test_size, data_type):
    """Test indices from the public API, with the CPU forced."""
    module = _module()
    saved = module.gpu_available
    module.gpu_available = False
    try:
        _, test_idx = BenchMake(n_jobs=1).partition(
            X, y, test_size=test_size, data_type=data_type, return_indices=True
        )
    finally:
        module.gpu_available = saved
    return [int(i) for i in test_idx]


def generate():
    record = {
        "numpy": np.__version__,
        "blas": blas_name(),
        "cases": {},
    }
    for name, (X, y, test_size, data_type) in build_cases().items():
        record["cases"][name] = {
            "n": len(X),
            "test_size": test_size,
            "data_type": data_type,
            "test_indices": select(X, y, test_size, data_type),
        }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if os.path.exists(args.out) and not args.force:
        parser.error(f"{args.out} exists; refusing to overwrite it without --force")
    record = generate()
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(record, handle, indent=1)
        handle.write("\n")
    print(f"{len(record['cases'])} cases, numpy {record['numpy']}, blas {record['blas']}")


if __name__ == "__main__":
    main()
