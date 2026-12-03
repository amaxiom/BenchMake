"""Selection must stay identical to the golden record for every case."""

import importlib.util
import json
from pathlib import Path

import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"

_spec = importlib.util.spec_from_file_location(
    "benchmake_make_golden", GOLDEN_DIR / "make_golden.py"
)
make_golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_golden)

with open(GOLDEN_DIR / "golden_1.1.3.json", encoding="utf-8") as _handle:
    GOLDEN = json.load(_handle)["cases"]

CASES = make_golden.build_cases()


def test_golden_covers_every_case():
    assert set(GOLDEN) == set(CASES)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_selection_matches_golden(name):
    X, y, test_size, data_type = CASES[name]
    expected = GOLDEN[name]
    assert len(X) == expected["n"]
    assert test_size == expected["test_size"]
    assert data_type == expected["data_type"]
    assert make_golden.select(X, y, test_size, data_type) == expected["test_indices"]
