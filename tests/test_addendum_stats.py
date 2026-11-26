"""Locked statistics and decision wording (scripts/addendum/stats.py, card "Statistics")."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _load("addendum_stats", "scripts/addendum/stats.py")


@pytest.mark.parametrize("lo,hi,word", [
    (-3.0, -0.5, "arm ahead"),
    (0.2, 1.8, "matched, library ahead"),
    (-1.0, 1.9, "matched"),
    (-5.0, 1.99, "matched"),
    (0.5, 4.0, "library ahead"),
    (-1.0, 2.0, "no direction"),   # CI high must be strictly below 2.0
    (0.0, 3.0, "no direction"),    # CI low must be strictly above 0
])
def test_wording(lo, hi, word):
    assert S.wording(lo, hi) == word


def test_wording_names_the_comparator():
    assert S.wording(3.0, 9.0, "adapter") == "adapter ahead"


def test_constants():
    assert S.NB == 2000 and S.MARGIN == 2.0


def test_item_indices_are_default_rng_0():
    idx = S.item_indices(50)
    rng = np.random.default_rng(0)
    assert len(idx) == 2000
    assert all((a == rng.integers(0, 50, 50)).all() for a in idx[:5])


def test_cluster_indices_equal_gate():
    pytest.importorskip("jsonschema")
    GA = _load("gate_analysis", "scripts/gate/gate_analysis.py")
    keys = ["A", "B", "A", "C", "B", "B", "D", "A", "C"]
    _, gate = GA.boot_indices(len(keys), keys)
    mine = S.cluster_indices(keys)
    assert len(mine) == len(gate) == 2000
    assert all((a == b).all() for a, b in zip(mine, gate))


def test_bench_indices_match_partb_draw_order():
    sizes = {"x": 5, "y": 3}
    rng = np.random.default_rng(0)
    ref = [{b: rng.integers(0, n, n) for b, n in sizes.items()} for _ in range(2000)]
    got = S.bench_indices(sizes)
    assert all((g["x"] == r["x"]).all() and (g["y"] == r["y"]).all() for g, r in zip(got, ref))


def test_comp_equal_domain():
    arr = {"a": np.array([100.0, 0.0]), "b": np.array([100.0, 100.0]), "c": np.array([0.0, 0.0])}
    bset = {"a": "math", "b": "math", "c": "sql"}
    assert S.comp(arr, bset) == pytest.approx(((50 + 100) / 2 + 0) / 2)


def test_diff_ci_paired():
    A = np.array([100.0] * 10)
    B = np.array([0.0] * 10)
    d, lo, hi = S.diff_ci(A, B, S.item_indices(10))
    assert d == lo == hi == 100.0


def test_best_ties_go_first():
    sc = {"a": np.array([1.0]), "b": np.array([1.0]), "c": np.array([0.5])}
    assert S.best(sc, ["a", "b", "c"]) == "a"
    assert S.best(sc, ["b", "a", "c"]) == "b"
    assert S.best(sc, ["a", "z"]) is None
