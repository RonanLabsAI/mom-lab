"""Task A2: the seed-and-cluster script must reproduce every locked point estimate and CI (to 2 decimals) from the same
per-item files before its new intervals mean anything; plus cluster counts and engine sanity checks."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("seed_cluster_bootstrap", ROOT / "scripts/paper/seed_cluster_bootstrap.py")
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)

LOCKED = {k: json.loads((ROOT / v).read_text()) for k, v in SC.LOCKED.items()}
have_data = os.path.isdir(ROOT / "data") or os.path.isdir(ROOT.parent / "mom-lab" / "data")
have_routes = os.path.exists(SC.ROUTES_PATH)
needs = pytest.mark.skipif(not (have_data and have_routes),
                           reason="needs data/ (here or ../mom-lab) and results/analysis/seed_cluster_routes.json")


@pytest.fixture(scope="module")
def out():
    cwd = os.getcwd()
    try:
        return SC.analyse()
    finally:
        os.chdir(cwd)


def _locked_rows():
    """(test id, locked dict) for every headline locked test, read straight from the locked JSONs."""
    rows = []
    for t in LOCKED["partb"]["tests"]:
        rows.append((f"partb:{t['hyp']}:{t['test']}", t))
    for t in LOCKED["partc"]["tests"]:
        rows.append((f"partc:{t['hyp']}:{t['test']}", t))
    for t in LOCKED["partdB"]["tests"]:
        if t["verdict"] != "MISSING":
            rows.append((f"partdB:{t['hyp']}:{t['set']}:{t['x']} vs {t['y']}", t))
    for t in LOCKED["partdC"]["tests"]:
        if t["kind"] != "desc":
            rows.append((f"partdC:{t['hyp']}:{t['bench']}:{t['x']} vs {t['y']}", t))
    for t in LOCKED["partdF"]["tests"]:
        if t.get("kind") == "beats":
            rows.append((f"partdF:{t['hyp']}:{t['bench']}:{t['x']} vs {t['y']}", t))
    for t in LOCKED["gate"]["tests"]:
        if t["hyp"] in ("G1", "G2", "G3"):
            rows.append((f"gate:{t['hyp']}", t))
    return rows


@needs
def test_every_headline_test_covered(out):
    ids = [i for i, _ in _locked_rows()]
    assert len(ids) == len(set(ids)) == 84
    assert set(ids) == set(out["tests"])


@needs
@pytest.mark.parametrize("tid,locked", _locked_rows(), ids=[i for i, _ in _locked_rows()])
def test_locked_point_estimate_and_ci_reproduced(out, tid, locked):
    rep = out["tests"][tid]["reproduced"]
    assert round(rep["d"], 2) == round(locked["diff"], 2)
    assert round(rep["lo"], 2) == round(locked["lo"], 2)
    assert round(rep["hi"], 2) == round(locked["hi"], 2)
    assert rep["verdict"] == locked["verdict"]
    assert out["tests"][tid]["locked"]["d"] == locked["diff"]
    assert round(out["tests"][tid]["seed_cluster"]["d"], 2) == round(locked["diff"], 2)


@needs
def test_composites_reproduced(out):
    c = out["composites"]
    assert c["reproduced"]["partb_hypotheses"] == LOCKED["partb"]["hypotheses"]
    assert c["reproduced"]["partc_combined"] == LOCKED["partc"]["combined"]
    assert c["reproduced"]["gate_headline"] == LOCKED["gate"]["headline"] == "Stands"
    assert c["reproduced"]["gate_headline_frozen_code"] == "Stands"


@needs
def test_cluster_keys_and_counts(out):
    T = out["tests"]
    b1 = T["partdB:B1:sql:4B lib vs base-qwen3-8b"]
    # The plan says 40 Spider db_ids; the frozen data (PART_D_B_ADDENDUM.md: "55 databases") has 55.
    assert (b1["clusters"], b1["n_clusters"]) == ("db_id", 55)
    g1 = T["gate:G1"]
    assert (g1["clusters"], g1["n_clusters"]) == ("station", 73) and g1["n_clusters"] == LOCKED["gate"]["n_stations"]
    c1 = T["partdC:C1:medcalc:4B+medcalc vs 4B"]
    assert (c1["clusters"], c1["n_clusters"]) == ("calculator", 55)
    core = T["partb:H1-4B:4B lora > base [core]"]
    assert core["clusters"]["flores200"] == "sentence_id" and core["n_clusters"]["flores200"] == 506
    assert core["clusters"]["bird_dev"] == "item"
    mixed = T["partb:H1-4B:4B lora > base [mixed]"]
    assert mixed["clusters"] == {b: "source_id" for b in ("gsm8k_ml", "bird_ml", "mbpp_ml", "bfcl_ml")}
    assert T["partdB:B2:tools:4B lib vs base-qwen3-8b"]["clusters"] == "item"


@needs
def test_seed_flags(out):
    T = out["tests"]
    assert T["gate:G2"]["seeds"] == {"4B+metar": 3, "32B thinking + schema s0": 1}
    assert T["gate:G2"]["single_seed_arms"] == ["32B thinking + schema s0"]
    assert T["partdF:F2:metar:4B+metar vs 8B thinking"]["seeds"]["8B thinking"] == 3


@needs
def test_data_files_match_freeze_manifests(out):
    assert out["data_files"] and all(v["manifest"].endswith(".sha256") for v in out["data_files"].values())


def test_engine_identical_seeds_means_no_inflation():
    """With identical seeds the inflated row equals the plain row; the point d is the plain mean difference."""
    rng = np.random.default_rng(1)
    n = 60
    x = (rng.random(n) < 0.7) * 100.0
    y = (rng.random(n) < 0.5) * 100.0
    fam = SC.Family("synthetic", {"b": "b"}, {"b": ("grp", [i // 3 for i in range(n)])})
    fam.add_arm("x", {"b": np.stack([x, x, x])})
    fam.add_arm("y", {"b": y[None, :]})
    fam.tests.append({"id": "t", "x": "x", "y": "y", "kind": "beats"})
    r = fam.run(nb=300)["t"]
    assert r["seed_cluster"]["d"] == pytest.approx(x.mean() - y.mean())
    assert r["inflated"]["lo"] == pytest.approx(r["seed_cluster"]["lo"])
    assert r["inflated"]["hi"] == pytest.approx(r["seed_cluster"]["hi"])
    assert fam.clu["b"][2] == 20


def test_engine_seed_spread_widens_interval():
    rng = np.random.default_rng(2)
    n = 200
    base = (rng.random(n) < 0.6) * 100.0
    seeds = np.stack([base, np.roll(base, 1), (rng.random(n) < 0.6) * 100.0])
    fam = SC.Family("synthetic", {"b": "b"}, {"b": ("item", list(range(n)))})
    fam.add_arm("x", {"b": seeds})
    fam.add_arm("y", {"b": (rng.random(n) < 0.5)[None, :] * 100.0})
    fam.tests.append({"id": "t", "x": "x", "y": "y", "kind": "beats"})
    r = fam.run(nb=500)["t"]
    assert r["inflated"]["hi"] - r["inflated"]["lo"] > r["seed_cluster"]["hi"] - r["seed_cluster"]["lo"]
