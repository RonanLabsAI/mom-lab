"""Task A4: at the locked margin (delta 2.0) the sensitivity script reproduces every locked verdict."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("margin_sensitivity", ROOT / "scripts/paper/margin_sensitivity.py")
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)
OUT = MS.analyse()
L = {k: json.loads((ROOT / v).read_text()) for k, v in MS.SRC.items()}


def test_delta2_reproduces_every_locked_test_verdict():
    assert OUT["n_ni_tests"] == 40
    for k, r in OUT["tests"].items():
        assert r["by_delta"]["2.0"] == r["locked_verdict"], k


def test_delta2_reproduces_locked_composites():
    c = OUT["composites"]["2.0"]
    assert c["partb_hypotheses"] == L["partb"]["hypotheses"]
    assert c["partc_combined"] == L["partc"]["combined"]
    assert c["gate"]["G3"] == next(t for t in L["gate"]["tests"] if t["hyp"] == "G3")["verdict"]
    assert c["gate"]["headline"] == L["gate"]["headline"] == "Stands"


def test_every_locked_ni_test_included():
    n = 0
    for k in ("partb", "partc", "partd", "partdB", "partdC"):
        n += sum(1 for t in L[k]["tests"] if MS.is_ni(t) and t["verdict"] != "MISSING")
    assert n == OUT["n_ni_tests"]


def test_rule_monotone_in_delta():
    order = {"FAIL": 0, "INCONCLUSIVE": 1, "PASS": 2}
    for r in OUT["tests"].values():
        if r["ni"] and r["locked_verdict"] != "MISSING":
            v = [order[r["by_delta"][str(d)]] for d in MS.DELTAS]
            assert v == sorted(v)


def test_beats_components_unchanged():
    for r in OUT["tests"].values():
        if not r["ni"]:
            assert len(set(r["by_delta"].values())) == 1
