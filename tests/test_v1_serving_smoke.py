import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts/v1/serving_smoke.py"

def load():
    spec = importlib.util.spec_from_file_location("v1_serving_smoke", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def ref(m, n=20, target="base"):
    return [{"id": f"p{i}", "target": target, "token_texts": ["a", "b"], "token_ids": [1, 2],
             "top2_gaps": [0.5, 0.5]} for i in range(n)]

def test_compare_pass_identical_and_near_tie():
    m = load(); refs = ref(m)
    got = [{"id": r["id"], "target": "base", "tokens": ["a", "b"]} for r in refs]
    got[0]["tokens"] = ["a", "x"]; got[1]["tokens"] = ["a", "x"]
    # first divergence at index 1 has gap 0.5 -> not near-tie -> only 18 identical but mismatches fail
    v = m.compare(refs, got)
    assert v["identical"] == 18 and not v["pass"]
    refs[0]["top2_gaps"] = [0.5, 0.05]; refs[1]["top2_gaps"] = [0.5, 0.05]
    v = m.compare(refs, got)
    assert v["identical"] == 18 and v["pass"] and all(x["near_tie"] for x in v["mismatches"])

def test_compare_below_18_and_length_divergence():
    m = load(); refs = ref(m, n=20)
    got = [{"id": r["id"], "target": "base", "tokens": ["a", "b"]} for r in refs]
    for i in range(3):
        got[i]["tokens"] = ["a", "x"]
    refs_got = m.compare(refs, got)
    assert refs_got["identical"] == 17 and not refs_got["pass"]
    # vLLM continues past reference end: divergence beyond reference has no gap -> not near-tie
    got[3]["tokens"] = ["a", "b", "extra"]
    v = m.compare(refs, got)
    extra = [x for x in v["mismatches"] if x["id"] == "p3"][0]
    assert extra["divergence"] == 2 and extra["gap"] is None and not extra["near_tie"]

def test_compare_per_target_and_interleave():
    m = load(); refs = ref(m, n=20, target="base") + ref(m, n=20, target="sql")
    got = [{"id": r["id"], "target": r["target"], "tokens": ["a", "b"]} for r in refs]
    v = m.compare(refs, got)
    assert v["pass"] and set(v["per_target"]) == {"base", "sql"}
    keys = m.interleave([("base", "p0"), ("base", "p1")], [("sql", "p0")])
    assert keys == [("base", "p0"), ("sql", "p0"), ("base", "p1")]

def test_first_divergence():
    m = load()
    assert m.first_divergence(["a", "b"], ["a", "b"]) is None
    assert m.first_divergence(["a", "b"], ["a", "x"]) == 1
    assert m.first_divergence(["a"], ["a", "b"]) == 1


def test_rule2_deviation2():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("v1_smoke_r2", Path(__file__).resolve().parents[1] / "scripts/v1/serving_smoke.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    v = {"n": 20, "identical": 16, "mismatches": [{"divergence": 3, "gap": 0.0}, {"divergence": 4, "gap": 0.25},
                                                  {"divergence": 99, "gap": 0.375}]}
    assert m.rule2(v, 10)["pass"]
    assert not m.rule2(v, 17)["pass"]  # below the calibration count
    v["mismatches"].append({"divergence": 2, "gap": 0.5})  # early, not a bf16 tie
    assert not m.rule2(v, 10)["pass"]
