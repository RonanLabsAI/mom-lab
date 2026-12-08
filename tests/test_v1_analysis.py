import importlib.util, json, os
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts/v1/v1_analysis.py"
W19 = ROOT.parent / "mom-lab-w19"

def load():
    spec = importlib.util.spec_from_file_location("v1_analysis", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def write_scores(root, run, split="dev", val=1.0):
    m = load()
    bmarks = {}
    for bset in m.PB.SETS.values():
        for b in bset:
            if b.startswith("flores"):
                corr = [0.5, 0.6, 0.4, 0.7]
            else:
                corr = [1, 0, 1, 1] if val == 1.0 else [val] * 4
            bmarks[b] = {"domain": bset[b], "score": 0, "n": 4,
                         "ids": ["i0", "i1", "i2", "i3"], "correct": corr}
    p = Path(root) / run / "scores.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"split": split, "benchmarks": bmarks}))

def routes_by_bench(m, dom="sql"):
    out = {}
    for bset in m.PB.SETS.values():
        for b in bset:
            out[b] = [dom] * 4
    return out

# --- arms / configs ---------------------------------------------------------

def test_routes_read_from_routes_json_not_hardcoded():
    m = load()
    cfg = m.load_routes_config(ROOT / "configs/v1/routes.json")
    assert cfg["routes"] == ["sql", "tools"] and cfg["lora_lr"] == "4e-4"
    arms = m.build_arms(cfg)
    assert arms["lora"] == [f"g3-lora16-{{d}}-lr4e-4{s}" for s in ["", "-s1", "-s2"]]
    # a different cfg must change the arms (proves it is read, not hard-coded)
    cfg2 = dict(cfg, routes=["math"], lora_lr="1e-4", pooled="g3-pooled-lr5e-5")
    arms2 = m.build_arms(cfg2)
    assert arms2["lora"][0] == "g3-lora16-{d}-lr1e-4"
    assert arms2["pooled"] == ["g3-pooled-lr5e-5", "g3-pooled-lr5e-5-s1", "g3-pooled-lr5e-5-s2"]
    assert m.lib_routes_for("lora", cfg2) == ["math"]

def test_arm_name_construction_4e4_and_seeds():
    m = load()
    cfg = {"routes": ["sql", "tools"], "lora_lr": "4e-4", "pooled": "g3-pooled-lr2e-5",
           "base": "base-granite41-3b"}
    a = m.build_arms(cfg)
    assert a["base"] == ["base-granite41-3b"]
    assert a["pooled"] == ["g3-pooled-lr2e-5", "g3-pooled-lr2e-5-s1", "g3-pooled-lr2e-5-s2"]
    assert [t.format(d="sql") for t in a["lora"]] == [
        "g3-lora16-sql-lr4e-4", "g3-lora16-sql-lr4e-4-s1", "g3-lora16-sql-lr4e-4-s2"]
    assert a["distill"] == ["g3-distill-lr2e-5", "g3-distill-lr2e-5-s1", "g3-distill-lr2e-5-s2"]
    assert a["8B"] == ["base-granite41-8b"]
    assert a["all6"] == a["lora"]  # same runs, different routing
    assert m.lib_routes_for("all6", cfg) == m.PB.D  # every domain to its own adapter
    assert a["b3-pooled"] == ["b3-pooled-lr2e-5"]
    assert not any("fp8" in n.lower() for names in a.values() for n in names)

def test_memory_ratio_lookup_by_k():
    m = load()
    mem = m.load_memory_config(ROOT / "configs/v1/memory.json")
    r2 = m.memory_for_k(mem, 2); r1 = m.memory_for_k(mem, 1); r6 = m.memory_for_k(mem, 6)
    assert abs(r2["ratio_vs_g8"] - 0.4265146900552804) < 1e-12
    assert abs(r1["ratio_vs_g8"] - 0.42322497453379787) < 1e-12
    assert abs(r6["ratio_vs_g8"] - 0.43967355214121046) < 1e-12
    assert r2["total_b1x8192_GB"] == mem["by_adapter_count"]["2"]["total_b1x8192_GB"]
    assert abs(m.points_per_gb(80.0, r2["total_b1x8192_GB"]) - 80.0 / 8.072) < 1e-9
    with pytest.raises((KeyError, ValueError)):
        m.memory_for_k(mem, 0)

def test_verdict_rules_like_partb():
    m = load()
    assert m.verdict_for(0.1, 1.0, 0.0) == "PASS"
    assert m.verdict_for(-1.0, 1.0, -2.0) == "PASS"
    assert m.verdict_for(-3.0, -2.5, -2.0) == "FAIL"
    assert m.verdict_for(-1.0, 1.0, 0.0) == "INCONCLUSIVE"

# --- pure bootstrap / split arithmetic --------------------------------------

def arr(vals_by_bench):
    return {b: np.array(v, float) for b, v in vals_by_bench.items()}

def test_diff_in_diff_known_difference_recovered_and_covered():
    m = load()
    bset = {"gsm8k": "math", "bird_dev": "sql"}
    base = np.arange(20, dtype=float)
    gx = {"gsm8k": base + 70, "bird_dev": base + 60}
    gy = {"gsm8k": base + 60, "bird_dev": base + 50}   # granite diff +10 per bench
    qx = {"gsm8k": base + 63, "bird_dev": base + 53}
    qy = {"gsm8k": base + 60, "bird_dev": base + 50}   # qwen diff +3 per bench
    r = m.diff_in_diff(gx, gy, qx, qy, bset, ["sql"], nb=200, rng=np.random.default_rng(0))
    assert abs(r["diff"] - 7.0) < 1e-9
    assert r["lo"] <= r["diff"] <= r["hi"]
    r2 = m.diff_in_diff(gx, gy, qx, qy, bset, ["sql"], nb=200, rng=np.random.default_rng(0))
    assert (r["lo"], r["hi"]) == (r2["lo"], r2["hi"])  # default_rng(0) reproducible

def test_routed_unrouted_split_arithmetic():
    m = load()
    bset = {"gsm8k": "math", "bird_dev": "sql", "bfcl": "tools"}
    x = arr({"gsm8k": [50, 50], "bird_dev": [80, 80], "bfcl": [60, 60]})
    y = arr({"gsm8k": [50, 50], "bird_dev": [60, 60], "bfcl": [50, 50]})
    s = m.split_differences(x, y, bset, ["sql", "tools"])
    # composite = mean over domains; routed domains sql,tools: diffs 20,10 -> 15
    assert abs(s["routed"]["diff"] - 15.0) < 1e-9
    assert abs(s["unrouted"]["diff"] - 0.0) < 1e-9
    assert abs(s["overall"]["diff"] - 10.0) < 1e-9  # (0+20+10)/3 domains

# --- missing arms / strict ----------------------------------------------------

def test_missing_arm_handling_no_crash(tmp_path):
    m = load()
    root = tmp_path / "v1gen"; write_scores(root, "base-granite41-3b")
    cfg = {"routes": ["sql", "tools"], "lora_lr": "4e-4", "pooled": "g3-pooled-lr2e-5",
           "base": "base-granite41-3b"}
    fam = m.granite_family(cfg)
    rep, _arrays = m.analyse_family(fam, "dev", [root], routes_by_bench=routes_by_bench(m),
                                    rng=np.random.default_rng(0), nb=20)
    assert "Granite base" in rep["systems"] or "base" in str(rep["systems"])
    assert any(t["verdict"] == "MISSING" for t in rep["tests"])
    assert rep["missing"]  # missing runs reported, not crashed on
    assert rep["hypotheses"]["H1-G"] in ("MISSING", "INCONCLUSIVE", "FAIL", "PASS")

def test_strict_requires_every_seed(tmp_path):
    m = load()
    root = tmp_path / "v1gen"; write_scores(root, "base-granite41-3b")
    cfg = {"routes": ["sql", "tools"], "lora_lr": "4e-4", "pooled": "g3-pooled-lr2e-5",
           "base": "base-granite41-3b"}
    fam = m.granite_family(cfg)
    with pytest.raises(SystemExit):
        m.analyse_family(fam, "dev", [root], routes_by_bench=routes_by_bench(m),
                         rng=np.random.default_rng(0), nb=20, strict=True)

# --- paper 3 equivalence (most important) -------------------------------------

@pytest.mark.skipif(not W19.exists(), reason="../mom-lab-w19 absent")
def test_paper3_equivalence_dev_embed_lr():
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    m = load()
    roots = [W19 / "results" / s for s in ("partb", "step6", "step4", "step3")]
    expected = json.loads((W19 / "results/analysis/partb_dev_embed-lr.json").read_text())
    # partb main() creates default_rng(0) once, then consumes it for 1.7B (core,para,mixed)
    # before 4B; pre-consume identically so 4B bootstrap indices match exactly.
    rng = np.random.default_rng(0)
    for sname, bset in m.PB.SETS.items():
        ref = m.load_scores("base-qwen3-1.7b", "dev", sname, roots)
        lens = {b: len(ref[b]["ids"]) for b in bset}
        for _ in range(m.PB.NB):
            {b: rng.integers(0, lens[b], lens[b]) for b in bset}
    fam = m.qwen4b_family()
    rep, _arrays = m.analyse_family(fam, "dev", roots, data_root=W19 / "data",
                                    router="embed-lr", rng=rng, nb=m.PB.NB)
    # composites
    for arm in ("base", "pooled", "lora", "distill", "8B", "pooled-Base-init"):
        exp = expected["systems"][f"4B {arm}"]
        got = rep["systems"][f"4B {arm}"]
        for sname in m.PB.SETS:
            assert abs(got[sname]["score"] - exp[sname]["score"]) < 1e-9, (arm, sname)
            assert got[sname]["seeds"] == exp[sname]["seeds"]
    # hypothesis CIs
    exp_tests = {(t["hyp"], t["test"]): t for t in expected["tests"]
                 if t["hyp"] in ("H1-4B", "H3-4B", "H2")}
    assert exp_tests
    for t in rep["tests"]:
        e = exp_tests[(t["hyp"], t["test"])]
        assert abs(t["diff"] - e["diff"]) < 1e-9, t["test"]
        assert abs(t["lo"] - e["lo"]) < 1e-9, t["test"]
        assert abs(t["hi"] - e["hi"]) < 1e-9, t["test"]
        assert t["verdict"] == e["verdict"]


def test_item_texts_keeps_unicode_line_separators_inside_json(tmp_path):
    import importlib.util, json as _j
    spec = importlib.util.spec_from_file_location("v1a", ROOT / "scripts/v1/v1_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    d = tmp_path / "eval/math/gsm8k"; d.mkdir(parents=True)
    row = {"id": "g1", "messages": [{"role": "user", "content": "a b"}]}
    (d / "test.jsonl").write_text(_j.dumps(row, ensure_ascii=False) + "\n")
    texts, _ = A.item_texts("test", "gsm8k", ["g1"], tmp_path)
    assert texts == ["a b"]


def test_b3_pooled_run_name_matches_queue_and_test_jobs():
    import importlib.util, json as _j
    spec = importlib.util.spec_from_file_location("v1a2", ROOT / "scripts/v1/v1_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    arms = A.build_arms(_j.loads((ROOT / "configs/v1/routes.json").read_text()))
    assert arms["b3-pooled"] == ["b3-pooled-lr2e-5"]
    assert "run=b3-pooled-lr2e-5 " in (ROOT / "configs/v1/test_jobs.txt").read_text()
