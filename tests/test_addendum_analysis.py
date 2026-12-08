"""Addendum analysis (scripts/addendum/addendum_analysis.py) on stand-in data. Review focus: a re-analysis must
reproduce the locked point estimates before computing anything new."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/addendum"))
pytest.importorskip("jsonschema")
spec = importlib.util.spec_from_file_location("addendum_analysis", ROOT / "scripts/addendum/addendum_analysis.py")
AA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AA)
LOCKED = ROOT / "results"


@pytest.mark.parametrize("set_name", ["core", "para2", "spider", "bfcl"])
def test_library_rebuilt_from_stored_routes_equals_locked(set_name):
    step, bset = AA.SETS[set_name]
    lib = AA.library(LOCKED, set_name)
    assert lib is not None
    assert round(AA.S.comp(lib, bset), 2) == round(AA.locked_value(LOCKED, set_name), 2)
    assert AA.S.comp(lib, bset) == pytest.approx(AA.locked_value(LOCKED, set_name), abs=1e-9)


def _copy(src_step, src_run, dst_root, dst_step, dst_run):
    d = dst_root / dst_step / dst_run
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(LOCKED / src_step / src_run / "scores.json", d / "scores.json")


def test_b3_standin_base_as_arm_gives_library_minus_base(tmp_path):
    """Arm = the untouched base's own outputs on routed items -> the routed arm equals the base, and the test equals
    the locked 'library minus base' difference on every set."""
    for m in ("4b", "8b"):
        for arm in ("fs5", "think-s0"):
            for s, (step, bset) in AA.SETS.items():
                _copy(step, f"base-qwen3-{m}", tmp_path, "addB3", f"b3-qwen3-{m}-{arm}-{s}")
    res = AA.b3(tmp_path, LOCKED)
    assert res["status"] == "complete" and res["void_reasons"] == []
    for s, (step, bset) in AA.SETS.items():
        sc = res["sets"][s]["scores"]
        assert sc["4B routed fs5"] == pytest.approx(sc["4B base"], abs=1e-9)
        assert sc["8B routed think-s0"] == pytest.approx(sc["8B base"], abs=1e-9)
        t = next(t for t in res["tests"] if t["hyp"] == f"B3 {s}" and t["y"] == "4B routed fs5")
        assert t["diff"] == pytest.approx(sc["4B lib"] - sc["4B base"], abs=1e-9)
    pb = json.loads((LOCKED / "analysis/partb_test_embed-lr.json").read_text())
    h1 = next(t for t in pb["tests"] if t["test"] == "4B lora > base [core]")
    core = next(t for t in res["tests"] if t["hyp"] == "B3 core" and t["y"] == "4B routed fs5")
    assert core["diff"] == pytest.approx(h1["diff"], abs=1e-9)


def test_b3_arm_equal_to_library_is_matched(tmp_path):
    """Arm outputs = the seed-0 SQL/tools adapter on routed items: the CI of (library - arm) is narrow around 0."""
    for m in ("4b", "8b"):
        for arm in ("fs5", "think-s0"):
            for s, (step, bset) in AA.SETS.items():
                dom = "sql" if s in ("spider",) else "tools" if s == "bfcl" else None
                src = f"pt4-lora16-{dom}-lr2e-4" if dom else "base-qwen3-4b"
                _copy(step, src, tmp_path, "addB3", f"b3-qwen3-{m}-{arm}-{s}")
    res = AA.b3(tmp_path, LOCKED)
    t = next(t for t in res["tests"] if t["hyp"] == "B3 spider" and t["y"] == "4B routed fs5")
    assert abs(t["diff"]) < 2 and t["verdict"] in ("matched", "matched, library ahead", "arm ahead")


def test_b2_standin(tmp_path):
    """Grammar/exec-guided arms stand in with the locked greedy runs: library+X - untouched+X equals the locked
    library - base, and the analysis is VOID without the test gold check and canaries."""
    for m in ("4b", "8b"):
        for x in ("grammar", "execguided"):
            _copy("partdB", f"base-qwen3-{m}", tmp_path, "addB2", f"sql-qwen3-{m}-{x}")
    for x in ("grammar", "execguided"):
        for s in AA.SEEDS:
            _copy("partdB", f"pt4-lora16-sql-lr2e-4{s}", tmp_path, "addB2", f"sql-4blib-{x}{s}")
    res = AA.b2(tmp_path, LOCKED, require_canary=False)
    assert res["n"] == 2000 and res["n_db"] == 55
    assert res["library_rebuilt"] == pytest.approx(74.1)
    t = next(t for t in res["tests"] if t["hyp"] == "4B: library+execguided - 4B+execguided"
             and t["bootstrap"].startswith("db_id"))
    assert t["diff"] == pytest.approx(74.1 - 63.5, abs=1e-9) and t["verdict"] == "library ahead"
    lock = json.loads((LOCKED / "analysis/partd_b_embed-lr.json").read_text())
    b5 = next(t for t in lock["tests"] if t["hyp"] == "B5" and t["set"] == "sql")
    item = next(t for t in res["tests"] if t["hyp"] == "4B: library+execguided - 4B+execguided"
                and t["bootstrap"] == "item")
    assert item["diff"] == pytest.approx(b5["diff"], abs=1e-9)
    assert res["status"].startswith("VOID")  # no test gold-check report in tmp_path
    (tmp_path / "addendum").mkdir()
    (tmp_path / "addendum/sql_grammar_gold_check_test.json").write_text(
        json.dumps({"n": 2000, "accepted_default_ws": 2000, "accepted_strict_ws": 2000}))
    res2 = AA.b2(tmp_path, LOCKED, require_canary=False)
    assert res2["void_reasons"] == [] and res2["status"] == "complete"


def _metar_standin(tmp_path, mapping, step, parity=True):
    for run, (sstep, srun) in mapping.items():
        _copy(sstep, srun, tmp_path, step, run)
    if parity:
        (tmp_path / step / "parity.json").write_text(json.dumps({"ok": True, "identical": 1000}))


B1_MAP = {"gate-qwen3-4b-zs-free": ("partdC", "base-qwen3-4b"), "gate-qwen3-4b-fs-free": ("partdF", "base-qwen3-4b-fs"),
          "gate-qwen3-4b-zs-schema": ("partdC", "base-qwen3-4b"), "gate-qwen3-4b-fs-schema": ("partdF", "base-qwen3-4b-fs"),
          "gate-qwen3-4b-fsthink-schema-s0": ("partdF", "base-qwen3-4b-fsthink-s0"),
          "gate-qwen3-4b-think-schema-s0": ("partdF", "base-qwen3-4b-think-s0"),
          "gate-qwen3-4b-fsthink-free-s0": ("partdF", "base-qwen3-4b-fsthink-s0")}


def test_b1_standin_reproduces_part_f(tmp_path):
    _metar_standin(tmp_path, B1_MAP, "addB1")
    res = AA.b1(tmp_path, LOCKED, require_gens=False)
    assert res["void_reasons"] == [] and res["n"] == 1000 and res["n_stations"] > 50
    F = json.loads((LOCKED / "analysis/partd_f.json").read_text())
    s = res["scores"]
    assert s["4B+metar"] == pytest.approx(F["scores"]["4B+metar"]["metar"], abs=1e-9)
    best = res["best"]
    assert best in ("4B few-shot+thinking + schema s0", "4B thinking + schema s0", "4B few-shot + schema")
    p = next(t for t in res["tests"] if t["hyp"] == "primary")
    assert p["diff"] == pytest.approx(s["4B+metar"] - s[best], abs=1e-9) and p["verdict"] == "adapter ahead"
    eff = next(t for t in res["tests"] if t["hyp"] == "schema effect" and t["x"] == "4B zero-shot + schema")
    assert eff["diff"] == 0.0 and eff["verdict"] == "descriptive"


def test_b1_void_without_parity(tmp_path):
    _metar_standin(tmp_path, B1_MAP, "addB1", parity=False)
    res = AA.b1(tmp_path, LOCKED, require_gens=False)
    assert res["status"] == "VOID" and "parity not 1,000/1,000" in res["void_reasons"]


def test_b4_standin_and_missing(tmp_path):
    _metar_standin(tmp_path, {"gate-qwen3-4b-zs-schema": ("partdC", "base-qwen3-4b")}, "addB1")
    res = AA.b4(tmp_path, LOCKED, require_gens=False)
    assert res["status"] == "VOID" and any("missing" in v for v in res["void_reasons"])
    m = {"rules-qwen3-4b-zs-schema": ("partdC", "base-qwen3-4b"), "rules-qwen3-8b-zs-schema": ("partdG", "gate-qwen3-8b-zs-schema"),
         "rules-qwen3-32b-zs-schema": ("partdG", "gate-qwen3-32b-zs-schema"),
         "rules-qwen3-32b-think-schema-s0": ("partdG", "gate-qwen3-32b-think-schema-s0")}
    _metar_standin(tmp_path, m, "addB4", parity=False)
    res = AA.b4(tmp_path, LOCKED, require_gens=False)
    assert res["void_reasons"] == []
    assert res["best"] == "32B rules + thinking + schema s0"
    p = next(t for t in res["tests"] if t["hyp"] == "primary")
    gate = json.loads((LOCKED / "analysis/gate_metar_schema.json").read_text())
    g3 = next(t for t in gate["tests"] if t["hyp"] == "G3")
    assert p["diff"] == pytest.approx(g3["diff"], abs=1e-9)
    assert p["lo"] == pytest.approx(g3["lo"], abs=1e-9) and p["hi"] == pytest.approx(g3["hi"], abs=1e-9)
    c = next(t for t in res["tests"] if t["hyp"] == "primary-cluster")
    gc = next(t for t in gate["tests"] if t["hyp"] == "G3-cluster")
    assert c["lo"] == pytest.approx(gc["lo"], abs=1e-9) and c["hi"] == pytest.approx(gc["hi"], abs=1e-9)
    assert all(np.isfinite(t["diff"]) for t in res["tests"] if "diff" in t)
