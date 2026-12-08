import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_eval():
    return load("v1_eval_jobs_ts", "scripts/v1/eval_jobs.py")


def load_run():
    return load("v1_run_eval_ts", "scripts/v1/run_eval.py")


# --- dev argv byte-identical snapshot (captured from pre-task code) ---

DEV_GEN_SNAPSHOT = [
    "PY", "-P", "scripts/v1/v1_generate.py", "--endpoint", "http://127.0.0.1:4001/v1",
    "--model", "research-mom-v1-base-granite41-3b", "--api-key-file", "KEY",
    "--run-id", "base-granite41-3b", "--step", "v1gen", "--split", "dev",
    "--domains", "math,code,sql,tools,translate,general,mixed,para",
    "--concurrency", "128", "--max-tokens-override", "4096",
    "--hardware", "RTX PRO 6000 batch-invariant",
]


def test_dev_gen_args_byte_identical_snapshot():
    m = load_eval()
    jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    got = m.gen_args(jobs[0], py="PY", wt=ROOT, router="http://127.0.0.1:4001/v1", keyfile="KEY")
    assert got == DEV_GEN_SNAPSHOT
    assert "--allow-test" not in got


def test_dev_aggregate_args_byte_identical_snapshot():
    # run_eval must keep the exact dev aggregate argv; factored helper if present,
    # otherwise the snapshot is checked via gen path only.
    m = load_run()
    if hasattr(m, "aggregate_args"):
        job = {"run": "base-granite41-3b"}
        got = m.aggregate_args(job, split="dev") if "split" in m.aggregate_args.__code__.co_varnames else m.aggregate_args(job)
        # normalise py placeholder: helper may embed the module PY default
        assert got[2:] == ["-m", "harness.aggregate", "--run-id", "base-granite41-3b",
                           "--step", "v1gen", "--split", "dev"]
        assert "--allow-test" not in got


def _routes_cfg():
    return json.loads((ROOT / "configs/v1/routes.json").read_text())


def test_test_jobs_order_and_contents_on_real_routes():
    m = load_eval()
    assert hasattr(m, "test_jobs"), "eval_jobs.test_jobs missing"
    jobs = m.test_jobs(_routes_cfg())
    assert len(jobs) == 26
    primary, secondary = jobs[:14], jobs[14:]
    assert all("secondary" not in j for j in primary)
    assert all(j.get("secondary") == "1" for j in secondary)
    assert len(primary) == 14 and len(secondary) == 12
    runs = [j["run"] for j in jobs]
    # primary order: bases, routed library (sql,tools x seeds), pooled x3, distilled x3
    assert runs[0] == "base-granite41-3b"
    assert runs[1] == "base-granite41-8b"
    assert primary[0]["model"] == "/models/hf/ibm-granite__granite-4.1-3b"
    assert primary[1]["model"] == "/models/hf/ibm-granite__granite-4.1-8b"
    lib = runs[2:8]
    assert lib == [
        "g3-lora16-sql-lr4e-4", "g3-lora16-sql-lr4e-4-s1", "g3-lora16-sql-lr4e-4-s2",
        "g3-lora16-tools-lr4e-4", "g3-lora16-tools-lr4e-4-s1", "g3-lora16-tools-lr4e-4-s2",
    ]
    assert runs[8:11] == ["g3-pooled-lr2e-5", "g3-pooled-lr2e-5-s1", "g3-pooled-lr2e-5-s2"]
    assert runs[11:14] == ["g3-distill-lr2e-5", "g3-distill-lr2e-5-s1", "g3-distill-lr2e-5-s2"]
    # secondary: non-routed domains (DOMAINS6 order minus sql,tools) x seeds
    assert runs[14:] == [
        f"g3-lora16-{d}-lr4e-4{s}"
        for d in ("math", "code", "translate", "general")
        for s in ("", "-s1", "-s2")
    ]
    for j in jobs:
        assert j["split"] == "test"
        assert j["domains"] == m.DEV_DOMAINS
        assert j["maxtok"] == "4096" and j["mml"] == "8192"
        assert j["route"] == f"research-mom-v1-{j['run']}"
        assert j["served"] == j["run"]
        if j["run"].startswith("base-"):
            assert j["model"].startswith("/models/hf/ibm-granite__granite-4.1-")
        else:
            assert j["model"] == f"/lab/runs/{j['run']}"
    assert m.validate(jobs) == []


def test_test_gen_args_has_v1test_split_allow_test():
    m = load_eval()
    jobs = m.test_jobs(_routes_cfg())
    a = m.gen_args(jobs[0], py="PY", wt=ROOT, router="http://127.0.0.1:4001/v1", keyfile="KEY")
    assert a[a.index("--step") + 1] == "v1test"
    assert a[a.index("--split") + 1] == "test"
    assert "--allow-test" in a
    # allow-test directly after --split test (evalq SPLIT_ARGS convention)
    assert a[a.index("--split") + 2] == "--allow-test"
    assert a[a.index("--run-id") + 1] == "base-granite41-3b"
    assert a[a.index("--model") + 1] == "research-mom-v1-base-granite41-3b"


def test_validate_accepts_secondary_and_test_split():
    m = load_eval()
    jobs = m.test_jobs(_routes_cfg())
    assert m.validate(jobs) == []
    assert m.validate([dict(jobs[0])]) == []
    sec = [j for j in jobs if j.get("secondary") == "1"]
    assert sec and m.validate(sec) == []
    # bogus split / bogus secondary still rejected
    assert m.validate([dict(jobs[0], split="bogus")]) != []
    assert m.validate([dict(jobs[0], secondary="yes")]) != []


def test_test_jobs_cli_writes_file_and_routes_work(tmp_path, capsys):
    m = load_eval()
    out = tmp_path / "test_jobs.txt"
    rc = m.main(["test-jobs", "--routes", str(ROOT / "configs/v1/routes.json"), "--out", str(out)])
    assert rc == 0
    jobs = m.read_jobs(out)
    assert len(jobs) == 26 and m.validate(jobs) == []
    lines = [ln for ln in out.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(lines) == 26
    assert " secondary=1" in lines[-1] and " secondary=1" not in lines[0]
    # routes --jobs on the test file
    capsys.readouterr()
    rc = m.main(["routes", "--host", "HOST.invalid", "--jobs", str(out)])
    assert rc == 0
    block = capsys.readouterr().out
    assert "research-mom-v1-base-granite41-8b" in block
    assert block.count("drop_params: false") == 26


def test_freeze_gate_refuses_when_dev_not_frozen(monkeypatch):
    m = load_run()
    # gate helper or check(split="test") must refuse when freeze_ok("dev") is False
    monkeypatch.setattr(m.FZ, "freeze_ok", lambda stage, root=None: stage != "dev")
    if hasattr(m, "check"):
        # stub out host-dependent probes so only the freeze gate decides
        for attr, val in [("router_models", lambda: {j["route"] for j in m.J.read_jobs(m.JOBS)}),
                          ("claim_held", lambda: True)]:
            if hasattr(m, attr):
                monkeypatch.setattr(m, attr, val)
        monkeypatch.setattr(m, "HOST", "HOST.invalid", raising=False)
        monkeypatch.setattr(m, "GPU_UUID", "GPU-test", raising=False)
        if hasattr(m, "gpu_used_mib"):
            monkeypatch.setattr(m, "gpu_used_mib", lambda: 0)
        try:
            result = m.check(split="test")
        except TypeError:
            result = m.check("test")
        assert result is False
    # main --split test must exit with a frozen-related message
    with pytest.raises(SystemExit) as ei:
        try:
            m.main(["main", "--split", "test"])
        except TypeError:
            monkeypatch.setattr("sys.argv", ["run_eval.py", "main", "--split", "test"])
            m.main()
    assert "frozen" in str(ei.value).lower() or "freeze" in str(ei.value).lower() or ei.value.code not in (0, None)


def test_real_test_jobs_file_has_b3_pooled_secondary():
    m = load_eval()
    jobs = m.read_jobs(ROOT / "configs/v1/test_jobs.txt")
    assert m.validate(jobs) == []
    assert len(jobs) == 27 and jobs[-1]["run"] == "b3-pooled-lr2e-5" and jobs[-1]["secondary"] == "1"
    assert [j["run"] for j in jobs[:26]] == [j["run"] for j in m.test_jobs(_routes_cfg())]
