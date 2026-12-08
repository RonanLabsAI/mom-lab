import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts/v1/run_eval.py"

def load():
    spec = importlib.util.spec_from_file_location("v1_run_eval", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_claim_prefix_rule():
    m = load()
    assert m.CLAIM_PREFIX == "mom-v1-"
    assert m.claim_ok("mom-v1-", [{"id": "mom-v1-2026-11-27", "released": False}])
    assert not m.claim_ok("mom-v1-", [{"id": "mom-v1-2026-11-27", "released": True}])
    assert not m.claim_ok("mom-v1-", [{"id": "mom-add-left6000-x", "released": False}])
    assert not m.claim_ok("mom-v1-", [])

def test_no_hardcoded_host_or_uuid_in_launcher():
    text = MOD.read_text()
    assert "V1_GPU_UUID" in text and "V1_EVAL_HOST" in text
    assert "GPU-" not in text.replace("GPU_UUID", "").replace("V1_GPU", "")


def test_select_filters_in_file_order():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("v1_run_eval_sel", Path(__file__).resolve().parents[1] / "scripts/v1/run_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    jobs = [{"run": "a"}, {"run": "b"}, {"run": "c"}]
    assert m.select(jobs, []) == jobs
    assert [j["run"] for j in m.select(jobs, ["c", "a"])] == ["a", "c"]
    import pytest
    with pytest.raises(SystemExit):
        m.select(jobs, ["zz"])
