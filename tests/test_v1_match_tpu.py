import importlib.util, json, os, subprocess, sys
from pathlib import Path
import pytest
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "v1" / "match_tpu.py"

def load():
    spec = importlib.util.spec_from_file_location("match_tpu", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def tok(name):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except Exception:
        pytest.skip(f"{name} not cached")

ROWS = [{"id": str(i), "domain": "sql", "messages": [{"role": "user", "content": f"Write SQL {i}."},
        {"role": "assistant", "content": "SELECT 1;"}]} for i in range(4)]

def test_is_kept_drop_rule():
    m = load()
    assert m.is_kept([1, 2], [-100, 2])
    assert not m.is_kept(list(range(8193)), [1] * 8193)
    assert not m.is_kept([1, 2], [-100, -100])

def test_compute_file_matches_render(tmp_path):
    m = load(); f = tmp_path / "sql.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    q, g = tok("Qwen/Qwen3-1.7B"), tok("ibm-granite/granite-4.1-3b")
    r = m.compute_file(f, q, g, workers=1)
    assert r["rows"] == 4
    for key in ("qwen", "granite"):
        assert r[key]["kept_rows"] == 4 and r[key]["dropped_rows"] == 0 and r[key]["tokens"] > 0
    assert r["granite"]["expected_updates"] == r["qwen"]["expected_updates"]
    assert r["granite"]["tokens_per_update"] == r["tokens_per_update_granite"]
    assert r["qwen"]["tokens_per_update"] == 65536
    assert r["qwen"]["expected_updates"] >= 1 and r["granite"]["expected_updates"] >= 1

def test_expected_updates_uses_train_planning():
    m = load()
    # micro_tokens 25 -> 5 rows per micro-batch; tpu 25 -> 1 micro per update; 4/epoch, 2 epochs = 8
    assert m.expected_updates([5] * 20, 25, micro_tokens=25, epochs=2, seed=0) == 8

def test_cli_small_fixture(tmp_path):
    f = tmp_path / "sql.jsonl"; out = tmp_path / "tpu.json"
    f.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    p = subprocess.run([sys.executable, str(MOD), "--files", str(f), "--out", str(out), "--workers", "1"],
                       capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert p.returncode == 0, p.stderr
    d = json.loads(out.read_text())
    assert d["mixtures"]["sql"]["rows"] == 4
