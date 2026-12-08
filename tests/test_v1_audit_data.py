import importlib.util, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "v1" / "audit_data.py"

def load():
    spec = importlib.util.spec_from_file_location("audit_data", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))

def test_audit_counts_and_examples(tmp_path):
    m = load(); f = tmp_path / "x.jsonl"
    write(f, [
        {"id": "a", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi <think>"}]},
        {"id": "b", "messages": [{"role": "user", "content": "Qwen made this <|im_end|>"}]},
        {"id": "c", "messages": [{"role": "user", "content": "clean"}]},
    ])
    r = m.audit_file(f)
    assert r["rows"] == 3 and r["system_rows"] == 1 and r["system_example_ids"] == ["a"]
    assert r["hits"]["<think>"]["count"] == 1 and r["hits"]["<think>"]["example_ids"] == ["a"]
    assert r["hits"]["<|im_end|>"]["count"] == 1
    assert r["hits"]["Qwen"]["count"] == 1 and r["hits"]["Qwen"]["example_ids"] == ["b"]
    assert r["hits"]["</think>"]["count"] == 0

def test_audit_examples_capped_at_5(tmp_path):
    m = load(); f = tmp_path / "x.jsonl"
    write(f, [{"id": str(i), "messages": [{"role": "user", "content": "Qwen"}]} for i in range(7)])
    r = m.audit_file(f)
    assert r["hits"]["Qwen"]["count"] == 7 and len(r["hits"]["Qwen"]["example_ids"]) == 5

def test_cli_exit_codes_and_output(tmp_path):
    f = tmp_path / "x.jsonl"; out = tmp_path / "o.json"
    write(f, [{"id": "b", "messages": [{"role": "user", "content": "Qwen only"}]}])
    p = subprocess.run([sys.executable, str(MOD), "--files", str(f), "--out", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "Qwen" in p.stdout
    assert json.loads(out.read_text())["files"][0]["hits"]["Qwen"]["count"] == 1
    write(f, [{"id": "a", "messages": [{"role": "system", "content": "s"}]}])
    p = subprocess.run([sys.executable, str(MOD), "--files", str(f), "--out", str(out)], capture_output=True, text=True)
    assert p.returncode == 1
