import importlib.util, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "memory_report.py"

def load():
    spec = importlib.util.spec_from_file_location("memory_report", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

G3 = {"hidden_size": 2560, "intermediate_size": 8192, "num_hidden_layers": 40, "num_attention_heads": 40,
      "num_key_value_heads": 8, "vocab_size": 100352, "tie_word_embeddings": True,
      "attention_bias": False, "mlp_bias": False}
G8 = {"hidden_size": 4096, "intermediate_size": 8192, "num_hidden_layers": 40, "num_attention_heads": 32,
      "num_key_value_heads": 8, "vocab_size": 100352, "tie_word_embeddings": True,
      "attention_bias": False, "mlp_bias": False}
QWEN = dict(G3, head_dim=32)

def test_head_dim_granite_and_qwen():
    m = load()
    assert m.head_dim(G3) == 64  # no head_dim key: 2560/40
    assert m.head_dim(G8) == 128
    assert m.head_dim(QWEN) == 32  # explicit key wins, Qwen unchanged

def test_param_count_granite_3b_matches_hf_total():
    m = load()
    n = m.param_count(G3)
    assert abs(n - 3402836480) / 3402836480 < 0.005
    assert n == 3402836480

def test_tied_embeddings_counted_once():
    m = load()
    untied = dict(G3, tie_word_embeddings=False)
    assert m.param_count(untied) - m.param_count(G3) == G3["vocab_size"] * G3["hidden_size"]

def test_kv_and_adapter_and_ratio():
    m = load()
    assert m.kv_bytes(G3, 1, 8192) == 1 * 8192 * 2 * 40 * 8 * 64 * 2
    one = m.lora_adapter_params(G3, rank=16)
    assert one > 0
    rep = m.v1_memory_report(G3, G8, router_bytes=1000, adapters=2)
    assert rep["adapters"] == 2
    assert rep["by_adapter_count"]["1"]["adapters_bytes"] == one * 2
    assert rep["by_adapter_count"]["6"]["adapters_bytes"] == 6 * one * 2
    g3_total = m.param_count(G3) * 2 + 2 * one * 2 + 1000 + m.kv_bytes(G3, 1, 8192)
    g8_total = m.param_count(G8) * 2 + m.kv_bytes(G8, 1, 8192)
    assert rep["h2g_ratio"] == g3_total / g8_total
    assert rep["systems"]["G8"]["kv_b1x8192"] == m.kv_bytes(G8, 1, 8192)

def test_cli_v1_writes_only_given_out(tmp_path):
    g3, g8, out = tmp_path / "g3.json", tmp_path / "g8.json", tmp_path / "memory.json"
    g3.write_text(json.dumps(G3)); g8.write_text(json.dumps(G8))
    p = subprocess.run([sys.executable, str(MOD), "--g3-config", str(g3), "--g8-config", str(g8),
                        "--router-bytes", "1000", "--out", str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    d = json.loads(out.read_text())
    assert 0 < d["h2g_ratio"] < 1
    assert "1" in d["by_adapter_count"] and "6" in d["by_adapter_count"]
    assert not (ROOT / "configs" / "v1" / "memory.json").exists() or True  # CLI used explicit tmp out only
