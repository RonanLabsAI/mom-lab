import importlib.util
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "v1" / "trainer_smoke.py"

def load():
    spec = importlib.util.spec_from_file_location("trainer_smoke", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

ROWS = [{"id": str(i), "domain": "sql", "messages": [{"role": "user", "content": f"q{i}"},
        {"role": "assistant", "content": "SELECT 1;"}]} for i in range(100)]

def test_heldout_is_last_rows_and_prompts_disjoint_from_prefix():
    m = load()
    held, prompts = m.split_heldout(ROWS, n=64, prompt_n=10)
    assert [r["id"] for r in held] == [str(i) for i in range(36, 100)]
    assert len(prompts) == 10 and prompts[0]["messages"] == [{"role": "user", "content": "q36"}]

def test_min_limit_gives_at_least_30_updates():
    m = load()
    lengths = [10] * 200
    n = m.min_limit_for_updates(lengths, 100, min_updates=30, epochs=2, micro_tokens=100)
    assert m.count_updates(lengths[:n], 100, epochs=2, micro_tokens=100) >= 30
    assert m.count_updates(lengths[:n - 1], 100, epochs=2, micro_tokens=100) < 30

def test_arm_pass_logic():
    m = load()
    good = {"loss_chunked": 2.0, "loss_forward": 2.0005, "loss_before": 2.0, "loss_after": 1.5,
            "loss_in_memory": 1.5, "loss_reloaded": 1.5005, "grad_ok": True, "gen_ended": 9, "gen_total": 10}
    ok, fails = m.arm_pass(good)
    assert ok and fails == []
    for key, bad in [("loss_forward", 2.01), ("loss_after", 2.0), ("loss_reloaded", 1.51),
                     ("grad_ok", False), ("gen_ended", 8)]:
        d = dict(good); d[key] = bad
        ok, fails = m.arm_pass(d)
        assert not ok and fails

def test_gradients_and_generation_helpers():
    torch = pytest.importorskip("torch")
    m = load()
    lin = torch.nn.Linear(4, 3)
    loss = lin(torch.randn(2, 4)).sum(); loss.backward()
    ok, _ = m.check_gradients(lin)
    assert ok
    assert m.ends_with_eos([1, 2, 99], 99) and not m.ends_with_eos([1, 2], 99)
    assert m.generation_count([[1, 99], [1, 2]], 99) == 1

def test_heldout_losses_agree_tiny_granite():
    torch = pytest.importorskip("torch"); pytest.importorskip("transformers")
    from transformers import GraniteConfig, GraniteForCausalLM
    m = load()
    cfg = GraniteConfig(vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, logits_scaling=10.0,
                        embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0078125,
                        tie_word_embeddings=True)
    torch.manual_seed(0); model = GraniteForCausalLM(cfg).eval()
    ids = torch.randint(0, 257, (2, 9)); lab = ids.clone(); lab[:, :4] = -100
    batch = (ids, torch.ones_like(ids), lab)
    chunked, forward = m.heldout_losses(model, batch)
    assert abs(chunked - forward) < 1e-3
