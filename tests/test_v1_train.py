"""V1 trainer changes (preregs/2026-11-27-v1-granite.md, "What changes" 1-2): family-aware answer terminator and
the model's own logit scaling in the loss. Tokenizers from the local HF cache (Qwen/Qwen3-1.7B,
ibm-granite/granite-4.1-3b); the loss test builds a tiny random Granite on CPU."""
import importlib.util
import os
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v1_train", ROOT / "train" / "train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

EX = {"id": "e", "domain": "sql", "messages": [{"role": "user", "content": "Write SQL."},
                                               {"role": "assistant", "content": "```sql\nSELECT 1;\n```"}]}


def tok(name):
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except Exception:
        pytest.skip(f"{name} tokenizer not cached")


def test_qwen_render_unchanged():
    t = tok("Qwen/Qwen3-1.7B")
    ids, lab = T.render(t, EX, False)
    prompt = t.apply_chat_template(EX["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    p = t(prompt, add_special_tokens=False)["input_ids"]
    a = t(EX["messages"][-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    assert ids == p + a and lab == [-100] * len(p) + a


def test_granite_render_is_template_rendering():
    t = tok("ibm-granite/granite-4.1-3b")
    assert T.turn_end(t) == "<|end_of_text|>\n"
    ids, lab = T.render(t, EX, False)
    full = t.apply_chat_template(EX["messages"], tokenize=False)
    assert t.decode(ids) == full
    assert "system" not in full  # no default system message without tools/documents
    sup = [x for x in lab if x != -100]
    assert t.decode(sup) == EX["messages"][-1]["content"] + "<|end_of_text|>\n"
    assert t.convert_tokens_to_ids("<|end_of_text|>") == t.eos_token_id == 100257


def test_granite_template_ignores_enable_thinking():
    t = tok("ibm-granite/granite-4.1-3b")
    m = EX["messages"][:-1]
    assert t.apply_chat_template(m, tokenize=False, add_generation_prompt=True) == \
        t.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@pytest.mark.parametrize("scaling", [10.0, 1.0])
def test_chunked_loss_equals_model_loss(scaling):
    from transformers import GraniteConfig, GraniteForCausalLM
    cfg = GraniteConfig(vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, logits_scaling=scaling,
                        embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0078125,
                        tie_word_embeddings=True)
    torch.manual_seed(0)
    m = GraniteForCausalLM(cfg).eval()
    ids = torch.randint(0, 257, (2, 9))
    att = torch.ones_like(ids)
    lab = ids.clone()
    lab[:, :4] = -100
    n_sup = int((lab[:, 1:] != -100).sum())
    with torch.no_grad():
        ours = T.chunked_loss(m, ids, att, lab, n_sup)
        ref = m(input_ids=ids, attention_mask=att, labels=lab).loss
    assert abs(float(ours) - float(ref)) < 1e-4
