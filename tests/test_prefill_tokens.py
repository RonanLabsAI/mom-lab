"""Tests for scripts/paper/prefill_tokens.py (plan 2026-11-26-mom-arxiv.md, Task A3).

Needs transformers and the Qwen3 tokenizer files: set QWEN3_TOK_ROOT to a dir with Qwen3-{1.7B,4B,8B,14B,32B}/
(tokenizer.json, tokenizer_config.json, config.json, README.md). Skipped otherwise. data_partd_f/eval is gitignored;
it is read from MOM_MAIN (default: the sibling main checkout ../mom-lab).
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import prefill_tokens as P  # noqa: E402

TOK_ROOT = os.environ.get("QWEN3_TOK_ROOT")
MAIN = Path(os.environ.get("MOM_MAIN", str(ROOT.parent / "mom-lab")))
pytestmark = pytest.mark.skipif(not TOK_ROOT or not (Path(TOK_ROOT) / "Qwen3-4B").exists(),
                                reason="QWEN3_TOK_ROOT with Qwen3 tokenizer files not set")


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    return P.load_tokenizer(Path(TOK_ROOT))


def items(root, task, n=None):
    rows = P.read_jsonl(P.resolve_prompt_file(root, task, MAIN))
    return rows[:n] if n else rows


def test_tokenizer_shared_across_sizes():
    meta = P.check_tokenizers(Path(TOK_ROOT))
    assert meta["identical_across_models"] and set(meta["models_checked"]) == set(P.MODELS)


@pytest.mark.parametrize("root,thinking", [("data_partd_f", False), ("data_partd_f", True), ("data_gate_fs", False)])
def test_five_shot_static_prefix_identical(tok, root, thinking):
    its = items(root, "metar")
    ids = P.count_items(tok, its, thinking)
    ex = {P.exemplar_prefix_len(tok, x) for x in ids}
    assert len(ex) == 1 and ex.pop() > 3000  # 5 worked examples, same length for every item
    k = P.exemplar_prefix_len(tok, ids[0])
    assert len({tuple(x[:k]) for x in ids}) == 1  # ...and the same tokens
    assert P.lcp(ids) >= k  # the all-item shared prefix covers at least the exemplar turns
    # the prefix is exactly the 5 exemplar turns rendered by the template
    text = P.render(tok, its[0]["messages"], thinking)
    assert text.count("<|im_start|>user") == 6 and "<|im_start|>system" not in text
    assert tok.decode(ids[0][:k]) == text[: text.rindex("<|im_start|>user")]


def test_counts_positive_and_deterministic(tok):
    for root in ("data_partd_c", "data_partd_f"):
        for task in ("metar", "medcalc"):
            its = items(root, task, 25)
            for thinking in (False, True):
                a = [len(x) for x in P.count_items(tok, its, thinking)]
                b = [len(x) for x in P.count_items(tok, its, thinking)]
                assert a == b and all(n > 0 for n in a)
            # thinking off appends the empty "<think>\n\n</think>\n\n" block to the generation prompt
            off = P.encode(tok, its[0]["messages"], False)
            on = P.encode(tok, its[0]["messages"], True)
            assert len(off) > len(on) and off[: len(on)] == on


def test_output_json(tmp_path):
    out = tmp_path / "prefill.json"
    assert P.main(["--tok-root", TOK_ROOT, "--main", str(MAIN), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["note"] == "tokenizer count, not vLLM usage"
    for r in d["arms"]:
        for k in ("input_tokens_mean", "output_tokens_mean", "flops_per_item", "params"):
            assert r[k] > 0, (r["arm"], k)
        assert 0 < r["static_prefix_tokens"] <= r["input_tokens_min"]
    # deterministic: identical to the committed analysis file when that exists
    committed = ROOT / "results" / "analysis" / "prefill_tokens.json"
    if committed.exists():
        assert json.loads(committed.read_text())["arms"] == d["arms"]
