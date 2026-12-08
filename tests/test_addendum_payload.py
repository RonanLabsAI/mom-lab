"""The addendum wrapper adds only the stated request fields; otherwise it sends what harness_d.generate sends."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness_d import generate as G  # noqa: E402

spec = importlib.util.spec_from_file_location("addendum_generate", ROOT / "scripts/addendum/addendum_generate.py")
AG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AG)
spec2 = importlib.util.spec_from_file_location("schema_generate", ROOT / "scripts/gate/schema_generate.py")
SGEN = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(SGEN)

SCHEMA = ROOT / "configs/gate/metar_schema.json"
ITEM = {"id": "spider-test-1", "messages": [{"role": "user", "content": "Write ..."}], "max_tokens": 512,
        "meta": {"db_id": "concert_singer"}}
BASE = ["--endpoint", "http://127.0.0.1:4001/v1", "--model", "research-mom-add-qwen3-4b", "--run-id", "r",
        "--step", "addB2", "--max-tokens-override", "4096"]


def test_unchanged_without_extras():
    a = AG.build_parser().parse_args(BASE)
    assert AG.make_payload_fn()(ITEM, a.model, a) == G.build_payload(ITEM, a.model, a)


def test_schema_field_identical_to_gate():
    a = AG.build_parser().parse_args(BASE + ["--schema", str(SCHEMA)])
    mine = AG.make_payload_fn(AG.load_schema(a.schema))(ITEM, a.model, a)
    gate = SGEN.make_payload_fn(SGEN.load_schema(str(SCHEMA)))(ITEM, a.model, a)
    assert mine == gate


def test_grammar_field_per_db():
    a = AG.build_parser().parse_args(BASE + ["--grammar-dir", str(ROOT / "configs/addendum/sql_grammar")])
    p = AG.make_payload_fn(grammars=AG.Grammars(a.grammar_dir))(ITEM, a.model, a)
    base = G.build_payload(ITEM, a.model, a)
    so = p.pop("structured_outputs")
    assert p == base
    assert so == {"grammar": (ROOT / "configs/addendum/sql_grammar/concert_singer.ebnf").read_text()}


def test_strict_suffix():
    g = AG.Grammars(ROOT / "configs/addendum/sql_grammar", ".strict.ebnf")
    assert g("concert_singer") == (ROOT / "configs/addendum/sql_grammar/concert_singer.strict.ebnf").read_text()


def test_samples_request():
    a = AG.build_parser().parse_args(BASE + ["--n", "5", "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                                             "--seed", "0"])
    p = AG.make_payload_fn(n=a.n)(ITEM, a.model, a)
    assert p["n"] == 5 and p["temperature"] == 0.6 and p["top_p"] == 0.95 and p["top_k"] == 20 and p["seed"] == 0
    assert p["chat_template_kwargs"] == {"enable_thinking": False}


def test_record_multi_choice():
    data = {"choices": [{"index": 1, "message": {"content": "b"}, "finish_reason": "length"},
                        {"index": 0, "message": {"content": "a"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 9}}
    r = AG.record("x", data, 1.23456)
    assert r == {"id": "x", "output": "a", "finish_reason": "stop", "n_out_tokens": 9, "latency_s": 1.2346,
                 "n_prompt_tokens": None, "outputs": ["a", "b"], "finish_reasons": ["stop", "length"]}


def test_record_single_is_harness_fields_plus_prompt_tokens():
    data = {"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3, "prompt_tokens": 700}}
    r = AG.record("x", data, 0.5)
    assert set(r) == {"id", "output", "finish_reason", "n_out_tokens", "latency_s", "n_prompt_tokens"}
    assert r["n_prompt_tokens"] == 700 and r["output"] == "a" and r["n_out_tokens"] == 3


def test_writer_end_to_end(tmp_path, monkeypatch):
    """The wrapper's writer sends harness_d's payload and writes one record per item, resumably."""
    import asyncio

    class FakeClient:
        def __init__(self):
            self.sent = []

        async def post(self, url, json):
            self.sent.append(json)

            class R:
                status_code = 200

                def json(self_inner):
                    return {"choices": [{"message": {"content": "SELECT 1"}, "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 4, "prompt_tokens": 10}}
            return R()

    a = AG.build_parser().parse_args(BASE)
    monkeypatch.setattr(AG.G, "build_payload", AG.make_payload_fn())
    c = FakeClient()
    out = tmp_path / "g.jsonl"
    items = [dict(ITEM, id="a"), dict(ITEM, id="b")]
    ok, fail = asyncio.run(AG.run_benchmark_n(c, a, "sql", "bird_dev", items, out))
    assert (ok, fail) == (2, 0) and len(out.read_text().splitlines()) == 2
    assert c.sent[0] == AG._BASE_BUILD(dict(items[0], _domain="sql"), a.model, a)
    assert asyncio.run(AG.run_benchmark_n(c, a, "sql", "bird_dev", items, out)) == (0, 0)  # resume: nothing to do


def test_schema_and_grammar_exclusive(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        AG.main(BASE + ["--schema", str(SCHEMA), "--grammar-dir", str(tmp_path)])
