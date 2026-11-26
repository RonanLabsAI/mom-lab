"""Addendum generation wrapper (preregs/2026-11-26-addendum-baselines.md), modelled on scripts/gate/schema_generate.py.

harness_d.generate with optional request additions; without any of them the request is exactly what
harness_d.generate sends (tests/test_addendum_payload.py), and harness_d/ is not edited:
  --schema PATH        response_format = {"type": "json_schema", "json_schema": {"name": "metar", "schema": <file>,
                       "strict": true}}   (B1, B4; identical to the gate)
  --grammar-dir DIR    structured_outputs = {"grammar": <DIR/<item meta.db_id><--grammar-suffix>>}   (B2 grammar
                       arms; per-database EBNF from scripts/addendum/sql_grammar.py)
  --n K                n = K completions per request (B2 exec-guided samples). Each record then also holds
                       "outputs" (K strings) and "finish_reasons"; "output" is the first, n_out_tokens the total.
Every record carries harness_d's fields (id, output, finish_reason, n_out_tokens, latency_s) plus n_prompt_tokens
(usage.prompt_tokens), which Track A3 uses to check its tokenizer counts against the server.
  --api-key-file F     router key sent as a Bearer header (never logged)
Amendment 2 (block B6) only, off by default (records then equal the B1-B5 ones):
  --reasoning-fallback when the reply's content is empty and the server put the whole completion in the reasoning field
                       (the model wrote no </think>), that completion is the output; "think_block": false marks it
  --two-stage-base R   stage 1: the same request (thinking, sampling) to base route R, cached per item in
                       --stage1-cache DIR/<bench>.jsonl (shared by the three adapter seeds); stage 2: the adapter
                       (--model) continues the assistant turn "<think>\n<stage-1 reasoning>\n</think>\n\n" greedily
                       (T 0, seed 0, 4,096 new tokens; continue_final_message). Output = stage 2's answer;
                       n_out_tokens = stage 1 + stage 2. A truncated stage 1 is recorded as truncated, no stage 2.

usage (from the repo root):
  python -P scripts/addendum/addendum_generate.py <harness_d.generate args> [--schema P] [--grammar-dir D] [--n K]
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from harness_d import generate as G  # noqa: E402

_BASE_BUILD = G.build_payload
_BASE_RUN = G.run_benchmark


def load_schema(path):
    return json.loads(Path(path).read_text()) if path else None


class Grammars:
    """db_id -> EBNF text, read once per database."""

    def __init__(self, d, suffix=".ebnf"):
        self.d, self.suffix, self.cache = Path(d), suffix, {}

    def __call__(self, db_id: str) -> str:
        if db_id not in self.cache:
            p = self.d / f"{db_id}{self.suffix}"
            if not p.exists():
                raise FileNotFoundError(f"no grammar for db {db_id}: {p}")
            self.cache[db_id] = p.read_text()
        return self.cache[db_id]


def make_payload_fn(schema=None, grammars=None, n=1):
    def build(item, model, args):
        p = _BASE_BUILD(item, model, args)
        if schema is not None:
            p["response_format"] = {"type": "json_schema",
                                    "json_schema": {"name": "metar", "schema": schema, "strict": True}}
        if grammars is not None:
            p["structured_outputs"] = {"grammar": grammars((item.get("meta") or {})["db_id"])}
        if n > 1:
            p["n"] = n
        return p
    return build


def reasoning_of(msg: dict) -> str:
    return (msg or {}).get("reasoning_content") or (msg or {}).get("reasoning") or ""


def record(item_id: str, data: dict, lat: float, reasoning_fallback: bool = False) -> dict:
    """One output record from a chat completion with one or more choices (same fields as harness_d.generate)."""
    chs = sorted(data["choices"], key=lambda c: c.get("index", 0))
    usage = data.get("usage") or {}
    outs = [(c.get("message") or {}).get("content") or "" for c in chs]
    rec = {"id": item_id, "output": outs[0], "finish_reason": chs[0].get("finish_reason"),
           "n_out_tokens": usage.get("completion_tokens"), "latency_s": round(lat, 4),
           "n_prompt_tokens": usage.get("prompt_tokens")}
    if reasoning_fallback:
        rz = reasoning_of(chs[0].get("message"))
        rec["think_block"] = bool(outs[0]) or not rz
        if not outs[0] and rz:
            rec["output"] = rz
    if len(chs) > 1:
        rec["outputs"] = outs
        rec["finish_reasons"] = [c.get("finish_reason") for c in chs]
    return rec


async def run_benchmark_n(client, args, domain, bench, items, out_path: Path):
    """harness_d.generate.run_benchmark (same requests, resumable by id), writing record(): every choice of a
    multi-choice response, and the prompt token count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {g["id"] for g in G.C.read_jsonl(out_path)} if out_path.exists() else set()
    todo = [dict(it, _domain=domain) for it in items if it["id"] not in done]
    print(f"[{domain}/{bench}] {len(items)} items, {len(done)} done, {len(todo)} to run (n={args.n})", flush=True)
    if not todo:
        return 0, 0
    sem = asyncio.Semaphore(args.concurrency)
    url = args.endpoint.rstrip("/") + "/chat/completions"
    n_ok = n_fail = 0
    fout = open(out_path, "a", encoding="utf-8")

    async def one(it):
        nonlocal n_ok, n_fail
        async with sem:
            try:
                data, lat = await G.call_model(client, url, G.build_payload(it, args.model, args), args.retries,
                                               args.backoff)
                if len(data["choices"]) != args.n:
                    raise RuntimeError(f"expected {args.n} choices, got {len(data['choices'])}")
                fout.write(json.dumps(record(it["id"], data, lat, args.reasoning_fallback), ensure_ascii=False)
                           + "\n")
                fout.flush()
                n_ok += 1
            except Exception as e:  # not written -> retried on resume
                n_fail += 1
                print(f"  FAIL {it['id']}: {e}", file=sys.stderr, flush=True)

    try:
        await asyncio.gather(*(one(it) for it in todo))
    finally:
        fout.close()
    return n_ok, n_fail


STAGE2 = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 4096}


def stage2_payload(item, model, reasoning: str) -> dict:
    """Adapter continues the assistant turn after the base model's reasoning (Amendment 2, B6 two-stage)."""
    msgs = list(item["messages"]) + [{"role": "assistant", "content": "<think>\n" + reasoning.strip() + "\n</think>\n\n"}]
    return dict(STAGE2, model=model, messages=msgs, add_generation_prompt=False, continue_final_message=True,
                chat_template_kwargs={"enable_thinking": True})


async def run_benchmark_two_stage(client, args, domain, bench, items, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {g["id"] for g in G.C.read_jsonl(out_path)} if out_path.exists() else set()
    cache_p = Path(args.stage1_cache) / f"{bench}.jsonl"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = {g["id"]: g for g in G.C.read_jsonl(cache_p)} if cache_p.exists() else {}
    todo = [dict(it, _domain=domain) for it in items if it["id"] not in done]
    print(f"[{domain}/{bench}] {len(items)} items, {len(done)} done, {len(todo)} to run (two-stage, "
          f"{sum(it['id'] in cache for it in todo)} stage-1 cached)", flush=True)
    if not todo:
        return 0, 0
    sem = asyncio.Semaphore(args.concurrency)
    url = args.endpoint.rstrip("/") + "/chat/completions"
    n_ok = n_fail = 0
    fout, fcache = open(out_path, "a", encoding="utf-8"), open(cache_p, "a", encoding="utf-8")

    async def one(it):
        nonlocal n_ok, n_fail
        async with sem:
            try:
                s1 = cache.get(it["id"])
                if s1 is None:
                    data, lat1 = await G.call_model(client, url, G.build_payload(it, args.two_stage_base, args),
                                                    args.retries, args.backoff)
                    ch, u = data["choices"][0], data.get("usage") or {}
                    s1 = {"id": it["id"], "reasoning": reasoning_of(ch.get("message")),
                          "output": (ch.get("message") or {}).get("content") or "",
                          "finish_reason": ch.get("finish_reason"), "n_out_tokens": u.get("completion_tokens"),
                          "n_prompt_tokens": u.get("prompt_tokens"), "latency_s": round(lat1, 4)}
                    fcache.write(json.dumps(s1, ensure_ascii=False) + "\n")
                    fcache.flush()
                rec = {"id": it["id"], "stage1_output": s1["output"], "stage1_finish": s1["finish_reason"],
                       "stage1_out_tokens": s1["n_out_tokens"], "stage1_prompt_tokens": s1["n_prompt_tokens"]}
                if s1["finish_reason"] == "length" or not s1["reasoning"]:
                    rec.update(output="", finish_reason="length" if s1["finish_reason"] == "length" else "no_reasoning",
                               n_out_tokens=s1["n_out_tokens"], latency_s=s1["latency_s"],
                               n_prompt_tokens=s1["n_prompt_tokens"])
                else:
                    data, lat2 = await G.call_model(client, url, stage2_payload(it, args.model, s1["reasoning"]),
                                                    args.retries, args.backoff)
                    r2 = record(it["id"], data, lat2, reasoning_fallback=True)
                    rec.update(output=r2["output"], finish_reason=r2["finish_reason"],
                               n_out_tokens=(s1["n_out_tokens"] or 0) + (r2["n_out_tokens"] or 0),
                               stage2_out_tokens=r2["n_out_tokens"], stage2_prompt_tokens=r2["n_prompt_tokens"],
                               n_prompt_tokens=s1["n_prompt_tokens"], latency_s=round(s1["latency_s"] + lat2, 4))
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += 1
            except Exception as e:  # not written -> retried on resume
                n_fail += 1
                print(f"  FAIL {it['id']}: {e}", file=sys.stderr, flush=True)

    try:
        await asyncio.gather(*(one(it) for it in todo))
    finally:
        fout.close()
        fcache.close()
    return n_ok, n_fail


def auth_httpx(key):
    import types
    import httpx

    class AuthClient(httpx.AsyncClient):
        def __init__(self, *a, **kw):
            if key:
                kw.setdefault("headers", {})["Authorization"] = f"Bearer {key}"
            super().__init__(*a, **kw)

    return types.SimpleNamespace(AsyncClient=AuthClient, Limits=httpx.Limits, Timeout=httpx.Timeout,
                                 HTTPError=httpx.HTTPError)


def build_parser():
    ap = G.build_parser()
    ap.prog = "python -P scripts/addendum/addendum_generate.py"
    ap.add_argument("--schema", help="JSON schema file; adds response_format json_schema (strict)")
    ap.add_argument("--grammar-dir", help="per-database EBNF directory; adds structured_outputs.grammar")
    ap.add_argument("--grammar-suffix", default=".ebnf", help=".ebnf (default) or .strict.ebnf (fallback)")
    ap.add_argument("--n", type=int, default=1, help="completions per request (exec-guided samples)")
    ap.add_argument("--api-key-file", help="file holding the LiteLLM router key (sent as a Bearer header)")
    ap.add_argument("--reasoning-fallback", action="store_true", help="B6: empty content -> the reasoning field")
    ap.add_argument("--two-stage-base", help="B6 two-stage: base route for stage 1 (reasoning)")
    ap.add_argument("--stage1-cache", help="B6 two-stage: stage-1 cache directory")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.schema and args.grammar_dir:
        sys.exit("--schema and --grammar-dir are exclusive")
    grammars = Grammars(args.grammar_dir, args.grammar_suffix) if args.grammar_dir else None
    G.build_payload = make_payload_fn(load_schema(args.schema), grammars, args.n)
    G.run_benchmark = run_benchmark_n
    if args.two_stage_base:
        if not args.stage1_cache or args.n != 1 or args.schema or args.grammar_dir:
            sys.exit("--two-stage-base needs --stage1-cache, n=1, no schema/grammar")
        G.run_benchmark = run_benchmark_two_stage
    if args.api_key_file:
        G.httpx = auth_httpx(Path(args.api_key_file).expanduser().read_text().strip())
    rc = asyncio.run(G.amain(args))
    rdir = G.C.run_dir(args.step, args.run_id, Path(args.results_root))
    mp = rdir / "metadata.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta["addendum"] = {"schema_path": args.schema, "grammar_dir": args.grammar_dir,
                        "grammar_suffix": args.grammar_suffix if args.grammar_dir else None, "n": args.n,
                        "wrapper": "scripts/addendum/addendum_generate.py",
                        "reasoning_fallback": args.reasoning_fallback, "two_stage_base": args.two_stage_base,
                        "stage2": STAGE2 if args.two_stage_base else None}
    mp.write_text(json.dumps(meta, indent=2))
    sys.exit(rc)


if __name__ == "__main__":
    main()
