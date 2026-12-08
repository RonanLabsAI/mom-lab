"""V1 serving smoke (card "Serving smoke"): vLLM via the router vs transformers bf16 greedy.

Two steps, deliberately split:
  reference  INSIDE the mom-lab:v1 container on an RTX PRO 6000. Writes a JSON file:
             {max_new_tokens, records: [{id, target, token_ids, token_texts, top2_gaps}]}
             top2_gaps[i] = (top1 - top2) log-prob at the step that produced token i.
    python3 scripts/v1/serving_smoke.py reference --model /models/hf/ibm-granite__granite-4.1-3b \
        --target base=/models/hf/ibm-granite__granite-4.1-3b --prompts prompts.jsonl --out ref.json
             A target path holding adapter_config.json (or adapter/adapter_config.json)
             is applied as a LoRA adapter on --model; any other path is loaded as a full model.
  compare    on the Threadripper. Sends the same prompts to each target's route through
             the research router (logprobs requested), verdict per target: pass iff
             >= 18/20 token-identical AND every mismatch is a near-tie (reference top-2
             gap < 0.1 at the first diverging token). Cases: G3 base; G8 base; G3 with
             sql+tools adapters interleaved in one concurrent batch; G3-FP8 + 1 adapter
             (--consequence drop-fp8: a failure drops FP8 arms only, it does not stop V1).
    python3 scripts/v1/serving_smoke.py compare --reference ref.json --route base=research-mom-v1-... \
        --prompts prompts.jsonl --out verdict.json [--consequence stop|drop-fp8]

Prompts file: jsonl rows {id, messages} (20 dev prompts; the caller picks them).
The compare logic (first_divergence, compare, interleave) is pure and unit-tested.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROUTER = "http://127.0.0.1:4001/v1"
KEYFILE = "~/.config/litellm/key"
NEAR_TIE = 0.1
MIN_IDENTICAL = 18


# ---------- Deviation 2 rule (card, Deviations log) ----------
EARLY_TOKENS = 16
BF16_TIE = 0.25


def rule2(verdict: dict, calibration_identical: int) -> dict:
    """Deviation 2 pass rule over a compare verdict: every mismatch either diverges at or after EARLY_TOKENS, or at a
    bf16-resolution tie (reference top-2 gap <= BF16_TIE); and the identical count is at least the Qwen3-4B
    calibration's under the same protocol."""
    bad = [m for m in verdict["mismatches"] if m["divergence"] < EARLY_TOKENS and m["gap"] > BF16_TIE]
    ok = not bad and verdict["identical"] >= calibration_identical
    return {"pass": ok, "identical": verdict["identical"], "n": verdict["n"], "calibration_identical":
            calibration_identical, "early_non_tie": bad}


# ---------- pure compare logic (unit-tested) ----------
def first_divergence(ref: list, got: list):
    """Index of the first differing token, or None when identical."""
    for i, (a, b) in enumerate(zip(ref, got)):
        if a != b:
            return i
    return None if len(ref) == len(got) else min(len(ref), len(got))


def compare(refs: list[dict], got: list[dict]) -> dict:
    """Verdict over reference records vs router records [{id, target, tokens}]."""
    by_key = {(g["target"], g["id"]): g["tokens"] for g in got}
    per_target: dict[str, dict] = {}
    for r in refs:
        t = per_target.setdefault(r["target"], {"target": r["target"], "n": 0, "identical": 0, "mismatches": []})
        t["n"] += 1
        tokens = by_key.get((r["target"], r["id"]))
        if tokens is not None and tokens == r["token_texts"]:
            t["identical"] += 1
            continue
        div = first_divergence(r["token_texts"], tokens or [])
        gap = r["top2_gaps"][div] if div is not None and div < len(r["top2_gaps"]) else None
        t["mismatches"].append({"id": r["id"], "target": r["target"], "divergence": div,
                                "gap": gap, "near_tie": gap is not None and gap < NEAR_TIE})
    for t in per_target.values():
        t["pass"] = t["identical"] >= MIN_IDENTICAL and all(m["near_tie"] for m in t["mismatches"])
    allm = [m for t in per_target.values() for m in t["mismatches"]]
    return {"n": sum(t["n"] for t in per_target.values()),
            "identical": sum(t["identical"] for t in per_target.values()),
            "mismatches": allm, "per_target": per_target,
            "pass": bool(per_target) and all(t["pass"] for t in per_target.values())}


def interleave(*groups) -> list:
    """Round-robin merge of per-target (target, id) lists: one concurrent batch, targets interleaved."""
    out, pools = [], [list(g) for g in groups]
    while any(pools):
        for p in pools:
            if p:
                out.append(p.pop(0))
    return out


# ---------- reference step (container, GPU) ----------
def _is_adapter(path: Path) -> Path | None:
    for cand in (path, path / "adapter"):
        if (cand / "adapter_config.json").exists():
            return cand
    return None


def reference(model_path, targets, prompts, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    device = "cuda"
    cache: dict[str, object] = {}

    def load(target_path):
        if target_path not in cache:
            ad = _is_adapter(Path(target_path))
            base = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()
            if ad is not None:
                from peft import PeftModel
                cache[target_path] = PeftModel.from_pretrained(base, str(ad)).eval()
            elif target_path != model_path:
                cache[target_path] = AutoModelForCausalLM.from_pretrained(
                    target_path, torch_dtype=torch.bfloat16).to(device).eval()
            else:
                cache[target_path] = base
        return cache[target_path]

    records = []
    for name, path in targets:
        model = load(path)
        for p in prompts:
            text = tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True)
            ins = tok(text, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(**ins, max_new_tokens=max_new_tokens, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True)
            ids = out.sequences[0][ins["input_ids"].shape[1]:].tolist()
            gaps = []
            for score in out.scores[:len(ids)]:
                top = torch.log_softmax(score[0].float(), -1).topk(2).values.tolist()
                gaps.append(top[0] - top[1])
            records.append({"id": p["id"], "target": name, "token_ids": ids,
                            "token_texts": [tok.decode([i]) for i in ids], "top2_gaps": gaps})
    return {"model": model_path, "max_new_tokens": max_new_tokens, "records": records}


# ---------- compare step (Threadripper, router) ----------
def fetch_tokens(router, key, route, prompt, max_tokens):
    body = json.dumps({"model": route, "messages": prompt["messages"], "temperature": 0,
                       "top_p": 1, "seed": 0, "max_tokens": max_tokens, "logprobs": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(router.rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.load(r)
    content = data["choices"][0].get("logprobs", {}).get("content") or []
    return {"id": prompt["id"], "tokens": [c["token"] for c in content]}


def compare_main(a) -> int:
    ref = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    prompts = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    routes = dict(kv.split("=", 1) for kv in a.route)
    key = Path(a.key_file).expanduser().read_text().strip()
    refs = ref["records"]
    targets = sorted({r["target"] for r in refs})
    missing = [t for t in targets if t not in routes]
    if missing:
        print(f"no route for targets: {missing}", file=sys.stderr)
        return 2
    groups = [[(t, p["id"]) for p in prompts] for t in targets]
    order = interleave(*groups)  # base and adapters interleaved in one concurrent batch
    by_id = {p["id"]: p for p in prompts}
    got = []
    with ThreadPoolExecutor(max_workers=len(order) or 1) as ex:
        futs = {ex.submit(fetch_tokens, a.router, key, routes[t], by_id[i], ref["max_new_tokens"]): (t, i)
                for t, i in order}
        for f, (t, i) in futs.items():
            got.append({**f.result(), "target": t})
    verdict = compare(refs, got)
    verdict.update({"consequence": a.consequence, "router": a.router,
                    "routes": {t: routes[t] for t in targets}})
    if a.out:
        Path(a.out).write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps({"pass": verdict["pass"], "identical": verdict["identical"], "n": verdict["n"],
                      "consequence": a.consequence}))
    return 0 if verdict["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--model", required=True, help="base checkpoint (adapters are applied on it)")
    r.add_argument("--target", action="append", required=True, help="NAME=PATH (full model or adapter dir)")
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-new-tokens", type=int, default=512)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True)
    c.add_argument("--prompts", required=True)
    c.add_argument("--route", action="append", required=True, help="TARGET=research-mom-v1-<run>")
    c.add_argument("--router", default=ROUTER)
    c.add_argument("--key-file", default=KEYFILE)
    c.add_argument("--consequence", choices=["stop", "drop-fp8"], default="stop")
    c.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "reference":
        prompts = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
        targets = [kv.split("=", 1) for kv in a.target]
        out = reference(a.model, targets, prompts, a.max_new_tokens)
        Path(a.out).write_text(json.dumps(out), encoding="utf-8")
        print(json.dumps({"records": len(out["records"]), "out": a.out}))
        return 0
    return compare_main(a)


if __name__ == "__main__":
    sys.exit(main())
