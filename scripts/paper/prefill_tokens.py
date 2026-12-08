"""Prompt (prefill) token counts for the METAR and MedCalc arms of Table 4 (tab:niche) and the gate table (tab:gate).

Plan docs/superpowers/plans/2026-11-26-mom-arxiv.md, Task A3. CPU only, no model run, deterministic.

For every arm, each test item's frozen prompt file row is rendered with the Qwen3 chat template exactly as the harness
sends it to vLLM (harness_d/generate.py build_payload: item["messages"] as-is, no system turn, add_generation_prompt,
chat_template_kwargs.enable_thinking as the arm ran), then tokenized with the Qwen3 tokenizer (no special tokens
added; the template already emits them). Reported per arm:
  static_prefix_tokens      longest token prefix shared by ALL test items of the arm (what a prefix cache can reuse
                            across items; vLLM caches whole 16-token blocks, so the block-floored value is also given)
  exemplar_prefix_tokens    tokens before the item's own (last) user turn: system (none) + few-shot turns. Identical
                            across items for METAR 5-shot; per calculator for MedCalc 1-shot (also reported as a
                            per-calculator shared prefix)
  input_tokens_mean         per-item prompt tokens (whole rendered prompt)
  output_tokens_mean        from results/analysis/partd_f.json / gate_metar_schema.json cost_per_item (vLLM
                            completion_tokens; thinking arms include the trace; seed-mean where the JSON is)
  flops_per_item            2 x params x (input + output)  (dense forward approximation; attention-score FLOPs and
                            LoRA FLOPs ignored), plus the same with the all-item static prefix served from cache
  ratios to the 4B task adapter of the same task: output, total tokens, FLOPs

Counts are tokenizer counts, not vLLM usage.prompt_tokens (the generations store only completion_tokens).

Tokenizer: Qwen3-1.7B/4B/8B/14B/32B tokenizer.json and tokenizer_config.json (incl. chat template) are checked to be
byte-identical; counting uses Qwen3-4B. Parameter counts are the "Number of Parameters" line of each Qwen model card
(README.md, fetched with the tokenizer files), cross-checked against a count derived from config.json.

usage:  <venv>/bin/python -I scripts/paper/prefill_tokens.py --tok-root DIR [--main ../mom-lab]
        DIR holds Qwen3-{1.7B,4B,8B,14B,32B}/{tokenizer.json,tokenizer_config.json,config.json,README.md}
        (e.g. huggingface_hub.hf_hub_download(f"Qwen/{m}", f, local_dir=f"DIR/{m}")); env QWEN3_TOK_ROOT also works.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
OUT = WT / "results" / "analysis" / "prefill_tokens.json"
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B"]
SIZE2MODEL = {"1.7B": "Qwen3-1.7B", "4B": "Qwen3-4B", "8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}
TOK_FILES = ["tokenizer.json", "tokenizer_config.json"]
BLOCK = 16  # vLLM default KV block size: prefix caching reuses whole blocks only
NOTE = "tokenizer count, not vLLM usage"

# root -> (relative eval dir per task, freeze manifest that pins the test file)
TASK_REL = {"metar": "eval/aviation/metar/test.jsonl", "medcalc": "eval/medcalc/medcalc/test.jsonl"}

F = "results/analysis/partd_f.json"
G = "results/analysis/gate_metar_schema.json"
# (table, label, size, root, thinking, adapter, out-token source (file, cost_per_item key)); tasks given per row
ARMS = [
    # Table 4 (tab:niche): rows x {metar, medcalc}
    ("niche", "4B zero-shot", "4B", "data_partd_c", False, None, (F, "4B zero-shot")),
    ("niche", "4B few-shot", "4B", "data_partd_f", False, None, (F, "4B few-shot")),
    ("niche", "4B few-shot + thinking", "4B", "data_partd_f", True, None, (F, "4B few-shot+thinking")),
    ("niche", "8B zero-shot", "8B", "data_partd_c", False, None, (F, "8B zero-shot")),
    ("niche", "8B few-shot", "8B", "data_partd_f", False, None, (F, "8B few-shot")),
    ("niche", "8B thinking", "8B", "data_partd_c", True, None, (F, "8B thinking")),
    ("niche", "8B few-shot + thinking", "8B", "data_partd_f", True, None, (F, "8B few-shot+thinking")),
    ("niche", "14B zero-shot", "14B", "data_partd_c", False, None, (F, "14B zero-shot")),
    ("niche", "32B zero-shot", "32B", "data_partd_c", False, None, (F, "32B zero-shot")),
    ("niche", "32B thinking", "32B", "data_partd_c", True, None, (F, "32B thinking")),
    ("niche", "1.7B + task adapter", "1.7B", "data_partd_c", False, "1.7B+{task}", (F, "1.7B+{task}")),
    ("niche", "4B + task adapter", "4B", "data_partd_c", False, "4B+{task}", (F, "4B+{task}")),
]
GATE_ARMS = [
    # gate table (tab:gate), METAR only; roots/think from configs/gate/gate_jobs.txt
    ("gate", "4B + METAR adapter", "4B", "data_partd_c", False, "4B+metar", (F, "4B+metar")),
    ("gate", "8B zero-shot (no schema)", "8B", "data_partd_c", False, None, (G, "8B zero-shot (gate, no schema)")),
    ("gate", "8B five-shot (no schema)", "8B", "data_partd_f", False, None, (G, "8B few-shot (gate, no schema)")),
    ("gate", "8B zero-shot + schema", "8B", "data_gate_zs", False, None, (G, "8B zero-shot + schema")),
    ("gate", "8B five-shot + schema", "8B", "data_gate_fs", False, None, (G, "8B few-shot + schema")),
    ("gate", "8B five-shot + thinking + schema (seed 0)", "8B", "data_gate_fs", True, None,
     (G, "8B few-shot+thinking + schema s0")),
    ("gate", "32B zero-shot (no schema)", "32B", "data_partd_c", False, None, (G, "32B zero-shot (gate, no schema)")),
    ("gate", "32B five-shot (no schema)", "32B", "data_partd_f", False, None, (G, "32B few-shot (gate, no schema)")),
    ("gate", "32B zero-shot + schema", "32B", "data_gate_zs", False, None, (G, "32B zero-shot + schema")),
    ("gate", "32B five-shot + schema", "32B", "data_gate_fs", False, None, (G, "32B few-shot + schema")),
    ("gate", "32B thinking + schema (seed 0)", "32B", "data_gate_zs", True, None, (G, "32B thinking + schema s0")),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- frozen inputs

def frozen_hashes() -> dict[str, str]:
    """relative path -> sha256 pinned by the freeze manifests."""
    pins = {}
    for man in [WT / "data_partd_c" / "SHA256SUMS", WT / "artifacts" / "PARTD_F_FREEZE.sha256",
                WT / "configs" / "gate" / "schema_prompts.sha256"]:
        for line in man.read_text().splitlines():
            if line.strip():
                h, p = line.split(None, 1)
                pins[p.strip()] = h
    return pins


def resolve_prompt_file(root: str, task: str, main: Path) -> Path:
    rel = f"{root}/{TASK_REL[task]}"
    for base in (WT, main):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"{rel} not in {WT} or {main} (data_partd_f/eval is gitignored: pass --main)")


# ---------------------------------------------------------------- tokenizer

def check_tokenizers(tok_root: Path) -> dict:
    rows = {m: {f: sha256(tok_root / m / f) for f in TOK_FILES} for m in MODELS}
    ref = rows["Qwen3-4B"]
    shared = all(r == ref for r in rows.values())
    if not shared:
        raise SystemExit(f"Qwen3 tokenizer files differ across sizes: {rows}")
    return {"files_sha256": ref, "models_checked": MODELS, "identical_across_models": shared}


def load_tokenizer(tok_root: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(tok_root / "Qwen3-4B"))


def render(tok, messages: list[dict], thinking: bool) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def encode(tok, messages: list[dict], thinking: bool) -> list[int]:
    return tok(render(tok, messages, thinking), add_special_tokens=False)["input_ids"]


def exemplar_prefix_len(tok, ids: list[int]) -> int:
    """Tokens before the last '<|im_start|>user' (system + few-shot turns; 0 for zero-shot)."""
    start = tok.convert_tokens_to_ids("<|im_start|>")
    user = tok("user", add_special_tokens=False)["input_ids"]
    last = 0
    for i, t in enumerate(ids):
        if t == start and ids[i + 1:i + 1 + len(user)] == user:
            last = i
    return last


def lcp(seqs: list[list[int]]) -> int:
    first = seqs[0]
    n = len(first)
    for s in seqs[1:]:
        n = min(n, len(s))
        for i in range(n):
            if s[i] != first[i]:
                n = i
                break
    return n


# ---------------------------------------------------------------- params

def params_from_config(cfg: dict) -> int:
    h, L, V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    nh, nkv, I = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["intermediate_size"]
    hd = cfg.get("head_dim") or h // nh
    attn = h * nh * hd + 2 * h * nkv * hd + nh * hd * h + 2 * hd  # q,k,v,o (no bias) + q_norm,k_norm
    if cfg.get("attention_bias"):
        attn += nh * hd + 2 * nkv * hd + h
    layer = attn + 3 * h * I + 2 * h
    emb = V * h * (1 if cfg.get("tie_word_embeddings") else 2)
    return L * layer + emb + h


def model_params(tok_root: Path) -> dict:
    out = {}
    for m in MODELS:
        card = (tok_root / m / "README.md").read_text(encoding="utf-8")
        mm = re.search(r"Number of Parameters:\s*([\d.]+)B", card)
        cfg = json.loads((tok_root / m / "config.json").read_text())
        out[m] = {"card_params": int(round(float(mm.group(1)) * 1e9)), "config_derived_params": params_from_config(cfg),
                  "source": f"huggingface.co/Qwen/{m} README.md 'Number of Parameters' (used for FLOPs); "
                            "config_derived_params computed from config.json as a check"}
    return out


# ---------------------------------------------------------------- per-arm counts

def count_items(tok, items: list[dict], thinking: bool) -> list[list[int]]:
    return [encode(tok, it["messages"], thinking) for it in items]


def arm_stats(tok, items, ids_list, task) -> dict:
    lens = [len(x) for x in ids_list]
    ex = [exemplar_prefix_len(tok, x) for x in ids_list]
    s = lcp(ids_list)
    d = {"n_items": len(items), "input_tokens_mean": sum(lens) / len(lens), "input_tokens_min": min(lens),
         "input_tokens_max": max(lens), "static_prefix_tokens": s, "static_prefix_tokens_block16": s // BLOCK * BLOCK,
         "exemplar_prefix_tokens_mean": sum(ex) / len(ex), "exemplar_prefix_tokens_min": min(ex),
         "exemplar_prefix_tokens_max": max(ex)}
    d["exemplar_prefix_identical_across_items"] = (
        len(set(ex)) == 1 and len({tuple(x[:ex[0]]) for x in ids_list}) == 1)
    d["per_item_uncached_input_tokens_mean"] = d["input_tokens_mean"] - s
    if task == "medcalc":
        groups: dict = {}
        for it, x in zip(items, ids_list):
            groups.setdefault(it["meta"]["calid"], []).append(x)
        shared = sum(lcp(g) * len(g) for g in groups.values()) / len(items)
        d["per_calculator_shared_prefix_tokens_mean"] = shared  # item-weighted; singletons count their whole prompt
        d["n_calculators"] = len(groups)
        d["n_singleton_calculators"] = sum(len(g) == 1 for g in groups.values())
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-root", default=os.environ.get("QWEN3_TOK_ROOT"))
    ap.add_argument("--main", default=os.environ.get("MOM_MAIN", str(WT.parent / "mom-lab")),
                    help="main checkout holding the gitignored data_partd_f/eval")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if not a.tok_root:
        raise SystemExit("--tok-root (or QWEN3_TOK_ROOT) is required")
    tok_root, main_dir = Path(a.tok_root), Path(a.main)

    tokmeta = check_tokenizers(tok_root)
    params = model_params(tok_root)
    tok = load_tokenizer(tok_root)
    pins = frozen_hashes()
    results = {F: json.loads((WT / F).read_text()), G: json.loads((WT / G).read_text())}

    cache: dict = {}  # (root, task, thinking) -> stats (counts do not depend on model size: shared tokenizer)
    files: dict = {}

    def stats_for(root, task, thinking):
        key = (root, task, thinking)
        if key not in cache:
            p = resolve_prompt_file(root, task, main_dir)
            rel = f"{root}/{TASK_REL[task]}"
            h = sha256(p)
            if pins.get(rel) != h:
                raise SystemExit(f"{p}: sha256 {h} does not match the freeze manifest ({pins.get(rel)})")
            files[rel] = {"path": str(p), "sha256": h, "matches_freeze_manifest": True}
            items = read_jsonl(p)
            cache[key] = arm_stats(tok, items, count_items(tok, items, thinking), task)
        return cache[key]

    rows = []
    spec = [(t, task) for t in ARMS for task in ("metar", "medcalc")] + [(t, "metar") for t in GATE_ARMS]
    for (table, label, size, root, thinking, adapter, (src, key)), task in spec:
        key = key.format(task=task)
        cpi = results[src]["cost_per_item"][key]
        out_tok = cpi[task]["out_tokens"] if task in cpi else cpi["out_tokens"]
        st = stats_for(root, task, thinking)
        P = params[SIZE2MODEL[size]]["card_params"]
        r = {"table": table, "task": task, "arm": label, "model": SIZE2MODEL[size], "params": P,
             "adapter": adapter.format(task=task) if adapter else None, "prompt_root": root,
             "prompt_file": f"{root}/{TASK_REL[task]}", "enable_thinking": thinking,
             "output_tokens_source": f"{src} cost_per_item[{key!r}]", **st, "output_tokens_mean": out_tok}
        r["total_tokens_mean"] = r["input_tokens_mean"] + out_tok
        r["flops_per_item"] = 2 * P * r["total_tokens_mean"]
        r["flops_per_item_prefix_cached"] = 2 * P * (r["per_item_uncached_input_tokens_mean"] + out_tok)
        if task == "medcalc":  # cache holding every calculator's 1-shot exemplar (55 prefixes)
            r["flops_per_item_calc_prefix_cached"] = 2 * P * (
                r["input_tokens_mean"] - r["per_calculator_shared_prefix_tokens_mean"] + out_tok)
        rows.append(r)

    ref = {task: next(r for r in rows if r["table"] == "niche" and r["task"] == task and r["arm"] == "4B + task adapter")
           for task in ("metar", "medcalc")}
    for r in rows:
        b = ref[r["task"]]
        r["ratio_to_4b_adapter"] = {
            "reference": f"4B+{r['task']} (Table 4 '4B + task adapter')",
            "output_tokens": r["output_tokens_mean"] / b["output_tokens_mean"],
            "input_tokens": r["input_tokens_mean"] / b["input_tokens_mean"],
            "total_tokens": r["total_tokens_mean"] / b["total_tokens_mean"],
            "flops": r["flops_per_item"] / b["flops_per_item"],
            "flops_prefix_cached": r["flops_per_item_prefix_cached"] / b["flops_per_item_prefix_cached"],
        }
        if r["task"] == "medcalc":
            r["ratio_to_4b_adapter"]["flops_calc_prefix_cached"] = (
                r["flops_per_item_calc_prefix_cached"] / b["flops_per_item_calc_prefix_cached"])

    out = {
        "note": NOTE,
        "count_kind": NOTE,
        "method": ("Qwen3 chat template via transformers apply_chat_template(messages, add_generation_prompt=True, "
                   "enable_thinking=<arm>), tokenized without added special tokens; messages exactly as in the "
                   "frozen prompt file (no system turn exists; few-shot turns included). Test split only."),
        "flops_formula": "2 x params x (input + output) tokens; card parameter counts incl. embeddings; attention "
                         "score FLOPs, LoRA FLOPs and thinking-trace growth of attention cost ignored",
        "static_prefix_definition": ("longest token prefix common to every test item of the arm; "
                                     f"block16 = floored to vLLM's {BLOCK}-token KV block"),
        "tokenizer": tokmeta,
        "params": params,
        "prompt_files": files,
        "vllm_usage_check": "not done: generations store completion_tokens only; plan Task A3 check pending B0 smoke",
        "arms": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(f"{r['table']:5} {r['task']:7} {r['arm']:42} in={r['input_tokens_mean']:7.1f} "
              f"static={r['static_prefix_tokens']:5d} out={r['output_tokens_mean']:7.1f} "
              f"outx={r['ratio_to_4b_adapter']['output_tokens']:5.2f} totx={r['ratio_to_4b_adapter']['total_tokens']:5.2f} "
              f"flopx={r['ratio_to_4b_adapter']['flops']:6.2f}")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
