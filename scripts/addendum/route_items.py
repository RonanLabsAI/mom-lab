"""Write the frozen router's predictions for every B3 item (preregs/2026-11-26-addendum-baselines.md, "B3").

The locked analyses (scripts/partb_analysis.py, partc_analysis.py, partd_b_analysis.py) route on the fly and store
no per-item predictions. B3 needs them before any generation (only items routed to sql or tools get a new prompt),
so this script applies the same router the same way (artifacts/router_e5lr.pkl: multilingual-e5-small at the pinned
revision, CPU, "query: " + first user turn[:4000], max_seq_length 512, normalised, batch 64) and writes
configs/addendum/b3_routes.json:
  {"router_sha256", "emb_model", "emb_revision",
   "sets": {set: {bench: {"ids": [...scores.json order...], "pred": [...], "truth": [...]}}},
   "router_acc": {set: {bench: acc}}, "locked_router_acc": {...}, "n_routed": {set: {bench: n}}}
Sets: core (Part B test, data/eval/<d>/<b>/test.jsonl, ids from results/partbtest/base-qwen3-4b), para2 (Part C,
data_partc), spider and bfcl (Part D-B, data_partd). The script exits non-zero unless every benchmark's router
accuracy equals the locked analysis JSON's value (results/analysis/partb_test_embed-lr.json "4B/<b>",
partc_embed-lr.json, partd_b_embed-lr.json): same router, same items, same predictions.

usage: CUDA_VISIBLE_DEVICES= <mom-lab .venv python> -P scripts/addendum/route_items.py [--main M]   (CPU only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
CORE = {"gsm8k": "math", "math500": "math", "humaneval_plus": "code", "mbpp_plus": "code", "livecodebench": "code",
        "bird_dev": "sql", "bfcl": "tools", "flores200": "translate", "mmlu_pro": "general", "ifeval": "general"}
PARA = {"gsm8k_pp": "math", "bird_pp": "sql", "mbpp_pp": "code", "bfcl_pp": "tools", "mmlupro_pp": "general",
        "flores_pp": "translate"}
PARTDB = {"bird_dev": "sql", "bfcl": "tools"}
ROUTED = ("sql", "tools")  # the 4B library's adapter domains (PART_B_PREREG ROUTES["4B"])


def main_dir() -> Path:
    env = os.environ.get("MOM_MAIN")
    if env:
        return Path(env)
    sib = WT.parent / "mom-lab"
    return sib if (sib / "results").exists() else WT


def sources(main: Path) -> dict:
    """set -> bench -> (eval file, scores.json giving the id order, truth domain)"""
    S = {"core": {}, "para2": {}, "spider": {}, "bfcl": {}}
    for b, d in CORE.items():
        S["core"][b] = (main / f"data/eval/{d}/{b}/test.jsonl", main / "results/partbtest/base-qwen3-4b/scores.json", d)
    for b, d in PARA.items():
        S["para2"][b] = (main / f"data_partc/eval/para/{b}/test.jsonl", main / "results/partc/base-qwen3-4b/scores.json", d)
    S["spider"]["bird_dev"] = (main / "data_partd/eval/sql/bird_dev/test.jsonl",
                               main / "results/partdB/base-qwen3-4b/scores.json", "sql")
    S["bfcl"]["bfcl"] = (main / "data_partd/eval/tools/bfcl/test.jsonl",
                         main / "results/partdB/base-qwen3-4b/scores.json", "tools")
    return S


def user_text(msgs):
    return next(m["content"] for m in msgs if m["role"] == "user")


def locked_acc(main: Path) -> dict:
    pb = json.load(open(main / "results/analysis/partb_test_embed-lr.json"))["router_acc"]
    pc = json.load(open(main / "results/analysis/partc_embed-lr.json"))["router_acc"]
    pd = json.load(open(main / "results/analysis/partd_b_embed-lr.json"))["router_acc"]
    return {"core": {b: pb[f"4B/{b}"] for b in CORE}, "para2": dict(pc),
            "spider": {"bird_dev": pd["sql"]}, "bfcl": {"bfcl": pd["tools"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=None)
    ap.add_argument("--out", default=str(WT / "configs/addendum/b3_routes.json"))
    a = ap.parse_args(argv)
    main_ = Path(a.main) if a.main else main_dir()
    blob = (main_ / "artifacts/router_e5lr.pkl").read_bytes()
    rt = pickle.loads(blob)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(rt["emb_model"], device="cpu", revision=rt["emb_revision"])
    emb.max_seq_length = 512
    out = {"router_sha256": hashlib.sha256(blob).hexdigest(), "emb_model": rt["emb_model"],
           "emb_revision": rt["emb_revision"], "routed_domains": list(ROUTED), "sets": {}, "router_acc": {},
           "n_routed": {}, "n": {}}
    for sname, benches in sources(main_).items():
        out["sets"][sname], out["router_acc"][sname], out["n_routed"][sname], out["n"][sname] = {}, {}, {}, {}
        for b, (ef, sf, dom) in benches.items():
            ids = json.load(open(sf))["benchmarks"][b]["ids"]
            rows = {json.loads(l)["id"]: json.loads(l) for l in open(ef) if l.strip()}
            texts = [user_text(rows[i]["messages"]) for i in ids]
            truth = [(rows[i].get("meta") or {}).get("source_domain", dom) for i in ids]
            E = emb.encode(["query: " + t[:4000] for t in texts], batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False)
            pred = [str(p) for p in rt["clf"].predict(E)]
            out["sets"][sname][b] = {"ids": ids, "pred": pred, "truth": truth}
            out["router_acc"][sname][b] = float(np.mean([p == t for p, t in zip(pred, truth)]))
            out["n_routed"][sname][b] = sum(p in ROUTED for p in pred)
            out["n"][sname][b] = len(ids)
            print(f"{sname:7s} {b:15s} n={len(ids):5d} routed={out['n_routed'][sname][b]:5d} "
                  f"acc={out['router_acc'][sname][b]:.4f}", flush=True)
    out["locked_router_acc"] = locked_acc(main_)
    bad = [(s, b) for s, d in out["router_acc"].items() for b, v in d.items()
           if abs(v - out["locked_router_acc"][s][b]) > 1e-12]
    out["matches_locked"] = not bad
    Path(a.out).write_text(json.dumps(out))
    print("router accuracy equals the locked analyses on every benchmark" if not bad else f"MISMATCH {bad}")
    print("wrote", a.out)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
