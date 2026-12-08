"""Write the V1 training queues (trainq job lines) from configs/v1/tpu.json.

v1lr.jsonl: pooled seed 0 at lr 1e-5/2e-5/5e-5 and LoRA rank-16 seed 0 on
sql and tools at lr 1e-4/2e-4/4e-4 (the lr check, card change 5).
v1lora0.jsonl: the other four domains' seed-0 LoRA at the chosen LoRA lr;
written only when --lora-lr is given (after the dev lr choice).

Model and argument lists match paper 3's 4B jobs in configs/queues/partb.jsonl
(preferring the GB300 slots station-a:1 / station-b:1), plus
--tokens-per-update from tpu.json for each job's own mixture.

usage: python3 scripts/v1/make_queues.py [--tpu configs/v1/tpu.json] [--out-dir configs/queues] [--lora-lr 2e-4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/models/hf/ibm-granite__granite-4.1-3b"
PREFER = []  # slots are given to scripts/trainq.py at run time (host aliases are not committed)
POOLED_LRS = [1e-5, 2e-5, 5e-5]
LORA_CHECK_LRS = [1e-4, 2e-4, 4e-4]
LORA_CHECK_DOMAINS = ["sql", "tools"]
ALL_DOMAINS = ["math", "code", "sql", "tools", "translate", "general"]


def format_lr(lr) -> str:
    """2e-4 / 1e-5 style, as in paper 3 job names (no leading-zero exponent)."""
    s = f"{float(lr):.10e}"  # m.mmmmmmmmm e±XX
    mant, exp = s.split("e")
    mant = mant.rstrip("0").rstrip(".")
    return f"{mant}e{int(exp)}"


def tpu_map(tpu: dict) -> dict:
    """label -> tokens_per_update_granite, from a match_tpu report (or a plain mapping)."""
    src = tpu.get("mixtures") or tpu.get("files") or tpu
    out = {}
    for label, entry in src.items():
        if isinstance(entry, dict):
            v = entry.get("tokens_per_update_granite")
            if v is None and isinstance(entry.get("granite"), dict):
                v = entry["granite"].get("tokens_per_update")
            if v is not None:
                out[label] = int(v)
        elif isinstance(entry, (int, float)):
            out[label] = int(entry)
    return out


def _job(name, data, args):
    return {"name": name, "data": data, "args": args, "model": MODEL, "prefer": list(PREFER)}


def _pooled_job(lr, tpu):
    return _job(f"g3-pooled-lr{format_lr(lr)}", ["data/mixtures/N14M/pooled.jsonl"],
                ["--lr", format_lr(lr), "--epochs", "2", "--micro-tokens", "32768", "--seed", "0",
                 "--grad-ckpt", "--tokens-per-update", str(tpu["pooled"])])


def _lora_job(domain, lr, tpu):
    return _job(f"g3-lora16-{domain}-lr{format_lr(lr)}", [f"data/mixtures/N14M/spec/{domain}.jsonl"],
                ["--lr", format_lr(lr), "--epochs", "2", "--micro-tokens", "32768", "--seed", "0",
                 "--lora-rank", "16", "--grad-ckpt", "--tokens-per-update", str(tpu[domain])])


def build_v1lr_jobs(tpu: dict) -> list:
    t = tpu_map(tpu)
    need = ["pooled"] + LORA_CHECK_DOMAINS
    missing = [k for k in need if k not in t]
    if missing:
        raise ValueError(f"tpu.json is missing tokens_per_update for: {', '.join(missing)}")
    return ([_pooled_job(lr, t) for lr in POOLED_LRS]
            + [_lora_job(d, lr, t) for d in LORA_CHECK_DOMAINS for lr in LORA_CHECK_LRS])


def build_v1lora0_jobs(tpu: dict, lora_lr) -> list:
    t = tpu_map(tpu)
    domains = [d for d in ALL_DOMAINS if d not in LORA_CHECK_DOMAINS]
    missing = [k for k in domains if k not in t]
    if missing:
        raise ValueError(f"tpu.json is missing tokens_per_update for: {', '.join(missing)}")
    return [_lora_job(d, lora_lr, t) for d in domains]


def _write(path: Path, jobs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")


def write_queues(tpu_path, out_dir, lora_lr=None) -> int:
    tpu_path = Path(tpu_path)
    if not tpu_path.is_file():
        print(f"error: tpu file not found: {tpu_path} (run scripts/v1/match_tpu.py first)", file=sys.stderr)
        return 1
    try:
        tpu = json.loads(tpu_path.read_text(encoding="utf-8"))
        jobs = build_v1lr_jobs(tpu)
        lora0 = build_v1lora0_jobs(tpu, lora_lr) if lora_lr is not None else None
    except Exception as e:
        print(f"error: cannot build queues from {tpu_path}: {e}", file=sys.stderr)
        return 1
    out_dir = Path(out_dir)
    _write(out_dir / "v1lr.jsonl", jobs)
    print(f"wrote {out_dir / 'v1lr.jsonl'}: {len(jobs)} jobs")
    if lora0 is not None:
        _write(out_dir / "v1lora0.jsonl", lora0)
        print(f"wrote {out_dir / 'v1lora0.jsonl'}: {len(lora0)} jobs at lr {format_lr(lora_lr)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tpu", default=str(ROOT / "configs" / "v1" / "tpu.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "configs" / "queues"))
    ap.add_argument("--lora-lr", type=float, default=None,
                    help="chosen LoRA lr; when given, also write v1lora0.jsonl for the other four domains")
    a = ap.parse_args(argv)
    return write_queues(a.tpu, a.out_dir, lora_lr=a.lora_lr)


if __name__ == "__main__":
    sys.exit(main())
