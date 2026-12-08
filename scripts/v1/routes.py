"""V1 route choice on dev (card change 6): cv_routes shares -> configs/v1/routes.json.

Runs scripts/cv_routes.py unchanged (200 random half-splits, rng 0) for the six
seed-0 Granite adapters at the chosen LoRA lr, parses its routed shares, and
applies the card's rule: a domain routes to its adapter iff share >= 0.50
(>= 0.75 reported as sensitivity); k = number routed; k == 1 is flagged;
k == 0 makes H1-G/H3-G VOID. Also records the dev base score per domain.

usage: python3 scripts/v1/routes.py --lora-lr 2e-4 --pooled-lr 2e-5 \
           [--base base-granite41-3b] [--out configs/v1/routes.json]
Writes nothing and exits 1 when the needed dev scores.json files are absent.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOMAINS6 = ["math", "code", "sql", "tools", "translate", "general"]
THRESH = 0.50
SENSITIVITY = 0.75


def decide_routes(shares: dict) -> dict:
    """Card rule on routed shares (pure; unit-tested on fixtures)."""
    routes = [d for d in DOMAINS6 if shares.get(d, 0.0) >= THRESH]
    return {"shares": {d: shares.get(d) for d in DOMAINS6}, "routes": routes,
            "routes_ge_075": [d for d in DOMAINS6 if shares.get(d, 0.0) >= SENSITIVITY],
            "k": len(routes), "flagged_k1": len(routes) == 1, "void": len(routes) == 0}


def parse_cv_shares(stdout: str) -> dict:
    """Routed-share dict from cv_routes.py's last report line."""
    for line in reversed(stdout.splitlines()):
        if "share of splits routing domain" in line:
            return {k: float(v) for k, v in ast.literal_eval(line.split(":", 1)[1].strip()).items()}
    raise ValueError("cv_routes output has no routed-share line")


def domain_scores(scores: dict) -> dict:
    """Dev score per domain from a scores.json (cv_routes dscore: flores raw, others x100)."""
    by_domain: dict[str, list] = {}
    for b, v in scores.get("benchmarks", {}).items():
        c = v["correct"]
        by_domain.setdefault(v["domain"], []).append(sum(c) / len(c) if b.startswith("flores") else 100 * sum(c) / len(c))
    return {d: sum(v) / len(v) for d, v in by_domain.items()}


def find_scores(run: str, results_root: Path) -> Path | None:
    hits = sorted(Path(results_root).glob(f"*/{run}/scores.json"))
    return hits[0] if hits else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lora-lr", required=True)
    ap.add_argument("--pooled-lr", required=True)
    ap.add_argument("--base", default="base-granite41-3b")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "configs/v1/routes.json"))
    a = ap.parse_args(argv)
    results_root = Path(a.results_root)
    import importlib.util
    spec = importlib.util.spec_from_file_location("v1_eval_jobs", Path(__file__).with_name("eval_jobs.py"))
    ej = importlib.util.module_from_spec(spec); spec.loader.exec_module(ej)
    lr, pooled = ej.format_lr(a.lora_lr), ej.format_lr(a.pooled_lr)
    need = [a.base, f"g3-pooled-lr{pooled}"] + [f"g3-lora16-{d}-lr{lr}" for d in DOMAINS6]
    missing = [r for r in need if find_scores(r, results_root) is None]
    if missing:
        print(f"missing dev scores.json for: {', '.join(missing)}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(ROOT / "scripts/cv_routes.py"), "g3", lr, "--base", a.base,
           "--pooled", f"g3-pooled-lr{pooled}", "--spec", "{pre}-lora16-{d}-lr{lr}"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    sys.stdout.write(r.stdout)
    if r.returncode:
        sys.stderr.write(r.stderr[-500:])
        return r.returncode
    shares = parse_cv_shares(r.stdout)
    base_scores = json.loads(find_scores(a.base, results_root).read_text(encoding="utf-8"))
    out = {"base": a.base, "lora_lr": lr, "pooled": f"g3-pooled-lr{pooled}",
           "source": "scripts/cv_routes.py 200 half-splits rng 0 on dev",
           "base_dev_by_domain": domain_scores(base_scores), **decide_routes(shares)}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {a.out}: routes={out['routes']} k={out['k']} void={out['void']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
