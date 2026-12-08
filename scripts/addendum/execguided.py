"""B2 execution-guided selection (preregs/2026-11-26-addendum-baselines.md, "B2 exec-guided selector").

Candidates per item: c0 = the greedy output, c1..c5 = the five samples (T 0.6, top_p 0.95, top_k 20, seed 0, one
request with n=5). Each candidate's SQL is extracted with the scorer's own extract_sql and executed read-only on the
item's database with the scorer's own execute() (30 s limit). A candidate "executes" if it runs without an error or
timeout; an empty result counts as executing.
Rule (fixed): if c0 executes, keep c0. Otherwise majority vote over the result sets of the executing samples: result
sets are compared as the scorer compares them (set of rows, order and duplicates ignored); the largest group wins,
a tie goes to the group whose earliest member has the lowest index; the output is that earliest member. If no
candidate executes, c0 is kept. The gold query is never executed or read here.
The chosen SQL is written as "```sql\\n<sql>\\n```" so the unchanged scorer extracts exactly it.

usage: python3 -P scripts/addendum/execguided.py --greedy G.jsonl --samples S.jsonl --data EVAL.jsonl --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from harness_d.score import pmap  # noqa: E402
from harness_d.score.sql import execute, extract_sql, resolve_db  # noqa: E402


def result_key(rows) -> frozenset:
    return frozenset(rows)


def run_candidate(db, sql: str):
    """(True, key) if the SQL executes, else (False, None)."""
    if not sql:
        return False, None
    try:
        return True, result_key(execute(db, sql))
    except BaseException:  # noqa: errors, timeouts, interrupts from the progress handler
        return False, None


def select(results: list[tuple[bool, frozenset | None]]) -> tuple[int, str]:
    """results[0] = greedy, results[1:] = samples. Returns (chosen index, rule)."""
    if results[0][0]:
        return 0, "greedy"
    groups: dict = {}
    for i, (ok, key) in enumerate(results[1:], start=1):
        if ok:
            groups.setdefault(key, []).append(i)
    if not groups:
        return 0, "none"
    best = max(groups.values(), key=lambda idx: (len(idx), -idx[0]))
    return best[0], "vote"


def _item(args):
    db_path, cands = args
    db = resolve_db(db_path)
    return [run_candidate(db, s) for s in cands]


def candidates(greedy: dict, samples: dict) -> list[str]:
    outs = [greedy.get("output") or ""] + list(samples.get("outputs") or [])
    return [extract_sql(o) if o else "" for o in outs]


def build(greedy_path, samples_path, data_path, out_path, workers=None) -> dict:
    G = {json.loads(l)["id"]: json.loads(l) for l in open(greedy_path) if l.strip()}
    S = {json.loads(l)["id"]: json.loads(l) for l in open(samples_path) if l.strip()}
    items = [json.loads(l) for l in open(data_path) if l.strip()]
    todo = [it for it in items if it["id"] in G and it["id"] in S]
    if any(len(S[it["id"]].get("outputs") or []) != 5 for it in todo):
        raise ValueError("every samples record must hold 5 outputs")
    cands = [candidates(G[it["id"]], S[it["id"]]) for it in todo]
    res = pmap(_item, [((it.get("meta") or {}).get("db_path", ""), c) for it, c in zip(todo, cands)], workers)
    stats = {"n": len(todo), "missing": len(items) - len(todo), "greedy": 0, "vote": 0, "none": 0}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it, c, r in zip(todo, cands, res):
            k, rule = select(r)
            stats[rule] += 1
            g, s = G[it["id"]], S[it["id"]]
            frs = [g.get("finish_reason")] + list(s.get("finish_reasons") or [])
            rec = {"id": it["id"], "output": f"```sql\n{c[k]}\n```", "finish_reason": frs[k],
                   "n_out_tokens": (g.get("n_out_tokens") or 0) + (s.get("n_out_tokens") or 0),
                   "latency_s": (g.get("latency_s") or 0) + (s.get("latency_s") or 0),
                   "selected": k, "rule": rule, "n_executing": sum(ok for ok, _ in r)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    st = build(a.greedy, a.samples, a.data, a.out, a.workers)
    print(json.dumps(st))
    Path(a.out).with_suffix(".select.json").write_text(json.dumps(st, indent=1))
    return 0 if st["missing"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
