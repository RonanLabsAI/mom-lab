"""Gold check for the B2 SQL grammars (preregs/2026-11-26-addendum-baselines.md, "B2 gold check").

For every item of a split, the grammar of its database (scripts/addendum/sql_grammar.py, built from the sqlite file
only) must accept the gold query, both bare and in the ```sql fence the gold-as-output check uses
(scripts/build_partd_b.py gold_output). Both grammar variants are checked: default whitespace (gold as written) and
strict_ws (gold after normalize_ws). CPU only; needs xgrammar 0.2.7.

Splits:
  train  Spider train_spider.json + train_others.json (8,659 items, 146 dbs)              development
  dev    Spider dev.json minus the 38 items that are in the Part D-B test set (996 items)   development
  test   data_partd/eval/sql/bird_dev/test.jsonl (2,000 items)                            ONE-TIME VOID GATE
The grammar was developed against train and dev only. The test run happens once, at run time, after the freeze
(card "B2 gold check"): it needs --void-gate, refuses to run if its report exists, and lists rejected ids only.
Any test rejection stops B2's grammar arms (no grammar change after this run).

For train/dev the report also gives the rate among gold queries that execute in SQLite (Spider train gold has a few
that do not), and lists rejected queries to help development.

usage: <python with xgrammar 0.2.7> -P scripts/addendum/sql_grammar_gold_check.py --split train|dev [--main M]
       ... --split test --void-gate          (run time only)
Writes results/addendum/sql_grammar_gold_check_<split>.json. Exit 0 iff every gold query is accepted (test) /
always 0 for train and dev (development report).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sql_grammar as SG  # noqa: E402

WT = HERE.parents[1]
XG_VERSION = "0.2.7"


def spider(main: Path) -> Path:
    return main / "data_partd/raw/spider/spider_data"


def partd_b_test_ids(main: Path) -> set:
    return {json.loads(l)["id"] for l in open(main / "data_partd/eval/sql/bird_dev/test.jsonl") if l.strip()}


def items(split: str, main: Path) -> list[dict]:
    """[{id, db_id, db_path, gold}] for a split."""
    sp = spider(main)
    if split == "train":
        rows = []
        for f in ("train_spider.json", "train_others.json"):
            for i, r in enumerate(json.load(open(sp / f, encoding="utf-8"))):
                rows.append({"id": f"{f.split('.')[0]}-{i}", "db_id": r["db_id"],
                             "db_path": str(sp / "database" / r["db_id"] / f"{r['db_id']}.sqlite"), "gold": r["query"]})
        return rows
    if split == "dev":
        held = partd_b_test_ids(main)
        return [{"id": f"spider-dev-{i}", "db_id": r["db_id"],
                 "db_path": str(sp / "database" / r["db_id"] / f"{r['db_id']}.sqlite"), "gold": r["query"]}
                for i, r in enumerate(json.load(open(sp / "dev.json", encoding="utf-8")))
                if f"spider-dev-{i}" not in held]
    if split == "test":
        out = []
        for l in open(main / "data_partd/eval/sql/bird_dev/test.jsonl"):
            if l.strip():
                r = json.loads(l)
                out.append({"id": r["id"], "db_id": r["meta"]["db_id"], "gold": r["reference"],
                            "db_path": str(main / r["meta"]["db_path"])})
        return out
    raise ValueError(split)


def forms(gold: str, strict: bool) -> list[str]:
    g = gold.strip()
    bare = g.rstrip(";").strip()
    if strict:
        n = SG.normalize_ws(bare)
        return [n, "```sql\n" + n + "\n```"]
    return [g, "```sql\n" + bare + "\n```"]


def executes(db_path: str, sql: str, timeout: float = 30.0) -> bool:
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        deadline = time.monotonic() + timeout
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        try:
            con.execute(sql).fetchall()
            return True
        finally:
            con.close()
    except Exception:
        return False


def check_db(args):
    """All items of one database; returns [(id, ok_default, ok_strict, executes)]."""
    db_path, rows, want_exec = args
    import xgrammar as xg
    from xgrammar.testing import _is_grammar_accept_string as accepts
    sch = SG.db_schema(db_path)
    g = {s: xg.Grammar.from_ebnf(SG.build_ebnf(sch, strict_ws=s)) for s in (False, True)}
    out = []
    for r in rows:
        ok = {s: all(accepts(g[s], f) for f in forms(r["gold"], s)) for s in (False, True)}
        out.append((r["id"], ok[False], ok[True], executes(db_path, r["gold"]) if want_exec else None))
    return out


def run(split: str, main: Path, workers: int = 16) -> dict:
    rows = items(split, main)
    by_db = {}
    for r in rows:
        by_db.setdefault(r["db_path"], []).append(r)
    want_exec = split != "test"
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(check_db, [(p, rs, want_exec) for p, rs in sorted(by_db.items())]):
            res.extend(part)
    gold = {r["id"]: r["gold"] for r in rows}
    n = len(res)
    rep = {"split": split, "xgrammar": version("xgrammar"), "n": n, "n_dbs": len(by_db),
           "accepted_default_ws": sum(x[1] for x in res), "accepted_strict_ws": sum(x[2] for x in res)}
    rep["rate_default_ws"] = 100.0 * rep["accepted_default_ws"] / max(1, n)
    rep["rate_strict_ws"] = 100.0 * rep["accepted_strict_ws"] / max(1, n)
    if want_exec:
        ex_ids = [x for x in res if x[3]]
        rep["n_gold_executes"] = len(ex_ids)
        rep["accepted_default_ws_among_executing"] = sum(x[1] for x in ex_ids)
        rep["accepted_strict_ws_among_executing"] = sum(x[2] for x in ex_ids)
        rep["rate_default_ws_among_executing"] = 100.0 * rep["accepted_default_ws_among_executing"] / max(1, len(ex_ids))
        rep["rate_strict_ws_among_executing"] = 100.0 * rep["accepted_strict_ws_among_executing"] / max(1, len(ex_ids))
        rep["rejected"] = [{"id": x[0], "executes": x[3], "default_ws": x[1], "strict_ws": x[2], "gold": gold[x[0]]}
                           for x in res if not (x[1] and x[2])]
    else:
        rep["rejected_ids"] = [x[0] for x in res if not (x[1] and x[2])]
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--void-gate", action="store_true", help="required for --split test (one-time run-time gate)")
    ap.add_argument("--main", default=None, help="checkout holding data_partd/ (default: MOM_MAIN or ../mom-lab)")
    ap.add_argument("--out-dir", default=str(WT / "results/addendum"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if version("xgrammar") != XG_VERSION:
        sys.exit(f"xgrammar {version('xgrammar')} installed; the serving image has {XG_VERSION}")
    out = Path(a.out_dir) / f"sql_grammar_gold_check_{a.split}.json"
    if a.split == "test":
        if not a.void_gate:
            sys.exit("--split test is the one-time VOID gate (card B2): pass --void-gate at run time, after the freeze")
        if out.exists():
            sys.exit(f"{out} exists: the test gold check runs once; no rerun, no grammar change")
    main_ = Path(a.main) if a.main else SG.main_dir()
    rep = run(a.split, main_, a.workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    keys = [k for k in rep if not k.startswith("rejected")]
    print(json.dumps({k: rep[k] for k in keys}))
    if a.split == "test":
        ok = rep["accepted_default_ws"] == rep["n"] and rep["accepted_strict_ws"] == rep["n"]
        print("VOID GATE:", "PASS (every test gold accepted)" if ok else
              f"FAIL: {rep['n'] - min(rep['accepted_default_ws'], rep['accepted_strict_ws'])} rejected; "
              "B2 grammar arms stop")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
