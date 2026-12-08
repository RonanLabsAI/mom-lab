"""Build every prompt file the addendum arms read (preregs/2026-11-26-addendum-baselines.md) and hash them.

  b4        data_addendum/b4_rules/eval/aviation/metar/{dev,test}.jsonl: the schema-arm raw-JSON zero-shot prompt
            (data_gate_zs, scripts/gate/build_schema_prompts.py) with exactly one edit: "\\n\\n" + the text of
            configs/addendum/metar_rules.txt (rules derived from scripts/partd_c/metar_decode.py) appended to the
            user turn. Ids, references, meta and max_tokens unchanged.
  b2dev     data_addendum/b2_dev/eval/sql/bird_dev/dev.jsonl: the B2 smoke split. Spider dev items that are NOT in
            the Part D-B test set (996 of 1,034), prompts built exactly as scripts/build_partd_b.py builds them
            (sqlfmt.sql_prompt over sqlfmt.sqlite_schema, no evidence line, max_tokens 512). Order: round-robin over
            db_ids (sorted), so the first 30 smoke items span 20 databases.
  exemplars configs/addendum/b3_exemplars.json: the fixed 5-shot exemplars for B3, 5 for sql and 5 for tools,
            drawn with random.Random(20261126) from the adapters' own training data
            (data/mixtures/N14M/spec/{sql,tools}.jsonl). Eligible lines: one user and one assistant turn, assistant
            answer in a ```sql / ```json fence, user turn at most 3,000 (sql) / 2,500 (tools) characters, for sql a
            schema of at least two CREATE TABLE statements (every SQL eval database has several tables; 81% of the
            pool is single-table sql-create-context items), and user text not equal (lowercase, whitespace collapsed) to any B3 evaluation prompt.
  b3        data_addendum/b3/<set>/{zs,fs}/eval/<dir>/<bench>/test.jsonl for set in core, para2, spider, bfcl: only
            the items the frozen router sends to sql or tools (configs/addendum/b3_routes.json, written by
            scripts/addendum/route_items.py). zs = the item unchanged (B3 thinking arms); fs = the five exemplars of
            the PREDICTED domain as user/assistant turns before the item's own user turn (B3 5-shot arms; the same
            turn layout as the Part F 5-shot prompts). Items not routed are answered by the untouched base's locked
            outputs in the analysis, exactly as the library falls back to the base.
  b3smoke   data_addendum/b3/smoke/{zs,fs}/eval/{sql/bird_dev,tools/bfcl}/dev.jsonl: first 30 core DEV items of
            bird_dev and bfcl, treated as routed to their own domain (smoke only, no scores).
Writes configs/addendum/prompts.sha256 over every file above plus the rules text and the routes file.
Deterministic: a rebuild is byte-identical (tests/test_addendum_prompts.py).

usage: python3 -P scripts/addendum/build_addendum_prompts.py [--main M] [--only b4,b2dev,...]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "scripts/data"))
OUT = WT / "data_addendum"
RULES = WT / "configs/addendum/metar_rules.txt"
ROUTES = WT / "configs/addendum/b3_routes.json"
EXEMPLARS = WT / "configs/addendum/b3_exemplars.json"
HASHES = WT / "configs/addendum/prompts.sha256"
EX_SEED, N_SHOT = 20261126, 5
EX_MAXLEN = {"sql": 3000, "tools": 2500}
EX_MIN_TABLES = {"sql": 2, "tools": 0}  # every SQL eval database has several tables
EX_FENCE = {"sql": "```sql\n", "tools": "```json\n"}
CORE_DIR = {"gsm8k": "math", "math500": "math", "humaneval_plus": "code", "mbpp_plus": "code",
            "livecodebench": "code", "bird_dev": "sql", "bfcl": "tools", "flores200": "translate",
            "mmlu_pro": "general", "ifeval": "general"}


def main_dir() -> Path:
    env = os.environ.get("MOM_MAIN")
    if env:
        return Path(env)
    sib = WT.parent / "mom-lab"
    return sib if (sib / "data").exists() else WT


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dump(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write(path: Path, text: str, hashes: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    hashes[str(path.relative_to(WT))] = hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(s):
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


# ---------------- B4 ----------------
def rules_text() -> str:
    return RULES.read_text(encoding="utf-8").strip()


def add_rules(item: dict, rules: str) -> dict:
    it = copy.deepcopy(item)
    users = [m for m in it["messages"] if m["role"] == "user"]
    if len(users) != 1 or len(it["messages"]) != 1:
        raise ValueError(f"{it['id']}: B4 expects one user turn (zero-shot)")
    if "(raw JSON, no code fence)" not in users[0]["content"]:
        raise ValueError(f"{it['id']}: not the raw-JSON schema-arm prompt")
    users[0]["content"] = users[0]["content"] + "\n\n" + rules
    return it


def build_b4(hashes):
    rules = rules_text()
    for split in ("dev", "test"):
        src = WT / f"data_gate_zs/eval/aviation/metar/{split}.jsonl"
        rows = [add_rules(it, rules) for it in read_jsonl(src)]
        write(OUT / f"b4_rules/eval/aviation/metar/{split}.jsonl", dump(rows), hashes)
        print(f"b4 {split}: {len(rows)} items")


# ---------------- B2 smoke split ----------------
def build_b2dev(main: Path, hashes):
    from sqlfmt import sqlite_schema, sql_prompt
    sp = main / "data_partd/raw/spider/spider_data"
    held = {json.loads(l)["id"] for l in open(main / "data_partd/eval/sql/bird_dev/test.jsonl") if l.strip()}
    by_db, schemas = {}, {}
    for i, r in enumerate(json.load(open(sp / "dev.json", encoding="utf-8"))):
        iid = f"spider-dev-{i}"
        if iid in held:
            continue
        db = r["db_id"]
        rel = f"data_partd/raw/spider/spider_data/database/{db}/{db}.sqlite"
        if db not in schemas:
            schemas[db] = sqlite_schema(str(main / rel))
        q = r["question"].strip()
        by_db.setdefault(db, []).append(dict(
            id=iid, messages=[{"role": "user", "content": sql_prompt(schemas[db], q, "")}],
            reference=r["query"].strip().rstrip(";").strip(),
            meta={"db_id": db, "db_path": rel, "evidence": "", "question": q, "source": "spider1.0-dev",
                  "source_index": i}, max_tokens=512))
    rows = interleave(by_db)
    write(OUT / "b2_dev/eval/sql/bird_dev/dev.jsonl", dump(rows), hashes)
    print(f"b2dev: {len(rows)} items, {len(schemas)} dbs")


def interleave(by_db: dict) -> list:
    """Round-robin over sorted db ids: item 0 of every db, then item 1 of every db, ..."""
    out, k = [], 0
    while True:
        layer = [by_db[d][k] for d in sorted(by_db) if k < len(by_db[d])]
        if not layer:
            return out
        out += layer
        k += 1


# ---------------- B3 ----------------
def eval_texts(main: Path) -> set:
    S = set()
    for b, d in CORE_DIR.items():
        S |= {norm(m["content"]) for r in read_jsonl(main / f"data/eval/{d}/{b}/test.jsonl") for m in r["messages"]
              if m["role"] == "user"}
    for p in sorted((main / "data_partc/eval/para").glob("*/test.jsonl")):
        S |= {norm(m["content"]) for r in read_jsonl(p) for m in r["messages"] if m["role"] == "user"}
    for p in (main / "data_partd/eval/sql/bird_dev/test.jsonl", main / "data_partd/eval/tools/bfcl/test.jsonl"):
        S |= {norm(m["content"]) for r in read_jsonl(p) for m in r["messages"] if m["role"] == "user"}
    return S


def select_exemplars(lines_by_dom: dict, forbidden: set) -> dict:
    """lines_by_dom: domain -> list of raw jsonl lines (file order). Deterministic seeded draw."""
    out = {}
    for dom in ("sql", "tools"):
        elig = []
        for i, l in enumerate(lines_by_dom[dom]):
            r = json.loads(l)
            ms = r["messages"]
            if [m["role"] for m in ms] != ["user", "assistant"]:
                continue
            if len(ms[0]["content"]) > EX_MAXLEN[dom] or not ms[1]["content"].startswith(EX_FENCE[dom]):
                continue
            if ms[0]["content"].count("CREATE TABLE") < EX_MIN_TABLES[dom]:
                continue
            if not ms[1]["content"].rstrip().endswith("```") or norm(ms[0]["content"]) in forbidden:
                continue
            elig.append((i, l, r))
        pick = random.Random(EX_SEED).sample(elig, N_SHOT)
        out[dom] = [{"line": i, "id": r["id"], "sha256_line": hashlib.sha256(l.rstrip("\n").encode()).hexdigest(),
                     "messages": r["messages"]} for i, l, r in pick]
    return out


def build_exemplars(main: Path, hashes):
    lines = {d: open(main / f"data/mixtures/N14M/spec/{d}.jsonl", encoding="utf-8").read().splitlines()
             for d in ("sql", "tools")}
    ex = select_exemplars(lines, eval_texts(main))
    ex = {"source": {d: f"data/mixtures/N14M/spec/{d}.jsonl" for d in ex}, "seed": EX_SEED, "n_shot": N_SHOT,
          "max_user_chars": EX_MAXLEN, "min_create_table": EX_MIN_TABLES, **{d: ex[d] for d in ("sql", "tools")}}
    write(EXEMPLARS, json.dumps(ex, indent=1, ensure_ascii=False) + "\n", hashes)
    print("exemplars:", {d: [e["line"] for e in ex[d]] for d in ("sql", "tools")})


def few_shot(item: dict, exemplars: list) -> dict:
    it = copy.deepcopy(item)
    if [m["role"] for m in it["messages"]] != ["user"]:
        raise ValueError(f"{it['id']}: expected one user turn")
    shots = []
    for e in exemplars:
        shots += [dict(m) for m in e["messages"]]
    it["messages"] = shots + it["messages"]
    return it


def set_layout(main: Path) -> dict:
    """set -> bench -> (source eval file, relative dir under eval/)"""
    L = {"core": {b: (main / f"data/eval/{d}/{b}/test.jsonl", f"{d}/{b}") for b, d in CORE_DIR.items()},
         "para2": {p.parent.name: (p, f"para/{p.parent.name}")
                   for p in sorted((main / "data_partc/eval/para").glob("*/test.jsonl"))},
         "spider": {"bird_dev": (main / "data_partd/eval/sql/bird_dev/test.jsonl", "sql/bird_dev")},
         "bfcl": {"bfcl": (main / "data_partd/eval/tools/bfcl/test.jsonl", "tools/bfcl")}}
    return L


def build_b3(main: Path, hashes):
    routes = json.loads(ROUTES.read_text())
    ex = json.loads(EXEMPLARS.read_text())
    for sname, benches in set_layout(main).items():
        for b, (src, rel) in benches.items():
            r = routes["sets"][sname][b]
            pred = dict(zip(r["ids"], r["pred"]))
            rows = {it["id"]: it for it in read_jsonl(src)}
            routed = [i for i in r["ids"] if pred[i] in ("sql", "tools")]
            if not routed:
                continue
            zs = [rows[i] for i in routed]
            fs = [few_shot(rows[i], ex[pred[i]]) for i in routed]
            write(OUT / f"b3/{sname}/zs/eval/{rel}/test.jsonl", dump(zs), hashes)
            write(OUT / f"b3/{sname}/fs/eval/{rel}/test.jsonl", dump(fs), hashes)
            print(f"b3 {sname:6s} {b:15s} routed {len(routed)}")


def build_b3smoke(main: Path, hashes):
    ex = json.loads(EXEMPLARS.read_text())
    for dom, b in (("sql", "bird_dev"), ("tools", "bfcl")):
        rows = read_jsonl(main / f"data/eval/{dom}/{b}/dev.jsonl")[:30]
        write(OUT / f"b3/smoke/zs/eval/{dom}/{b}/dev.jsonl", dump(rows), hashes)
        write(OUT / f"b3/smoke/fs/eval/{dom}/{b}/dev.jsonl", dump([few_shot(it, ex[dom]) for it in rows]), hashes)
    print("b3 smoke: 30 + 30 dev items")


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=None)
    ap.add_argument("--only", default="b4,b2dev,exemplars,b3,b3smoke")
    a = ap.parse_args(argv)
    main_ = Path(a.main) if a.main else main_dir()
    only = a.only.split(",")
    hashes = {}
    if HASHES.exists():  # keep entries of parts not rebuilt in this call
        for l in HASHES.read_text().splitlines():
            if l.strip():
                h, p = l.split(None, 1)
                hashes[p.strip()] = h
    if "b4" in only:
        build_b4(hashes)
    if "b2dev" in only:
        build_b2dev(main_, hashes)
    if "exemplars" in only:
        build_exemplars(main_, hashes)
    if "b3" in only:
        build_b3(main_, hashes)
    if "b3smoke" in only:
        build_b3smoke(main_, hashes)
    for p in (RULES, ROUTES):
        if p.exists():
            hashes[str(p.relative_to(WT))] = file_hash(p)
    HASHES.write_text("".join(f"{h}  {p}\n" for p, h in sorted(hashes.items())))
    print(f"wrote {HASHES.relative_to(WT)} ({len(hashes)} files)")


if __name__ == "__main__":
    main()
