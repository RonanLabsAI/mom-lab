"""Write artifacts/ADDENDUM_FREEZE.sha256 (preregs/2026-11-26-addendum-baselines.md, "Freeze").

Covers the card, every addendum config, prompt file, grammar, script and test, and the frozen files they depend on
(harness_d, the gate schema and analysis helpers, the gold decoder, the SQL prompt builder, the router pickle).
Refuses to write if any addendum output already exists (results/addB*/ or results/addB*-smoke/): the card and its
predictions must be frozen before any output. The B2 test gold check report (results/addendum/
sql_grammar_gold_check_test.json) must not exist yet either. Train/dev gold-check reports are development records
and are hashed. The manifest is committed locally by hand (no push).

usage: python3 -P scripts/addendum/freeze_addendum.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
OUT = WT / "artifacts/ADDENDUM_FREEZE.sha256"
PATTERNS = [
    "preregs/2026-11-26-addendum-baselines.md",
    "configs/addendum/**/*", "docs/addendum/*", "scripts/addendum/*.py", "tests/test_addendum_*.py",
    "data_addendum/**/*.jsonl",
    "results/addendum/sql_grammar_gold_check_train.json", "results/addendum/sql_grammar_gold_check_dev.json",
    # frozen dependencies
    "harness_d/*.py", "harness_d/score/*.py", "configs/gate/metar_schema.json", "configs/gate/schema_prompts.sha256",
    "data_gate_zs/eval/aviation/metar/*.jsonl", "data_gate_fs/eval/aviation/metar/*.jsonl",
    "scripts/gate/gate_analysis.py", "scripts/gate/xgrammar_gold_check.py", "scripts/partd_f_analysis.py",
    "scripts/partd_c/metar_decode.py", "scripts/data/sqlfmt.py", "scripts/partb_analysis.py",
    "artifacts/router_e5lr.pkl", "content/PART_G_DEVIATIONS.md",
]
EXCLUDE_PARTS = {"__pycache__"}
FORBIDDEN = ["results/addB1", "results/addB2", "results/addB3", "results/addB4", "results/addB1-smoke",
             "results/addB2-smoke", "results/addB3-smoke", "results/addB4-smoke", "results/addB5", "results/addB5-smoke",
             "results/addendum/sql_grammar_gold_check_test.json"]
# Amendment 2 (block B6) is frozen after B1-B5 have run: only B6 outputs must be absent (--amendment 2).
FORBIDDEN_A2 = ["results/addB6"]  # Amendment 2a: dev smoke outputs exist; no test output may


def files() -> list[Path]:
    out = set()
    for pat in PATTERNS:
        for p in WT.glob(pat):
            if p.is_file() and not (EXCLUDE_PARTS & set(p.parts)):
                out.add(p)
    return sorted(out)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest() -> str:
    return "".join(f"{sha(p)}  {p.relative_to(WT)}\n" for p in files())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare the current files with the manifest")
    ap.add_argument("--amendment", type=int, default=0, help="2: freeze Amendment 2 (only B6 outputs must be absent)")
    a = ap.parse_args(argv)
    if a.check:
        cur = manifest()
        old = OUT.read_text() if OUT.exists() else ""
        print("ADDENDUM_FREEZE matches" if cur == old else "ADDENDUM_FREEZE differs")
        return 0 if cur == old else 1
    present = [f for f in (FORBIDDEN_A2 if a.amendment == 2 else FORBIDDEN) if (WT / f).exists()]
    if present:
        sys.exit(f"refusing to freeze: addendum outputs already exist: {present}")
    if not (WT / PATTERNS[0]).exists():
        sys.exit("card missing")
    text = manifest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(WT)}: {text.count(chr(10))} files, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
