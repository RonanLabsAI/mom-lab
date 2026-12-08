"""V1 stage-card data audit (preregs/2026-11-27-v1-granite.md).

Scan the training files V1 uses for system-role messages and for
chat-control / family-specific strings in message text. Exit 1 if any
system turn or any chat-control token ("<think>", "</think>",
"<|im_start|>", "<|im_end|>") is found. "Qwen" hits are reported but do
not fail: the word can legitimately appear in data.

usage: python3 scripts/v1/audit_data.py [--files F ...] [--out configs/v1/data_audit.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILES = [
    "data/mixtures/N14M/spec/math.jsonl",
    "data/mixtures/N14M/spec/code.jsonl",
    "data/mixtures/N14M/spec/sql.jsonl",
    "data/mixtures/N14M/spec/tools.jsonl",
    "data/mixtures/N14M/spec/translate.jsonl",
    "data/mixtures/N14M/spec/general.jsonl",
    "data/mixtures/N14M/pooled.jsonl",
]
CONTROL_TOKENS = ["<think>", "</think>", "<|im_start|>", "<|im_end|>"]
REPORT_TOKENS = CONTROL_TOKENS + ["Qwen"]
MAX_EXAMPLES = 5


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(c.get("text", "") if isinstance(c, dict) else c) for c in content)
    if isinstance(content, dict):
        return _text(content.get("text", ""))
    return "" if content is None else str(content)


def audit_file(path) -> dict:
    path = Path(path)
    hits = {t: {"count": 0, "example_ids": []} for t in REPORT_TOKENS}
    rows = 0
    system_rows = 0
    system_example_ids: list = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            rows += 1
            ex = json.loads(line)
            ex_id = ex.get("id", i)
            msgs = ex.get("messages") or []
            if any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                system_rows += 1
                if len(system_example_ids) < MAX_EXAMPLES:
                    system_example_ids.append(ex_id)
            text = "\n".join(_text(m.get("content")) for m in msgs if isinstance(m, dict))
            for tok in REPORT_TOKENS:
                if tok in text:
                    h = hits[tok]
                    h["count"] += 1
                    if len(h["example_ids"]) < MAX_EXAMPLES:
                        h["example_ids"].append(ex_id)
    failed = system_rows > 0 or any(hits[t]["count"] for t in CONTROL_TOKENS)
    import os  # repo-relative path (data/ is a symlink: do not resolve it); no home paths in committed output
    shown = os.path.relpath(Path(path).absolute(), ROOT) if Path(path).is_absolute() else str(path)
    return {"file": shown, "rows": rows, "system_rows": system_rows,
            "system_example_ids": system_example_ids, "hits": hits, "failed": bool(failed)}


def audit_files(paths) -> dict:
    files = [audit_file(p) for p in paths]
    totals = {"rows": sum(f["rows"] for f in files), "system_rows": sum(f["system_rows"] for f in files),
              "hits": {t: sum(f["hits"][t]["count"] for f in files) for t in REPORT_TOKENS}}
    return {"files": files, "totals": totals,
            "failed": bool(any(f["failed"] for f in files))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="+", default=None, help="jsonl files (default: the V1 training files)")
    ap.add_argument("--out", default=str(ROOT / "configs" / "v1" / "data_audit.json"))
    ap.add_argument("--root", default=str(ROOT), help="root for the default file list")
    a = ap.parse_args(argv)
    paths = [Path(p) for p in a.files] if a.files else [Path(a.root) / p for p in DEFAULT_FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"missing training files: {', '.join(missing)}", file=sys.stderr)
        return 2
    report = audit_files(paths)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for f in report["files"]:
        hit_s = ", ".join(f"{t}={f['hits'][t]['count']}" for t in REPORT_TOKENS)
        print(f"{f['file']}: rows={f['rows']} system_rows={f['system_rows']} {hit_s}")
        if f["hits"]["Qwen"]["count"]:
            print(f"  Qwen hits (reported, not a failure): {f['hits']['Qwen']['count']} "
                  f"examples={f['hits']['Qwen']['example_ids']}")
    print(f"wrote {out}; failed={report['failed']}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
