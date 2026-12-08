"""Write/extend artifacts/V1_FREEZE.sha256 for V1 (IBM Granite 4.1, paper 3 on a second family).

Copied from mom-lab-p4's scripts/p4/freeze_p4.py: same manifest format, one
"sha256  relative/path" line per frozen file.

usage: python3 scripts/v1/freeze_v1.py --stage {card,eval,dev}
       python3 scripts/v1/freeze_v1.py --fix N --reason "..."

Stage card freezes preregs/2026-11-27-v1-granite.md, train/train.py,
scripts/trainq.py, scripts/memory_report.py, the stage-card scripts/v1/*.py
tools named below, configs/v1/*, configs/queues/v1*.jsonl and
tests/test_v1_*.py. Later stages append new/changed files from that same
set under a "# stage <name> <PT timestamp>" header. A stage refuses
(exit 1) once its outputs exist: card if any results/v1* or
logs/queue/v1* exists, eval if any results/v1gen* exists, dev if any
results/v1test* exists. freeze_ok(stage) verifies the latest hash of
every file across stages and fix overlays in time order.

The repo root is overridable via the V1_ROOT env var or a root argument,
so tests can run against a tmp dir. Do not run a real freeze from tests.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

STAGES = ["card", "eval", "dev"]
CARD = "preregs/2026-11-27-v1-granite.md"
PATTERNS = [CARD, "train/train.py", "scripts/trainq.py", "scripts/memory_report.py", "scripts/train_run_v1.sh",
            "scripts/v1/*.py", "configs/v1/*", "configs/queues/v1*.jsonl", "tests/test_v1_*.py"]
# Later stages (eval, dev) add the new/changed files matching these patterns plus EXTRA[stage].
EXTRA = {"eval": [], "dev": []}  # filled when the eval-side code (harness/launcher files) is written
EXCLUDE_PARTS = {"__pycache__"}
OUT_REL = "artifacts/V1_FREEZE.sha256"


def _root(root=None) -> Path:
    if root is not None:
        return Path(root)
    env = os.environ.get("V1_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


def files(root=None) -> list[Path]:
    wt = _root(root)
    out = set()
    for pat in PATTERNS:
        for p in wt.glob(pat):
            if p.is_file() and not (EXCLUDE_PARTS & set(p.parts)):
                out.add(p)
    return sorted(out, key=lambda p: p.relative_to(wt).as_posix())


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _entries(root) -> list[tuple[str, str]]:
    wt = _root(root)
    return [(sha(p), p.relative_to(wt).as_posix()) for p in files(wt)]


def _header(stage: str) -> str:
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    return f"# stage {stage} {now:%Y-%m-%d %H:%M:%S} {now.tzname()}\n"


def _refused(stage: str, root) -> list[Path]:
    wt = _root(root)
    pats: list[tuple[str, str]] = []
    if stage == "card":
        pats = [("results", "v1*"), ("logs/queue", "v1*")]
    elif stage == "eval":
        pats = [("results", "v1gen*")]
    elif stage == "dev":
        pats = [("results", "v1test*")]
    out = set()
    for rel, pat in pats:
        d = wt / rel
        if d.is_dir():
            out.update(d.glob(pat))
    return sorted(out)


def _parse(text: str):
    stage = None
    for line in text.splitlines():
        if line.startswith("# stage "):
            parts = line.split()
            stage = parts[2] if len(parts) > 2 else None
        elif line.strip():
            digest, _, rel = line.partition("  ")
            yield stage, digest.strip(), rel.strip()


def _sections(text: str):
    cur = None
    for line in text.splitlines():
        if line.startswith("# stage "):
            parts = line.split()
            cur = [parts[2] if len(parts) > 2 else None, " ".join(parts[3:5]), []]
            yield cur
        elif line.strip() and cur is not None:
            digest, _, rel = line.partition("  ")
            cur[2].append((digest.strip(), rel.strip()))


def freeze_ok(stage: str, root=None) -> bool:
    """True iff `stage` has been frozen and every frozen file matches its latest frozen hash.

    All manifest stages and every V1_FREEZE_fix<N>.sha256 overlay are applied in time order,
    so a later hash of a file supersedes an earlier one whichever file it is in.
    """
    if stage not in STAGES:
        return False
    wt = _root(root)
    out = wt / OUT_REL
    if not out.exists():
        return False
    secs = [s for s in _sections(out.read_text(encoding="utf-8")) if s[0] in STAGES]
    if not any(s[0] == stage for s in secs):
        return False
    for q in _fix_paths(wt):
        secs += list(_sections(q.read_text(encoding="utf-8")))
    latest: dict[str, str] = {}
    for _, _, entries in sorted(secs, key=lambda s: s[1]):
        for digest, rel in entries:
            latest[rel] = digest
    if not latest:
        return False
    for rel, digest in latest.items():
        p = wt / rel
        if not p.is_file() or sha(p) != digest:
            return False
    return True


def _fix_paths(wt: Path) -> list[Path]:
    def num(q: Path) -> int:
        try:
            return int(q.stem.split("fix")[1])
        except Exception:
            return 0
    base = wt / "artifacts"
    return sorted(base.glob("V1_FREEZE_fix*.sha256"), key=num) if base.is_dir() else []


def _fix_entries(wt: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for q in _fix_paths(wt):
        for _, digest, rel in _parse(q.read_text(encoding="utf-8")):
            out[rel] = digest
    return out


def freeze_fix(n: int, reason: str, root=None) -> int:
    wt = _root(root)
    out = wt / OUT_REL
    target = wt / "artifacts" / f"V1_FREEZE_fix{n}.sha256"
    if not out.exists() or target.exists() or not reason.strip():
        print("need an existing manifest, a new fix number and a reason", file=sys.stderr)
        return 1
    latest = {rel: d for _, d, rel in _parse(out.read_text(encoding="utf-8"))}
    latest.update(_fix_entries(wt))
    changed = [(d, r) for d, r in _entries(wt) if latest.get(r) != d]
    if not changed:
        print("nothing changed", file=sys.stderr)
        return 1
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    target.write_text(f"# stage fix{n} {now:%Y-%m-%d %H:%M:%S} {now.tzname()} reason: {reason.strip()}\n"
                      + "".join(f"{d}  {r}\n" for d, r in changed), encoding="utf-8")
    print(f"wrote {target.relative_to(wt)}: {len(changed)} files")
    return 0


def freeze(stage: str, root=None) -> int:
    wt = _root(root)
    present = _refused(stage, wt)
    if present:
        names = ", ".join(str(p.relative_to(wt)) for p in present)
        print(f"refusing to freeze stage {stage}: outputs already exist: {names}", file=sys.stderr)
        return 1
    if stage == "card" and not (wt / CARD).exists():
        print("card missing", file=sys.stderr)
        return 1
    entries = _entries(wt)
    out = wt / OUT_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    if stage == "card" or not out.exists():
        text = _header(stage) + "".join(f"{d}  {r}\n" for d, r in entries)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {OUT_REL}: stage {stage}, {len(entries)} files")
        return 0
    latest = {rel: d for _, d, rel in _parse(out.read_text(encoding="utf-8"))}
    new = [(d, r) for d, r in entries if latest.get(r) != d]
    with out.open("a", encoding="utf-8") as f:
        f.write(_header(stage))
        f.write("".join(f"{d}  {r}\n" for d, r in new))
    print(f"extended {OUT_REL}: stage {stage}, {len(new)} new/changed files")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--fix", type=int, help="write artifacts/V1_FREEZE_fix<N>.sha256 (deviation after output)")
    ap.add_argument("--reason", default="")
    a = ap.parse_args(argv)
    if a.fix is not None:
        return freeze_fix(a.fix, a.reason)
    if not a.stage:
        ap.error("--stage or --fix is required")
    return freeze(a.stage)


if __name__ == "__main__":
    sys.exit(main())
