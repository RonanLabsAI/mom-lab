"""Mean output tokens per routed item for the B3 five-shot arms (paper Table on the addendum; descriptive, CPU only).

B6's analysis (scripts/addendum/b6_analysis.py) already reports the library, thinking, switch and two-stage arms; this
adds the two five-shot arms with the same routed_tokens function and the same routes.
usage: MOM_MAIN=<main checkout> .venv-addendum/bin/python -P scripts/paper/addendum_tokens.py
Output: results/analysis/addendum_tokens.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/addendum"))
import b6_analysis as B  # noqa: E402

out = {s: {f"{m.upper()} routed fs5": B.routed_tokens(s, lambda dom, m=m, s=s: [(B.RES, "addB3", f"b3-qwen3-{m}-fs5-{s}")])
           for m in ("4b", "8b")} for s in ("core", "para2", "spider", "bfcl")}
(ROOT / "results/analysis/addendum_tokens.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
