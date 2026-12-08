"""Per-benchmark scores behind the addendum composites (core: BIRD dev + BFCL; para2: reworded BIRD + BFCL).

Descriptive, CPU only. Systems and arrays exactly as scripts/addendum/b6_analysis.py builds them (frozen routes, seed
mean over adapter seeds, untouched base on unrouted items). Output: results/analysis/addendum_perbench.json
usage: MOM_MAIN=<main checkout> .venv-addendum/bin/python -P scripts/paper/addendum_perbench.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/addendum"))
import addendum_analysis as A  # noqa: E402
import b6_analysis as B  # noqa: E402

R = B.RES
out = {}
for set_name, benches in (("core", ("bird_dev", "bfcl")), ("para2", ("bird_pp", "bfcl_pp"))):
    step, bset = A.SETS[set_name]
    base = {b: A.aligned(R, step, "base-qwen3-4b", b, A.routes(set_name, b)[0]) for b in bset}
    base8 = {b: A.aligned(R, step, "base-qwen3-8b", b, A.routes(set_name, b)[0]) for b in bset}

    def routed(arm, bmap):
        return A.routed_system(set_name, bset, bmap, lambda b, dom, ids: A.aligned(R, "addB3", f"{arm}-{set_name}", b, ids))

    sysd = {"4B lib": A.library(R, set_name), "4B base": base, "8B base": base8,
            "4B routed fs5": routed("b3-qwen3-4b-fs5", base), "4B routed think-s0": routed("b3-qwen3-4b-think-s0", base),
            "8B routed fs5": routed("b3-qwen3-8b-fs5", base8), "8B routed think-s0": routed("b3-qwen3-8b-think-s0", base8),
            "4B lib+think": B.lib_think(R, R, set_name, B.b6_run), "4B lib+2stage": B.lib_think(R, R, set_name, B.b6t_run)}
    out[set_name] = {k: {b: float(np.mean(v[b])) for b in benches} for k, v in sysd.items()}
(ROOT / "results/analysis/addendum_perbench.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
