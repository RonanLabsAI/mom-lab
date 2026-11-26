"""B5 smoke check (preregs/2026-11-26-addendum-baselines.md, "Amendment 1"; dev split, first 30 items per job).

Runs after scripts/addendum/smoke_check.py --jobs configs/addendum/addendum_jobs_b5.txt has passed (the B1-B4 canaries
applied to the B5 jobs). Compares each B5 smoke output with the Station LEFT B1-B4 smoke output of its src job:
  r-<src> (repeat, same settings)   outputs must be byte-identical on every item   else exit 4 (machines differ: stop)
  r-...-g1 (sampling seed 1)        outputs must differ from seed 0 on >= 1 item    else exit 4 (seed not applied)
No scores are computed.
usage: <python> -P scripts/addendum/b5_smoke_check.py [--results-root results]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/addendum"))
import jobs as J  # noqa: E402


def outputs(res_root: Path, j: dict) -> dict:
    d = res_root / J.step(j, smoke=True) / j["run"] / "gen"
    key = "outputs" if int(j.get("n", "1")) > 1 else "output"
    out = {}
    for p in sorted(glob.glob(f"{d}/*/*.dev.jsonl")):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                out[(Path(p).name, r["id"])] = r.get(key)
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    res_root = Path(argv[argv.index("--results-root") + 1]) if "--results-root" in argv else ROOT / "results"
    src = {j["run"]: j for j in J.read_jobs(ROOT / "configs/addendum/addendum_jobs.txt")}
    worst, n = 0, 0
    for j in J.read_jobs(ROOT / "configs/addendum/addendum_jobs_b5.txt"):
        if j["kind"] != "gen" or j.get("smoke", "none") == "none":
            continue
        s = src[j["src"]]
        new, old = outputs(res_root, j), outputs(res_root, s)
        if not new or not old or set(new) != set(old):
            print(j["run"], f"missing or mismatched items (B5 {len(new)}, LEFT {len(old)}) -> 4")
            worst = 4
            continue
        same = sum(new[k] == old[k] for k in new)
        n += 1
        if "-g1" in j["run"]:
            v = 4 if same == len(new) else 0
            print(j["run"], f"identical to seed 0 on {same}/{len(new)}", "-> seed applied" if not v else "-> 4")
        else:
            v = 0 if same == len(new) else 4
            print(j["run"], f"identical to LEFT on {same}/{len(new)}", "-> 4 (machines differ)" if v else "")
        worst = max(worst, v)
    if not n:
        print("no B5 smoke outputs compared")
        return 1
    print("B5 SMOKE:", "PASS" if worst == 0 else "FAILED (stop)")
    return worst


if __name__ == "__main__":
    sys.exit(main())
