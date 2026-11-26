"""B5 analysis (preregs/2026-11-26-addendum-baselines.md, "Amendment 1"). CPU only, after B1-B4 and B5 have run.

  1. Cross-machine repeat: every r-<src> job (same settings, Station RIGHT) against the Station LEFT output of <src>:
     items byte-identical per benchmark file, and the score difference.
  2. Seed 1: every r-...-g1 job against its seed-0 <src>: per benchmark, mean score at seed 0 and seed 1 and the paired
     item-bootstrap difference (seed 1 - seed 0; stats.diff_ci, 2,000 resamples, rng 0).
  3. Decision robustness: scripts/addendum/addendum_analysis.py rerun on a mirror results tree in which every sampled
     B1-B4 run is replaced by its seed-1 B5 run (all else = Station LEFT); per test, the seed-0 and seed-1 verdicts and
     whether the wording changes. The seed-0 results stay the reported B1-B4 results (card, Amendment 1).
Output: results/analysis/addendum_b5.json (+ addendum_b{1..4}.json of the seed-1 mirror under results/analysis/b5_seed1/).
usage: <python with numpy> -P scripts/addendum/b5_analysis.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import jobs as J  # noqa: E402
import stats as S  # noqa: E402
import addendum_analysis as A  # noqa: E402

RES = ROOT / "results"
OUT = RES / "analysis"


def gen_files(step: str, run: str) -> dict:
    d = RES / step / run / "gen"
    return {p.relative_to(d).as_posix(): p for p in sorted(d.glob("*/*.test.jsonl"))}


def outputs(p: Path) -> dict:
    rows = [json.loads(l) for l in p.open() if l.strip()]
    return {r["id"]: r.get("outputs", r.get("output")) for r in rows}


def bench_scores(step, run) -> dict:
    p = RES / step / run / "scores.json"
    if not p.exists():
        return {}
    sc = json.loads(p.read_text())
    mult = lambda b: 1.0 if b.startswith("flores") else 100.0  # noqa: E731
    return {b: dict(zip(v["ids"], np.array(v["correct"], float) * mult(b))) for b, v in sc["benchmarks"].items()
            if not v.get("n_missing", 0)}


def compare_scores(step0, run0, step1, run1):
    s0, s1 = bench_scores(step0, run0), bench_scores(step1, run1)
    rows = {}
    for b in sorted(set(s0) & set(s1)):
        ids = sorted(set(s0[b]) & set(s1[b]))
        a0 = np.array([s0[b][i] for i in ids]); a1 = np.array([s1[b][i] for i in ids])
        idx = [r["x"] for r in S.bench_indices({"x": len(ids)})]
        d, lo, hi = S.diff_ci(a1, a0, idx)
        rows[b] = {"n": len(ids), "seed0": float(a0.mean()), "other": float(a1.mean()), "diff": d, "lo": lo, "hi": hi}
    return rows


def mirror(b5_jobs, src_jobs, root: Path):
    """results tree = LEFT addB1-4 with every seed-0 sampled run (and its exec-guided selection) swapped for B5 seed 1."""
    swap = {}
    for j in b5_jobs:
        if "-g1" in j["run"]:
            swap[j["src"]] = j["run"]
    for step in ("addB1", "addB2", "addB3", "addB4"):
        (root / step).mkdir(parents=True)
        for child in (RES / step).iterdir():
            tgt = RES / "addB5" / swap[child.name] if child.name in swap else child
            (root / step / child.name).symlink_to(tgt)
    return swap


def main():
    src = {j["run"]: j for j in J.read_jobs(ROOT / "configs/addendum/addendum_jobs.txt")}
    b5 = J.read_jobs(ROOT / "configs/addendum/addendum_jobs_b5.txt")
    res = {"repeat": {}, "seed1": {}, "robustness": {}}
    for j in b5:
        s = src[j["src"]]
        if j["kind"] == "gen" and "-g1" not in j["run"]:
            f0, f1 = gen_files(J.step(s), s["run"]), gen_files("addB5", j["run"])
            per = {}
            for k in sorted(set(f0) | set(f1)):
                if k not in f0 or k not in f1:
                    per[k] = {"missing": True}
                    continue
                o0, o1 = outputs(f0[k]), outputs(f1[k])
                per[k] = {"n_left": len(o0), "n_right": len(o1), "identical": sum(o1.get(i) == v for i, v in o0.items())}
            res["repeat"][j["run"]] = {"src": s["run"], "files": per,
                                       "scores": compare_scores(J.step(s), s["run"], "addB5", j["run"])}
        elif "-g1" in j["run"] and (j["kind"] == "select" or int(j.get("n", "1")) == 1):
            res["seed1"][j["run"]] = {"src": s["run"], "scores": compare_scores(J.step(s), s["run"], "addB5", j["run"])}
    tmp = Path(tempfile.mkdtemp(prefix="b5mirror-"))
    try:
        res["swapped"] = mirror(b5, src, tmp)
        out1 = OUT / "b5_seed1"
        A.main(["--results-root", str(tmp), "--out-dir", str(out1)])
        for blk in ("b1", "b2", "b3", "b4"):
            p0, p1 = OUT / f"addendum_{blk}.json", out1 / f"addendum_{blk}.json"
            if not (p0.exists() and p1.exists()):
                res["robustness"][blk] = "missing"
                continue
            t0 = {(t["hyp"], t.get("x"), t.get("y")): t for t in json.loads(p0.read_text())["tests"]}
            t1 = {(t["hyp"], t.get("x"), t.get("y")): t for t in json.loads(p1.read_text())["tests"]}
            rows = []
            for k in t0:
                a, b = t0[k], t1.get(k, {})
                rows.append({"hyp": k[0], "x": k[1], "y": k[2], "seed0": a.get("verdict"), "seed1": b.get("verdict"),
                             "diff0": a.get("diff"), "diff1": b.get("diff"), "lo1": b.get("lo"), "hi1": b.get("hi"),
                             "wording_changes": a.get("verdict") != b.get("verdict")})
            res["robustness"][blk] = rows
    finally:
        shutil.rmtree(tmp)
    (OUT / "addendum_b5.json").write_text(json.dumps(res, indent=1, default=float))
    for r, v in res["repeat"].items():
        print("repeat", r, {k: (f"{x['identical']}/{x['n_left']}" if "identical" in x else "MISSING")
                            for k, x in v["files"].items()})
    for r, v in res["seed1"].items():
        print("seed1 ", r, {b: f"{x['seed0']:.1f}->{x['other']:.1f} [{x['lo']:+.1f},{x['hi']:+.1f}]"
                            for b, x in v["scores"].items()})
    for blk, rows in res["robustness"].items():
        if isinstance(rows, list):
            ch = [f"{x['hyp']} {x['seed0']}->{x['seed1']}" for x in rows if x["wording_changes"]]
            print("robust", blk, "no wording change" if not ch else ch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
