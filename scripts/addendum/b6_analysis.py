"""B6 analysis (preregs/2026-11-26-addendum-baselines.md, "Amendment 2"). CPU only, after B6 has run.

Systems "4B lib+think" (B6a, the adapter with thinking switched on) and "4B lib+2stage" (B6b, the untouched 4B thinks,
the adapter answers after that reasoning): the B3 routed system (frozen router, configs/addendum/b3_routes.json) in which every item routed
to sql or tools gets the output of that domain's adapter with thinking on (seed-mean over the three adapter training
seeds, as the locked library), every other item keeps the untouched 4B's locked output.
Tests per set (core, para2, Spider, BFCL), equal-domain composite, items resampled within benchmark (stats.py, 2,000
resamples, rng 0), wording rules of the card:
  T1  4B lib+think minus 4B lib (locked, thinking off)      does thinking help the library?
  T2  4B lib+think minus 4B routed think-s0 (B3)            do the adapters add to thinking?
  T1b, T2b  the same for 4B lib+2stage
METAR (1,000 test items, all 14 fields exact):
  T3  4B+metar+think minus 4B+metar (locked Part D-C, seed-mean)
  T4  4B+metar+think minus 4B 5-shot+thinking+schema (B1 primary best 4B arm, gate-qwen3-4b-fsthink-schema-s0)
  T3b, T4b  the same for 4B+metar+2stage
Stage-1 check (reported): two-stage stage-1 base answers vs the B3 4B thinking outputs (same request), identical items.
Cost (descriptive): mean output tokens per routed item (reasoning included) for 4B lib, 4B lib+think, 4B routed
think-s0, 8B routed think-s0, and on METAR for the adapter with and without thinking.
Output: results/analysis/addendum_b6.json
usage: <python with numpy> -P scripts/addendum/b6_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import addendum_analysis as A  # noqa: E402
import stats as S  # noqa: E402

RES = ROOT / "results"
MAIN_RES = A.main_dir() / "results"  # locked gen files (output tokens) live in MOM_MAIN; scores are tracked here
SET_RUN = {"core": "core", "para2": "para2", "spider": "spider", "bfcl": "bfcl"}


def b6_run(dom, seed, set_name):
    return f"b6-{dom}{seed}-think-{set_name}"


def b6t_run(dom, seed, set_name):
    return f"b6t-{dom}{seed}-{set_name}"


ARMS = {"4B lib+think": b6_run, "4B lib+2stage": b6t_run}  # B6a switch, B6b two-stage


def lib_think(new_root, locked_root, set_name, runfn=b6_run):
    step, bset = A.SETS[set_name]
    L = Path(locked_root)
    base = {b: A.aligned(L, step, "base-qwen3-4b", b, A.routes(set_name, b)[0]) for b in bset}
    seeds = []
    for s in A.SEEDS:
        sysd = A.routed_system(set_name, bset, base,
                               lambda b, dom, ids, s=s: A.aligned(new_root, "addB6", runfn(dom, s, set_name), b, ids))
        if sysd is None:
            return None
        seeds.append(sysd)
    return {b: np.mean([x[b] for x in seeds], axis=0) for b in bset}


def gen_tokens(root, step, run):
    """id -> n_out_tokens over every gen file of a run (None if the run is missing)."""
    d = Path(root) / step / run / "gen"
    if not d.exists():
        return None
    out = {}
    for p in sorted(d.glob("*/*.test.jsonl")):
        for line in p.open():
            if line.strip():
                r = json.loads(line)
                out[(p.name.split(".")[0], r["id"])] = r.get("n_out_tokens") or 0
    return out


def routed_tokens(set_name, runs_for):
    """mean output tokens over routed items; runs_for(dom) -> list of (root, step, run) (seed-mean)."""
    _, bset = A.SETS[set_name]
    vals = []
    for b in bset:
        ids, pred = A.routes(set_name, b)
        for dom in A.ROUTED:
            sel = [i for i, p in zip(ids, pred) if p == dom]
            if not sel:
                continue
            per_seed = []
            for root, step, run in runs_for(dom):
                t = gen_tokens(root, step, run)
                if t is None:
                    return None
                per_seed.append([t.get((b, i)) for i in sel])
            if any(v is None for ps in per_seed for v in ps):
                return None
            vals += list(np.mean(np.array(per_seed, float), axis=0))
    return float(np.mean(vals)) if vals else None


def main():
    L, N = RES, RES
    out = {"block": "B6", "exploratory": True, "sets": {}, "tests": [], "metar": {}, "tokens": {}}
    for set_name in A.SETS:
        step, bset = A.SETS[set_name]
        lib = A.library(L, set_name)
        arms = {k: lib_think(N, L, set_name, fn) for k, fn in ARMS.items()}
        base = {b: A.aligned(L, step, "base-qwen3-4b", b, A.routes(set_name, b)[0]) for b in bset}
        th = A.routed_system(set_name, bset, base,
                             lambda b, dom, ids: A.aligned(N, "addB3", f"b3-qwen3-4b-think-s0-{set_name}", b, ids))
        sysd = {"4B lib": lib, **arms, "4B routed think-s0": th}
        idx = S.bench_indices({b: len(A.routes(set_name, b)[0]) for b in bset})
        out["sets"][set_name] = {k: (S.comp(v, bset) if v else None) for k, v in sysd.items()}
        for hyp, x, y in ((f"T1 {set_name}", "4B lib+think", "4B lib"),
                          (f"T2 {set_name}", "4B lib+think", "4B routed think-s0"),
                          (f"T1b {set_name}", "4B lib+2stage", "4B lib"),
                          (f"T2b {set_name}", "4B lib+2stage", "4B routed think-s0")):
            A_, B_ = sysd[x], sysd[y]
            if A_ is None or B_ is None:
                out["tests"].append({"hyp": hyp, "x": x, "y": y, "verdict": "MISSING"})
                continue
            d, lo, hi = S.comp_diff_ci(A_, B_, bset, idx)
            out["tests"].append({"hyp": hyp, "x": x, "y": y, "diff": d, "lo": lo, "hi": hi,
                                 "verdict": S.wording(lo, hi, x.replace("4B ", ""))})
        tok = {
            "4B lib": routed_tokens(set_name, lambda dom: [(MAIN_RES, step, f"pt4-lora16-{dom}-lr2e-4{s}") for s in A.SEEDS]),
            "4B lib+think": routed_tokens(set_name, lambda dom: [(N, "addB6", b6_run(dom, s, set_name)) for s in A.SEEDS]),
            "4B lib+2stage": routed_tokens(set_name, lambda dom: [(N, "addB6", b6t_run(dom, s, set_name)) for s in A.SEEDS]),
            "4B routed think-s0": routed_tokens(set_name, lambda dom: [(N, "addB3", f"b3-qwen3-4b-think-s0-{set_name}")]),
            "8B routed think-s0": routed_tokens(set_name, lambda dom: [(N, "addB3", f"b3-qwen3-8b-think-s0-{set_name}")]),
        }
        out["tokens"][set_name] = tok
        # stage-1 check (reported): the two-stage base answer vs the B3 4B thinking output, same request
        st = {}
        for dom in A.ROUTED:
            runs = [r for r in (b6t_run(dom, "", set_name),) if (N / "addB6" / r / "gen").exists()]
            b3 = N / "addB3" / f"b3-qwen3-4b-think-s0-{set_name}" / "gen"
            for r in runs:
                for p in sorted((N / "addB6" / r / "gen").glob("*/*.test.jsonl")):
                    ref = b3 / p.parent.name / p.name
                    if not ref.exists():
                        continue
                    a = {json.loads(l)["id"]: json.loads(l)["output"] for l in ref.open() if l.strip()}
                    b = {json.loads(l)["id"]: json.loads(l).get("stage1_output") for l in p.open() if l.strip()}
                    st[f"{dom}/{p.name}"] = {"n": len(b), "identical_to_b3": sum(b[i] == a.get(i) for i in b)}
        out.setdefault("stage1_vs_b3", {})[set_name] = st
    # METAR
    ids = A.scores(L, "partdC", "pt4-lora16-metar-lr2e-4", "metar")[0]
    adp = A.seed_mean([A.aligned(L, "partdC", f"pt4-lora16-metar-lr2e-4{s}", "metar", ids) for s in A.SEEDS])
    adt = A.seed_mean([A.aligned(N, "addB6", b6_run("metar", s, "metar"), "metar", ids) for s in A.SEEDS])
    adt2 = A.seed_mean([A.aligned(N, "addB6", b6t_run("metar", s, "metar"), "metar", ids) for s in A.SEEDS])
    fst = A.aligned(N, "addB1", "gate-qwen3-4b-fsthink-schema-s0", "metar", ids)
    idx = [r["x"] for r in S.bench_indices({"x": len(ids)})]
    for hyp, x, y, a, b in (("T3 metar", "4B+metar+think", "4B+metar", adt, adp),
                            ("T4 metar", "4B+metar+think", "4B fs5+think+schema", adt, fst),
                            ("T3b metar", "4B+metar+2stage", "4B+metar", adt2, adp),
                            ("T4b metar", "4B+metar+2stage", "4B fs5+think+schema", adt2, fst)):
        out["tests"].append(A.test_row(hyp, x, y, a, b, idx, "adapter+think"))
    out["metar"] = {"4B+metar": None if adp is None else float(adp.mean()),
                    "4B+metar+think": None if adt is None else float(adt.mean()),
                    "4B+metar+2stage": None if adt2 is None else float(adt2.mean()),
                    "4B fs5+think+schema": None if fst is None else float(fst.mean())}
    mt = {}
    for name, runs in (("4B+metar", [(MAIN_RES, "partdC", f"pt4-lora16-metar-lr2e-4{s}") for s in A.SEEDS]),
                       ("4B+metar+think", [(N, "addB6", b6_run("metar", s, "metar")) for s in A.SEEDS]),
                       ("4B+metar+2stage", [(N, "addB6", b6t_run("metar", s, "metar")) for s in A.SEEDS]),
                       ("4B fs5+think+schema", [(N, "addB1", "gate-qwen3-4b-fsthink-schema-s0")])):
        ts = [gen_tokens(*r) for r in runs]
        mt[name] = None if any(t is None for t in ts) else float(np.mean(
            [np.mean([v for (bn, _), v in t.items() if bn == "metar"]) for t in ts]))
    out["tokens"]["metar"] = mt
    out["status"] = "incomplete" if any(t["verdict"] == "MISSING" for t in out["tests"]) else "complete"
    out["rules"] = {"bootstrap": S.NB, "rng": "numpy default_rng(0), per set", "ci": "95% percentile",
                    "margin": S.MARGIN, "resampling": "items within benchmark; equal-domain composite"}
    p = RES / "analysis/addendum_b6.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print("== B6", out["status"])
    for t in out["tests"]:
        if "diff" in t:
            print(f"  {t['hyp']:12s} {t['x']} - {t['y']}: {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] {t['verdict']}")
        else:
            print(f"  {t['hyp']:12s} {t['x']} - {t['y']}: {t['verdict']}")
    print("  scores", json.dumps(out["sets"]), json.dumps(out["metar"]))
    print("  tokens", json.dumps(out["tokens"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
