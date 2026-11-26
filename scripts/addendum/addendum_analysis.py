"""Addendum analysis, B1-B4 (preregs/2026-11-26-addendum-baselines.md, "Tests"). Every result is EXPLORATORY: no
locked verdict (Parts A-G, gate "Stands") is changed by it. Statistics and wording: scripts/addendum/stats.py.

Inputs: new runs under <results-root>/add{B1,B2,B3,B4}/ (this worktree); locked runs under <locked-root>
(MOM_MAIN results: partdC, partdF, partdG, partdB, partbtest, partc); routes configs/addendum/b3_routes.json.

B1  METAR, untouched 4B, gate path. X = 4B+metar (Part D-C, 3 seeds). Schema arms (ties in this order): zero-shot,
    5-shot, 5-shot+thinking s0, thinking s0. Test B1: X minus the best 4B schema arm, item bootstrap (primary) and
    station-cluster bootstrap (sensitivity, gate section 4.6). Descriptive: schema minus same-server control
    (zs, fs, fsthink); thinking schema minus Part F base-qwen3-4b-think-s0 (other path). VOID: parity not
    1,000/1,000, a schema arm missing, a canary failure (gate rules).
B2  Spider (Part D-B, 2,000 items, 55 db_ids). Arms: untouched 4B / 8B + grammar, + exec-guided; 4B library +
    grammar, + exec-guided (library = frozen router, sql adapter seeds 0-2, untouched-4B+X fallback). Primary
    bootstrap: db_id clusters; item bootstrap reported. 4B and 8B reported separately:
      library minus each untouched arm; library+X minus untouched+X.
    VOID (grammar arms): the one-time test gold check rejected any query, or an output outside its grammar.
B3  Routed few-shot and thinking: items the frozen router sends to sql/tools get the arm's output, all other items
    keep the untouched base's locked output. Arms: 4B/8B 5-shot (greedy), 4B/8B thinking (T 0.6, seed 0).
    Sets core, para2 (equal-domain composite, within-benchmark bootstrap), spider, bfcl. Test: library minus each
    arm. The library is rebuilt from the stored routes and must equal the locked value to 2 decimals (else VOID).
B4  METAR rules-in-prompt + schema v1: 4B, 8B, 32B zero-shot; 32B thinking s0. Test B4: X minus the best arm (ties in
    that order), item bootstrap + station-cluster sensitivity. Descriptive: each rules arm minus the same model's
    no-rules schema arm (B1 / gate). VOID: a canary failure or a missing arm.

usage: <python with numpy, jsonschema [, xgrammar]> -P scripts/addendum/addendum_analysis.py [--blocks B1,B2,B3,B4]
       [--results-root results] [--locked-root results (tracked locked scores)]   -> results/analysis/addendum_<block>.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import stats as S  # noqa: E402


def _gate():
    spec = importlib.util.spec_from_file_location("gate_analysis", ROOT / "scripts/gate/gate_analysis.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main_dir() -> Path:
    return Path(os.environ.get("MOM_MAIN", str(ROOT.parent / "mom-lab")))


SEEDS = ["", "-s1", "-s2"]
X = "4B+metar"
METAR_DATA = ROOT / "data_partd_c/eval/aviation/metar/test.jsonl"


# ---------------------------------------------------------------- shared loaders
def scores(root: Path, step: str, run: str, bench: str, split="test"):
    """(ids, per-item values as 0/100 or chrF) or None if the run/benchmark is missing or incomplete."""
    p = Path(root) / step / run / "scores.json"
    if not p.exists():
        return None
    sc = json.loads(p.read_text())
    b = sc["benchmarks"].get(bench)
    if sc.get("split") != split or b is None or b.get("n_missing", 0):
        return None
    mult = 1.0 if bench.startswith("flores") else 100.0
    return b["ids"], np.array(b["correct"], float) * mult


def aligned(root, step, run, bench, ids):
    r = scores(root, step, run, bench)
    if r is None:
        return None
    m = dict(zip(*r))
    if set(ids) - set(m):
        return None
    return np.array([m[i] for i in ids])


def seed_mean(cols):
    return None if any(c is None for c in cols) else np.mean(cols, axis=0)


def test_row(hyp, x, y, A, B, idx, label_x, kind="wording", idx_note=None):
    if A is None or B is None:
        return {"hyp": hyp, "x": x, "y": y, "verdict": "MISSING"}
    d, lo, hi = S.diff_ci(A, B, idx)
    row = {"hyp": hyp, "x": x, "y": y, "diff": d, "lo": lo, "hi": hi,
           "verdict": S.wording(lo, hi, label_x) if kind == "wording" else "descriptive"}
    if idx_note:
        row["bootstrap"] = idx_note
    return row


# ---------------------------------------------------------------- METAR (B1, B4)
def metar_common(new_root, locked_root, step, systems, primary, order_x="adapter", parity_needed=False,
                 require_gens=True):
    GA = _gate()
    import jsonschema
    ids = json.loads((Path(locked_root) / "partdC/base-qwen3-8b/scores.json").read_text())["benchmarks"]["metar"]["ids"]
    items = [json.loads(l) for l in open(METAR_DATA)]
    assert [it["id"] for it in items] == ids
    station = [it["meta"]["raw"].split()[0] for it in items]
    validator = jsonschema.Draft202012Validator(json.loads((ROOT / "configs/gate/metar_schema.json").read_text()))
    arr, field, cost, trunc, lenient, canaries, missing, calm0 = {}, {}, {}, {}, {}, {}, [], {}
    calm = [i for i, it in enumerate(items) if it["reference"]["wind_dir_deg"] is None]
    for name, runs in systems.items():
        cols, fa = [], []
        for root, st, run in runs:
            b = GA.load_metar(str(root), st, run, ids)
            if b is None:
                missing.append(f"{st}/{run}"); cols = None; break
            cols.append(np.array(b["correct"], float) * 100)
            fa.append(b["extra"]["field_accuracy"])
            g = GA.gens(str(root), st, run)
            if st == step and g is not None:
                cost[name] = float(np.mean([x.get("n_out_tokens") or 0 for x in g.values()]))
                trunc[name] = 100.0 * float(np.mean([x.get("finish_reason") == "length" for x in g.values()]))
                lenient[name] = float(np.mean(GA.lenient_metar(items, g)))
                if "schema" in run:
                    canaries[name] = GA.canary(g, validator)
                from harness_d.score import metar as M
                objs = [M.parse_output(g[ids[i]]["output"]) if ids[i] in g else None for i in calm]
                calm0[name] = sum(1 for o in objs if o is not None and o.get("wind_dir_deg") == 0)
            elif st == step and "schema" in run:
                canaries[name] = None
        if cols is not None:
            arr[name] = np.mean(cols, axis=0)
            field[name] = {k: float(np.mean([d[k] for d in fa])) for k in fa[0]}
    item_idx = S.item_indices(len(ids))
    clus_idx = S.cluster_indices(station)
    void = []
    if parity_needed:
        pp = Path(new_root) / step / "parity.json"
        par = json.loads(pp.read_text()) if pp.exists() else None
        if not (par and par.get("ok")):
            void.append("parity not 1,000/1,000")
    miss = [a for a in primary if a not in arr] + ([X] if X not in arr else [])
    if miss:
        void.append("missing arms: " + ", ".join(miss))
    for name, c in canaries.items():
        if c is None:
            if require_gens:
                void.append(f"{name}: outputs missing, canary unchecked")
        elif c["unparseable"] or c["schema_invalid"] or c["fenced"]:
            void.append(f"{name}: canary failed {c}")
        if name in lenient and name in arr and lenient[name] > float(arr[name].mean()) + 1e-9:
            void.append(f"{name}: lenient-time score above strict")
    bst = S.best({k: arr[k] for k in primary if k in arr}, primary) if not miss else None
    T = []
    if bst:
        T.append(test_row("primary", X, bst, arr[X], arr[bst], item_idx, order_x, idx_note="item"))
        T.append(test_row("primary-cluster", X, bst, arr[X], arr[bst], clus_idx, order_x, idx_note="station cluster"))
    return {"ids": ids, "arr": arr, "field": field, "cost": cost, "trunc": trunc, "lenient": lenient,
            "canary": canaries, "missing": missing, "void": void, "best": bst, "tests": T, "item_idx": item_idx,
            "n_stations": len(set(station)), "calm_items": len(calm), "calm_written_as_0": calm0}


def b1(new_root, locked_root, require_gens=True):
    n, L = Path(new_root), Path(locked_root)
    sysd = {X: [(L, "partdC", f"pt4-lora16-metar-lr2e-4{s}") for s in SEEDS],
            "4B zero-shot (C)": [(L, "partdC", "base-qwen3-4b")],
            "4B few-shot (F)": [(L, "partdF", "base-qwen3-4b-fs")],
            "4B thinking s0 (F)": [(L, "partdF", "base-qwen3-4b-think-s0")],
            "4B few-shot+thinking s0 (F)": [(L, "partdF", "base-qwen3-4b-fsthink-s0")]}
    arms = [("4B zero-shot (gate, no schema)", "gate-qwen3-4b-zs-free"),
            ("4B few-shot (gate, no schema)", "gate-qwen3-4b-fs-free"),
            ("4B zero-shot + schema", "gate-qwen3-4b-zs-schema"), ("4B few-shot + schema", "gate-qwen3-4b-fs-schema"),
            ("4B few-shot+thinking + schema s0", "gate-qwen3-4b-fsthink-schema-s0"),
            ("4B thinking + schema s0", "gate-qwen3-4b-think-schema-s0"),
            ("4B few-shot+thinking (gate, no schema) s0", "gate-qwen3-4b-fsthink-free-s0")]
    for name, run in arms:
        sysd[name] = [(n, "addB1", run)]
    primary = ["4B zero-shot + schema", "4B few-shot + schema", "4B few-shot+thinking + schema s0",
               "4B thinking + schema s0"]
    R = metar_common(n, L, "addB1", sysd, primary, "adapter", parity_needed=True, require_gens=require_gens)
    A, idx = R["arr"], R["item_idx"]
    pairs = [("4B zero-shot + schema", "4B zero-shot (gate, no schema)", "same server"),
             ("4B few-shot + schema", "4B few-shot (gate, no schema)", "same server"),
             ("4B few-shot+thinking + schema s0", "4B few-shot+thinking (gate, no schema) s0", "same server"),
             ("4B thinking + schema s0", "4B thinking s0 (F)", "different serving path, no reasoning parser")]
    for a, b, note in pairs:
        t = test_row("schema effect", a, b, A.get(a), A.get(b), idx, "", kind="desc")
        t["note"] = note
        R["tests"].append(t)
    for ctx in ("4B zero-shot (C)", "4B few-shot (F)"):  # parity context: gate-path control vs locked run
        R["tests"].append(test_row("path context", ctx.replace(" (C)", "").replace(" (F)", ""), ctx,
                                   A.get(ctx.split(" (")[0] + " (gate, no schema)"), A.get(ctx), idx, "", "desc"))
    return finish("B1", R, "same base, training vs format only")


def b4(new_root, locked_root, require_gens=True):
    n, L = Path(new_root), Path(locked_root)
    sysd = {X: [(L, "partdC", f"pt4-lora16-metar-lr2e-4{s}") for s in SEEDS],
            "4B zero-shot + schema (B1)": [(n, "addB1", "gate-qwen3-4b-zs-schema")],
            "8B zero-shot + schema (gate)": [(L, "partdG", "gate-qwen3-8b-zs-schema")],
            "32B zero-shot + schema (gate)": [(L, "partdG", "gate-qwen3-32b-zs-schema")],
            "32B thinking + schema s0 (gate)": [(L, "partdG", "gate-qwen3-32b-think-schema-s0")]}
    arms = [("4B rules + schema", "rules-qwen3-4b-zs-schema"), ("8B rules + schema", "rules-qwen3-8b-zs-schema"),
            ("32B rules + schema", "rules-qwen3-32b-zs-schema"),
            ("32B rules + thinking + schema s0", "rules-qwen3-32b-think-schema-s0")]
    for name, run in arms:
        sysd[name] = [(n, "addB4", run)]
    primary = [a for a, _ in arms]
    R = metar_common(n, L, "addB4", sysd, primary, "adapter", parity_needed=False, require_gens=require_gens)
    A, idx = R["arr"], R["item_idx"]
    for a, b in zip(primary, ["4B zero-shot + schema (B1)", "8B zero-shot + schema (gate)",
                              "32B zero-shot + schema (gate)", "32B thinking + schema s0 (gate)"]):
        R["tests"].append(test_row("rules effect", a, b, A.get(a), A.get(b), idx, "", kind="desc"))
    return finish("B4", R, "format and stated rules vs training")


def finish(block, R, label):
    A = R.pop("arr")
    R.pop("item_idx")
    out = {"block": block, "exploratory": True, "label": label, "n": len(R.pop("ids")),
           "scores": {k: float(v.mean()) for k, v in A.items()}, **R,
           "token_ratio_to_adapter": {k: v / 143.22666666666666 for k, v in R["cost"].items()},
           "token_counts_unreliable": [k for k, v in R["cost"].items() if "thinking" in k and v < 300],
           "rules": {"bootstrap": S.NB, "rng": "numpy default_rng(0)", "ci": "95% percentile", "margin": S.MARGIN}}
    out["void_reasons"] = out.pop("void")
    out["status"] = "VOID" if out["void_reasons"] else "complete"
    return out


# ---------------------------------------------------------------- routes / library
def routes(set_name: str, bench: str):
    r = json.loads((ROOT / "configs/addendum/b3_routes.json").read_text())["sets"][set_name][bench]
    return r["ids"], r["pred"]


LOCKED_LIB = {  # (analysis file, path to the locked 4B library value)
    "core": ("partb_test_embed-lr.json", lambda d: d["systems"]["4B lora"]["core"]["score"]),
    "para2": ("partc_embed-lr.json", lambda d: d["systems"]["4B lora"]["para2"]),
    "spider": ("partd_b_embed-lr.json", lambda d: d["scores"]["sql"]["4B lib"]),
    "bfcl": ("partd_b_embed-lr.json", lambda d: d["scores"]["tools"]["4B lib"]),
}
CORE = {"gsm8k": "math", "math500": "math", "humaneval_plus": "code", "mbpp_plus": "code", "livecodebench": "code",
        "bird_dev": "sql", "bfcl": "tools", "flores200": "translate", "mmlu_pro": "general", "ifeval": "general"}
PARA = {"gsm8k_pp": "math", "bird_pp": "sql", "mbpp_pp": "code", "bfcl_pp": "tools", "mmlupro_pp": "general",
        "flores_pp": "translate"}
SETS = {"core": ("partbtest", CORE), "para2": ("partc", PARA), "spider": ("partdB", {"bird_dev": "sql"}),
        "bfcl": ("partdB", {"bfcl": "tools"})}
ROUTED = ("sql", "tools")


def routed_system(set_name, bset, base_vals: dict, routed_vals_for):
    """bench -> per-item array: routed items (pred in sql/tools) take routed_vals_for(bench, pred, ids) else base."""
    out = {}
    for b in bset:
        ids, pred = routes(set_name, b)
        base = base_vals[b]
        if base is None:
            return None
        col = base.copy()
        mask = np.array([p in ROUTED for p in pred])
        if mask.any():
            for dom in ROUTED:
                sel = np.array([p == dom for p in pred])
                if not sel.any():
                    continue
                v = routed_vals_for(b, dom, [i for i, s in zip(ids, sel) if s])
                if v is None:
                    return None
                col[sel] = v
        out[b] = col
    return out


def library(locked_root, set_name):
    """Seed-averaged locked 4B library (adapter for the predicted domain, else untouched 4B), per benchmark."""
    step, bset = SETS[set_name]
    L = Path(locked_root)
    base = {b: aligned(L, step, "base-qwen3-4b", b, routes(set_name, b)[0]) for b in bset}
    seeds = []
    for s in SEEDS:
        sysd = routed_system(set_name, bset, base,
                             lambda b, dom, ids, s=s: aligned(L, step, f"pt4-lora16-{dom}-lr2e-4{s}", b, ids))
        if sysd is None:
            return None
        seeds.append(sysd)
    return {b: np.mean([x[b] for x in seeds], axis=0) for b in bset}


def locked_value(locked_root, set_name):
    f, get = LOCKED_LIB[set_name]
    return float(get(json.loads((Path(locked_root) / "analysis" / f).read_text())))


# ---------------------------------------------------------------- B2
def b2(new_root, locked_root, require_canary=True):
    n, L = Path(new_root), Path(locked_root)
    ids, pred = routes("spider", "bird_dev")
    if set(pred) != {"sql"}:  # locked router accuracy on Spider is 1.0; lib+X has no tools-adapter+X runs
        raise SystemExit("B2 expects every Spider item routed to sql")
    data = {json.loads(l)["id"]: json.loads(l) for l in open(main_dir() / "data_partd/eval/sql/bird_dev/test.jsonl")}
    dbs = [data[i]["meta"]["db_id"] for i in ids]
    lib = library(L, "spider")
    sysd = {"4B lib": lib["bird_dev"] if lib else None,
            "4B": aligned(L, "partdB", "base-qwen3-4b", "bird_dev", ids),
            "8B": aligned(L, "partdB", "base-qwen3-8b", "bird_dev", ids)}
    for m in ("4b", "8b"):
        for x in ("grammar", "execguided"):
            sysd[f"{m.upper()} {x}"] = aligned(n, "addB2", f"sql-qwen3-{m}-{x}", "bird_dev", ids)
    for x in ("grammar", "execguided"):
        fb = sysd[f"4B {x}"]
        cols = []
        for s in SEEDS:
            ad = aligned(n, "addB2", f"sql-4blib-{x}{s}", "bird_dev", ids)
            cols.append(None if ad is None or fb is None else np.where([p == "sql" for p in pred], ad, fb))
        sysd[f"4B lib {x}"] = seed_mean(cols)
    void = []
    vr = n / "addendum/sql_grammar_gold_check_test.json"
    vrep = json.loads(vr.read_text()) if vr.exists() else None
    if not vrep or vrep["accepted_default_ws"] != vrep["n"] or vrep["accepted_strict_ws"] != vrep["n"]:
        void.append("grammar arms: test gold check missing or rejected gold (VOID gate)")
    canary = {}
    try:
        import xgrammar as xg
        from xgrammar.testing import _is_grammar_accept_string as accepts
        suffix = ".strict.ebnf" if (ROOT / "configs/addendum/sql_strict_ws").exists() else ".ebnf"
        gram = {}
        for run in ["sql-qwen3-4b-grammar", "sql-qwen3-8b-grammar"] + [f"sql-4blib-grammar{s}" for s in SEEDS]:
            p = n / "addB2" / run / "gen/sql/bird_dev.test.jsonl"
            if not p.exists():
                canary[run] = None
                continue
            bad = trunc = 0
            for l in open(p):
                r = json.loads(l)
                if r.get("finish_reason") == "length":
                    trunc += 1
                    continue
                db = data[r["id"]]["meta"]["db_id"]
                if db not in gram:
                    gram[db] = xg.Grammar.from_ebnf((ROOT / f"configs/addendum/sql_grammar/{db}{suffix}").read_text())
                bad += not accepts(gram[db], r.get("output") or "")
            canary[run] = {"not_in_grammar": bad, "truncated": trunc}
    except ImportError:
        canary = {"unchecked": "xgrammar not installed"}
    for run, c in canary.items():
        if c is None or isinstance(c, str):
            if require_canary:
                void.append(f"{run}: canary unchecked")
        elif c["not_in_grammar"]:
            void.append(f"{run}: {c['not_in_grammar']} outputs outside the grammar (grammar not applied)")
    clus, item = S.cluster_indices(dbs), S.item_indices(len(ids))
    T = []
    for m in ("4B", "8B"):
        for x in ("grammar", "execguided"):
            for hyp, a, b in ((f"{m}: library - {m} {x}", "4B lib", f"{m} {x}"),
                              (f"{m}: library+{x} - {m}+{x}", f"4B lib {x}", f"{m} {x}")):
                for idx, tag in ((clus, "db_id cluster (primary)"), (item, "item")):
                    T.append(test_row(hyp, a, b, sysd.get(a), sysd.get(b), idx, "library", idx_note=tag))
    for x in ("grammar", "execguided"):
        for a, b in ((f"4B {x}", "4B"), (f"8B {x}", "8B"), (f"4B lib {x}", "4B lib")):
            T.append(test_row(f"{x} effect", a, b, sysd.get(a), sysd.get(b), clus, "", "desc", "db_id cluster"))
    lv = locked_value(L, "spider")
    rep = float(lib["bird_dev"].mean()) if lib else None
    if rep is None or round(rep, 2) != round(lv, 2):
        void.append(f"library rebuild {rep} does not reproduce the locked {lv}")
    sel = {}
    for run in ["sql-qwen3-4b-execguided", "sql-qwen3-8b-execguided"] + [f"sql-4blib-execguided{s}" for s in SEEDS]:
        p = n / "addB2" / run / "gen/sql/bird_dev.test.select.json"
        sel[run] = json.loads(p.read_text()) if p.exists() else None
    par = n / "addB2/parity.json"
    return {"block": "B2", "exploratory": True, "n": len(ids), "n_db": len(set(dbs)),
            "scores": {k: (float(v.mean()) if v is not None else None) for k, v in sysd.items()},
            "locked_library": lv, "library_rebuilt": rep, "void_gate": vrep and {k: vrep[k] for k in vrep if
                                                                              not k.startswith("rejected")},
            "canary": canary, "selection": sel, "greedy_parity_reported": json.loads(par.read_text()) if par.exists()
            else None, "tests": T, "void_reasons": void,
            "status": ("VOID (grammar arms)" if void and all("grammar" in v for v in void) else "VOID" if void else
                       "incomplete" if any(t["verdict"] == "MISSING" for t in T) else "complete"),
            "rules": {"bootstrap": S.NB, "rng": "numpy default_rng(0)", "ci": "95% percentile", "margin": S.MARGIN,
                      "primary": "db_id cluster bootstrap"}}


# ---------------------------------------------------------------- B3
def b3(new_root, locked_root):
    n, L = Path(new_root), Path(locked_root)
    out = {"block": "B3", "exploratory": True, "sets": {}, "tests": [], "void_reasons": []}
    for set_name, (step, bset) in SETS.items():
        lib = library(L, set_name)
        lv = locked_value(L, set_name)
        rep = S.comp(lib, bset) if lib else None
        if rep is None or round(rep, 2) != round(lv, 2):
            out["void_reasons"].append(f"{set_name}: library rebuild {rep} != locked {lv}")
        sysd = {"4B lib": lib}
        for m in ("4b", "8b"):
            base = {b: aligned(L, step, f"base-qwen3-{m}", b, routes(set_name, b)[0]) for b in bset}
            sysd[f"{m.upper()} base"] = None if any(v is None for v in base.values()) else base
            for arm in ("fs5", "think-s0"):
                run = f"b3-qwen3-{m}-{arm}-{set_name}"
                sysd[f"{m.upper()} routed {arm}"] = routed_system(
                    set_name, bset, base, lambda b, dom, ids, run=run: aligned(n, "addB3", run, b, ids))
        idx = S.bench_indices({b: len(routes(set_name, b)[0]) for b in bset})
        out["sets"][set_name] = {"locked_library": lv, "library_rebuilt": rep,
                                 "n_routed": {b: sum(p in ROUTED for p in routes(set_name, b)[1]) for b in bset},
                                 "scores": {k: (S.comp(v, bset) if v else None) for k, v in sysd.items()}}
        for arm in ("4B routed fs5", "4B routed think-s0", "8B routed fs5", "8B routed think-s0"):
            A, B = sysd["4B lib"], sysd[arm]
            if A is None or B is None:
                out["tests"].append({"hyp": f"B3 {set_name}", "x": "4B lib", "y": arm, "verdict": "MISSING"})
                continue
            d, lo, hi = S.comp_diff_ci(A, B, bset, idx)
            out["tests"].append({"hyp": f"B3 {set_name}", "x": "4B lib", "y": arm, "diff": d, "lo": lo, "hi": hi,
                                 "verdict": S.wording(lo, hi, "library")})
    out["status"] = ("VOID" if out["void_reasons"] else
                     "incomplete" if any(t["verdict"] == "MISSING" for t in out["tests"]) else "complete")
    out["rules"] = {"bootstrap": S.NB, "rng": "numpy default_rng(0), per set", "ci": "95% percentile",
                    "margin": S.MARGIN, "resampling": "items within benchmark; equal-domain composite"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="B1,B2,B3,B4")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--locked-root", default=str(ROOT / "results"))  # tracked scores (= MOM_MAIN scores)
    ap.add_argument("--out-dir", default=str(ROOT / "results/analysis"))
    a = ap.parse_args(argv)
    fn = {"B1": lambda: b1(a.results_root, a.locked_root), "B2": lambda: b2(a.results_root, a.locked_root),
          "B3": lambda: b3(a.results_root, a.locked_root), "B4": lambda: b4(a.results_root, a.locked_root)}
    os.makedirs(a.out_dir, exist_ok=True)
    for blk in a.blocks.split(","):
        res = fn[blk]()
        p = Path(a.out_dir) / f"addendum_{blk.lower()}.json"
        p.write_text(json.dumps(res, indent=1, default=float))
        print(f"== {blk} ({res.get('status')})")
        for t in res["tests"]:
            if "diff" in t:
                print(f"  {t['hyp']:28s} {t['x']} - {t['y']}: {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] "
                      f"{t['verdict']}" + (f" ({t['bootstrap']})" if t.get("bootstrap") else ""))
            else:
                print(f"  {t['hyp']:28s} {t.get('x')} - {t.get('y')}: {t['verdict']}")
        print("  void:", res.get("void_reasons") or res.get("void"), "->", p)


if __name__ == "__main__":
    main()
