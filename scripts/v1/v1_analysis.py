"""V1 confirmatory analysis: paper 3 Part B analysis on Granite 4.1 (card: preregs/2026-11-27-v1-granite.md).

This is a wrapper over the frozen `scripts/partb_analysis.py` (never edited here): its constants,
`comp()` composite, verdict rule and bootstrap pattern are imported / reused. Where paper 3's
`main()` is monolithic (loading at its lines 69-79, `item_texts` at 82-90, seeding/routing and the
per-set loop at 98-172), the minimum needed is copied below with the source named at each copy.

Statistics (identical to paper 3 Part B): per-item score averaged over seeds; paired item bootstrap,
2,000 resamples within benchmark, 95% percentile CI; "beats" PASS iff CI low > 0; "non-inferior"
PASS iff CI low > -2.0; FAIL iff CI high < bar; else INCONCLUSIVE; a hypothesis passes iff every
component passes; no multiplicity correction.

RNG choice: paper 3 uses `numpy.random.default_rng(0)` (`partb_analysis.py:101`, a Generator, whose
`integers` stream differs from the legacy `RandomState(0)`). Every bootstrap here therefore also
uses `default_rng(0)`, so V1 CIs are on the same footing and the paper-3 equivalence test can match
to 1e-9. The difference-in-differences bootstrap draws, for each resample, first the Granite indices
and then the Qwen indices from that one Generator: sequential draws from one Generator are
independent pseudo-random draws, whereas seeding two Generators identically would reuse the same
index sequence for benchmarks of equal length (they are the same items) and would not be independent.

Arms (V1 names, card): base-granite41-3b; pooled g3-pooled-lr<lr> x3 seeds; library
g3-lora16-<d>-lr<lora_lr> x3 seeds routed per configs/v1/routes.json; distill g3-distill-lr<lr> x3;
8B base-granite41-8b; secondary all6 (same LoRA runs, every domain routed to its own adapter) and
b3-pooled (base-init, 1 seed) if present. FP8 arms are dropped (Deviation 3) and are not included.
Library routes, the LoRA lr and the pooled run are read from configs/v1/routes.json, never hard-coded.

usage: .venv/bin/python -P scripts/v1/v1_analysis.py --split dev|test [--router embed-lr|oracle]
       [--strict] [--qwen-root ../mom-lab-w19/results]
  dev results: results/v1gen/<run>/scores.json; test: results/v1test/<run>/scores.json.
Writes results/analysis/v1_<split>_<router>.json.
"""
from __future__ import annotations

import argparse, importlib.util, json, re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load_partb():
    spec = importlib.util.spec_from_file_location("partb_analysis", ROOT / "scripts/partb_analysis.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


PB = _load_partb()
# Reused verbatim from partb_analysis (lines 20-28, 192-197): benchmark->domain maps and composite.
SETS, D = PB.SETS, PB.D
SEEDS, NI, NB = PB.SEEDS, PB.NI, PB.NB
comp = PB.comp


# ---- configs / arms ----------------------------------------------------------

def load_routes_config(path) -> dict:
    return json.loads(Path(path).read_text())


def load_memory_config(path) -> dict:
    return json.loads(Path(path).read_text())


def _lr_of(run: str) -> str:
    m = re.search(r"-lr([^/]+)$", run)
    if not m:
        raise ValueError(f"run name has no -lr<lr> suffix: {run}")
    return m.group(1)


def build_arms(routes_cfg: dict) -> dict:
    """V1 arm run names from routes.json (lora lr + pooled run read there, not hard-coded)."""
    lora_lr, pooled_run = routes_cfg["lora_lr"], routes_cfg["pooled"]
    distill_lr = _lr_of(pooled_run)  # card: distilled uses the pooled winner lr
    return {
        "base": [routes_cfg.get("base", "base-granite41-3b")],
        "pooled": [f"{pooled_run}{s}" for s in SEEDS],
        "lora": [f"g3-lora16-{{d}}-lr{lora_lr}{s}" for s in SEEDS],
        "distill": [f"g3-distill-lr{distill_lr}{s}" for s in SEEDS],
        "8B": ["base-granite41-8b"],
        "all6": [f"g3-lora16-{{d}}-lr{lora_lr}{s}" for s in SEEDS],
        "b3-pooled": [f"b3-pooled-lr{distill_lr}"],  # base-init pooled, as paper 3 b4-pooled-lr2e-5
    }


def lib_routes_for(arm: str, routes_cfg: dict):
    """Domains routed to their adapter for a library arm, else None (not a library)."""
    if arm == "lora":
        return list(routes_cfg["routes"])
    if arm == "all6":
        return list(D)  # secondary: every domain routed to its own adapter
    return None


def memory_for_k(memory_cfg: dict, k: int) -> dict:
    """H2-G serving-memory row for routed count k (configs/v1/memory.json by_adapter_count)."""
    row = memory_cfg["by_adapter_count"][str(int(k))]  # KeyError for k with no row (e.g. 0)
    return {"k": int(k), "adapters_bytes": row["adapters_bytes"],
            "total_b1x8192": row["total_b1x8192"], "total_b1x8192_GB": row["total_b1x8192_GB"],
            "ratio_vs_g8": row["ratio_vs_g8"]}


def points_per_gb(score: float, total_gb: float) -> float:
    return float(score) / float(total_gb)


def verdict_for(lo: float, hi: float, bar: float) -> str:
    """Verdict rule copied from partb_analysis.py:171."""
    return "PASS" if lo > bar else "FAIL" if hi < bar else "INCONCLUSIVE"


def _components(x, y, kind_by_set, hyp, label_prefix):
    out = []
    for sname, kind in kind_by_set:
        sym = ">" if kind == "beats" else ">="
        suffix = "" if kind == "beats" else " - 2"
        out.append((hyp, f"{label_prefix} {x} {sym} {y}{suffix} [{sname}]", x, y, sname, kind))
    return out


def granite_family(routes_cfg: dict) -> dict:
    """Granite-3B family: H1-G (beats base all sets, beats pooled core, NI pooled para/mixed),
    H2-G (NI to 8B all sets), H3-G (beats distill core, NI distill para/mixed). Card Hypotheses."""
    c = []
    c += _components("lora", "base", [(s, "beats") for s in SETS], "H1-G", "Granite")
    c += _components("lora", "pooled", [("core", "beats"), ("para", "ni"), ("mixed", "ni")], "H1-G", "Granite")
    c += _components("lora", "distill", [("core", "beats"), ("para", "ni"), ("mixed", "ni")], "H3-G", "Granite")
    c += _components("lora", "8B", [(s, "ni") for s in SETS], "H2-G", "Granite")
    return {"label": "Granite-3B", "arms": build_arms(routes_cfg),
            "lib_routes": {"lora": list(routes_cfg["routes"]), "all6": list(D)},
            "lib_fallback": {"lora": "base", "all6": "base"}, "components": c,
            "routes": list(routes_cfg["routes"])}


def qwen4b_family() -> dict:
    """Paper 3 Qwen3-4B family, arms/routes/components taken from frozen partb_analysis
    (ARMS['4B'], ROUTES['4B'], tests('4B') at its lines 31-66; quantised 4-bit tests excluded)."""
    arms = {k: v for k, v in PB.ARMS["4B"].items()
            if k in ("base", "pooled", "lora", "distill", "pooled-Base-init", "8B")}
    return {"label": "4B", "arms": arms, "lib_routes": {"lora": list(PB.ROUTES["4B"])},
            "lib_fallback": {"lora": "base"},
            "components": [t for t in PB.tests("4B") if t[0] != "H2-4bit"],
            "routes": list(PB.ROUTES["4B"])}


# ---- loading (copied from partb_analysis.py:69-90, roots/data_root parameterised) ----

def load_scores(run, split, need, results_roots):
    """First scores.json under any root in `results_roots` holding every benchmark of set `need`."""
    bset = SETS[need] if isinstance(need, str) else need
    for root in results_roots:
        p = Path(root) / run / "scores.json"
        if p.exists():
            sc = json.loads(p.read_text())
            if sc.get("split", "dev") != split:
                continue
            if all(b in sc["benchmarks"] for b in bset):
                return sc["benchmarks"]
    return None


def item_texts(split, bench, ids, data_root):
    """Prompt texts + true domains for `ids`; copy of partb_analysis.py:82-90 with data_root."""
    data_root = Path(data_root)
    rows = {}
    sub = PB.DIR[bench]
    if sub in ("para", "mixed"):
        path = data_root / f"eval/{sub}/{bench}/{split}.jsonl"
    else:
        path = next(data_root / f"eval/{d}/{bench}/{split}.jsonl" for d in D
                    if (data_root / f"eval/{d}/{bench}/{split}.jsonl").exists())
    for line in path.read_text().split("\n"):  # as partb_analysis (iterates on \n); splitlines() also splits on U+2028
        if line.strip():
            r = json.loads(line); rows[r["id"]] = r
    return [next(m["content"] for m in rows[i]["messages"] if m["role"] == "user") for i in ids], \
        [rows[i].get("meta", {}).get("source_domain", SETS["core"].get(bench) or SETS["para"].get(bench))
         for i in ids]


# ---- composites split by routed / unrouted domains ----------------------------

def composite_subset(arr, bset, domains, idx=None):
    """Composite over only benchmarks whose domain is in `domains`; None if there are none."""
    ds = {}
    for b, d in bset.items():
        if d not in domains:
            continue
        x = arr[b] if idx is None else arr[b][idx[b]]
        ds.setdefault(d, []).append(x.mean())
    return float(np.mean([np.mean(v) for v in ds.values()])) if ds else None


def split_differences(x, y, bset, routed_domains, idxs=None):
    """Overall / routed-only / unrouted-only composite difference (x - y), with CIs if idxs given."""
    routed = set(routed_domains); all_domains = set(bset.values())

    def one(domains):
        d = composite_subset(x, bset, domains) - composite_subset(y, bset, domains) \
            if composite_subset(x, bset, domains) is not None else None
        if d is None:
            return {"diff": None}
        out = {"diff": float(d)}
        if idxs is not None:
            bs = np.array([composite_subset(x, bset, domains, i) - composite_subset(y, bset, domains, i)
                           for i in idxs])
            out["lo"], out["hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        return out

    return {"overall": one(all_domains), "routed": one(routed), "unrouted": one(all_domains - routed)}


def diff_in_diff(gx, gy, qx, qy, bset, routed_domains, nb=NB, rng=None):
    """Difference-in-differences (Granite diff) - (Qwen diff) with a 95% bootstrap CI.

    Independent resampling of the two families' items within benchmark: per resample the Granite
    indices are drawn first and the Qwen indices next from the single `default_rng(0)` Generator
    (see module docstring for why one Generator, sequential draws). Routed/unrouted splits included.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    routed = set(routed_domains); all_domains = set(bset.values())

    def point(x, y, domains):
        a, b = composite_subset(x, bset, domains), composite_subset(y, bset, domains)
        return None if a is None else a - b

    def did(domains):
        g, q = point(gx, gy, domains), point(qx, qy, domains)
        return None if g is None or q is None else float(g - q)

    boots = {name: [] for name in ("overall", "routed", "unrouted")}
    domain_sets = {"overall": all_domains, "routed": routed, "unrouted": all_domains - routed}
    for _ in range(nb):
        gi = {b: rng.integers(0, len(gx[b]), len(gx[b])) for b in bset}
        qi = {b: rng.integers(0, len(qx[b]), len(qx[b])) for b in bset}
        for name, domains in domain_sets.items():
            if did(domains) is None:
                continue
            boots[name].append(
                (composite_subset(gx, bset, domains, gi) - composite_subset(gy, bset, domains, gi))
                - (composite_subset(qx, bset, domains, qi) - composite_subset(qy, bset, domains, qi)))
    out = {}
    for name in boots:
        d = did(domain_sets[name])
        if d is None:
            out[name] = {"diff": None}
        else:
            bs = np.array(boots[name])
            out[name] = {"diff": d, "lo": float(np.percentile(bs, 2.5)),
                         "hi": float(np.percentile(bs, 97.5))}
    out["diff"], out["lo"], out["hi"] = out["overall"]["diff"], out["overall"]["lo"], out["overall"]["hi"]
    return out


# ---- core analysis (structure copied from partb_analysis.py:98-177, parameterised) ----

def analyse_family(family, split, results_roots, data_root=ROOT / "data", router="embed-lr",
                   routes_by_bench=None, route_provider=None, rng=None, nb=NB, strict=False,
                   router_pickle=ROOT / "artifacts/router_e5lr.pkl"):
    """Returns (report_dict, arrays_by_set). Missing arms are reported and skipped, never fatal
    (unless strict, which requires every seed of every arm)."""
    roots = [Path(r) for r in results_roots]
    if rng is None:
        rng = np.random.default_rng(0)  # partb_analysis.py:101
    label, arms = family["label"], family["arms"]
    out = {"split": split, "router": router, "family": label, "systems": {}, "tests": [],
           "missing": [], "router_acc": {}}
    arrays_by_set, engine = {}, {"rt": None, "emb": None, "memo": {}}
    cache = {}

    def load_cached(run, sname):
        if run not in cache:
            cache[run] = load_scores(run, split, sname, roots)
        return cache[run]

    for sname, bset in SETS.items():
        cache = {}
        ref = load_scores(arms["base"][0], split, sname, roots)
        if ref is None:
            out["missing"].append(f"{arms['base'][0]} {sname}"); continue
        ids = {b: ref[b]["ids"] for b in bset}
        # routing: copy of partb_analysis.py:110-123 (frozen router, memoised per benchmark)
        route = {}
        for b in bset:
            if routes_by_bench is not None:
                route[b] = list(routes_by_bench[b]); continue
            if route_provider is not None:
                route[b] = list(route_provider(b, ids[b])); continue
            texts, truth = item_texts(split, b, ids[b], data_root)
            if router == "oracle":
                route[b] = truth
            elif b in engine["memo"]:
                route[b] = engine["memo"][b]
            else:
                if engine["rt"] is None:
                    import pickle
                    engine["rt"] = pickle.load(open(router_pickle, "rb"))
                if engine["emb"] is None:
                    from sentence_transformers import SentenceTransformer
                    rt = engine["rt"]
                    emb = SentenceTransformer(rt["emb_model"], device="cpu", revision=rt["emb_revision"])
                    emb.max_seq_length = 512; engine["emb"] = emb
                E = engine["emb"].encode(["query: " + t[:4000] for t in texts], batch_size=64,
                                         normalize_embeddings=True, show_progress_bar=False)
                route[b] = engine["memo"][b] = list(engine["rt"]["clf"].predict(E))
            out["router_acc"][f"{label}/{b}"] = float(np.mean(
                [p == t for p, t in zip(route[b], truth)]))

        # per_item: copy of partb_analysis.py:125-145, also keeping per-seed arrays for seed SDs
        def per_item(run_names, lib_routes, fallback, missing_sink):
            seeds = []
            for rn in run_names:
                arrs = {}
                for b in bset:
                    col = []
                    for i, dom in enumerate(route[b]):
                        r = rn.format(d=dom) if (lib_routes and dom in lib_routes) else \
                            (fallback if lib_routes else rn)
                        sc = load_cached(r, sname)
                        if sc is None or sc[b]["ids"] != ids[b]:
                            missing_sink.add(r); arrs = None; break
                        col.append(sc[b]["correct"][i])
                    if arrs is None:
                        break
                    arrs[b] = np.array(col, float) * (1 if b.startswith("flores") else 100)
                if arrs is not None:
                    seeds.append(arrs)
            if not seeds:
                return None, 0, []
            return {b: np.mean([s[b] for s in seeds], axis=0) for b in bset}, len(seeds), seeds

        return_missing, sysarr, seed_info = set(), {}, {}
        for arm, names in arms.items():
            lib = family.get("lib_routes", {}).get(arm)
            fb = arms[family["lib_fallback"][arm]][0] if lib else None
            arr, n, seeds = per_item(names, lib, fb, return_missing)
            if strict and n != len(names):
                raise SystemExit(f"--strict: {label} {arm} {sname} has {n}/{len(names)} seeds")
            if arr is None:
                continue
            sysarr[arm] = arr; seed_info[arm] = seeds
            seed_scores = [comp(s, bset) for s in seeds]
            out["systems"].setdefault(f"{label} {arm}", {})[sname] = {
                "score": comp(arr, bset), "seeds": n, "seed_scores": seed_scores,
                "seed_sd": float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0}
        out["missing"] += sorted(f"{r} ({sname})" for r in return_missing)
        arrays_by_set[sname] = sysarr
        idxs = [{b: rng.integers(0, len(ids[b]), len(ids[b])) for b in bset} for _ in range(nb)]
        for hyp, lab, x, y, s, kind in family["components"]:
            if s != sname:
                continue
            entry = {"hyp": hyp, "test": lab, "x": x, "y": y, "set": s, "kind": kind}
            if x not in sysarr or y not in sysarr:
                entry["verdict"] = "MISSING"; out["tests"].append(entry); continue
            diff = comp(sysarr[x], bset) - comp(sysarr[y], bset)
            bs = np.array([comp(sysarr[x], bset, i) - comp(sysarr[y], bset, i) for i in idxs])
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            bar = 0.0 if kind == "beats" else NI
            entry.update({"diff": float(diff), "lo": lo, "hi": hi, "bar": bar,
                          "verdict": verdict_for(lo, hi, bar),
                          "split": split_differences(sysarr[x], sysarr[y], bset,
                                                     family.get("routes", []), idxs)})
            out["tests"].append(entry)
    verdicts = {}
    for t in out["tests"]:
        verdicts.setdefault(t["hyp"], []).append(t["verdict"])
    out["hypotheses"] = {h: ("PASS" if all(v == "PASS" for v in vs) else "MISSING" if "MISSING" in vs
                             else "FAIL" if "FAIL" in vs else "INCONCLUSIVE")
                         for h, vs in verdicts.items()}
    return out, arrays_by_set


def build_replication(granite_rep, granite_arrays, qwen_arrays, qwen_json_path,
                      granite_routes, qwen_routes, nb=NB, rng=None):
    """Replication rows: Granite vs Qwen3-4B (from paper 3's analysis JSON) + diff-in-diff.

    Qwen diff/CI/verdict are taken verbatim from paper 3's JSON at `qwen_json_path`; the
    diff-in-diff bootstrap uses per-item arrays from both families (see diff_in_diff).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    qwen_json = json.loads(Path(qwen_json_path).read_text()) if Path(qwen_json_path).exists() else {}
    qwen_by_label = {t["test"]: t for t in qwen_json.get("tests", [])}
    qwen_label = {(x, y, s): lab for _h, lab, x, y, s, _k in PB.tests("4B")}
    rows = []
    for t in granite_rep["tests"]:
        x, y, s = t["x"], t["y"], t["set"]
        q = qwen_by_label.get(qwen_label.get((x, y, s)))
        row = {"hyp_granite": t["hyp"], "hyp_qwen": q.get("hyp") if q else None,
               "component": f"{x} vs {y} [{s}]", "x": x, "y": y, "set": s, "kind": t["kind"],
               "granite": {k: t.get(k) for k in ("diff", "lo", "hi", "bar", "verdict", "split")},
               "qwen": ({k: q.get(k) for k in ("diff", "lo", "hi", "bar", "verdict")} if q else None)}
        ga, qa = granite_arrays.get(s, {}), qwen_arrays.get(s, {})
        if t.get("verdict") == "MISSING" or q is None or x not in ga or y not in ga \
                or x not in qa or y not in qa:
            row["diff_in_diff"] = None
        else:
            row["diff_in_diff"] = diff_in_diff(ga[x], ga[y], qa[x], qa[y], SETS[s],
                                               granite_routes, nb=nb, rng=rng)
            row["qwen_split"] = split_differences(qa[x], qa[y], SETS[s], qwen_routes)
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--router", default="embed-lr", choices=["embed-lr", "oracle"])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--qwen-root", default=str(ROOT.parent / "mom-lab-w19/results"),
                    help="paper 3 results root (contains partb*/ and analysis/)")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--routes", default=str(ROOT / "configs/v1/routes.json"))
    ap.add_argument("--memory", default=str(ROOT / "configs/v1/memory.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    routes_cfg = load_routes_config(a.routes)
    fam = granite_family(routes_cfg)
    step = "v1gen" if a.split == "dev" else "v1test"
    rep, g_arrays = analyse_family(fam, a.split, [Path(a.results_root) / step],
                                   router=a.router, strict=a.strict)
    if not routes_cfg["routes"]:  # card change 6: no routed domain -> H1-G/H3-G VOID
        for h in ("H1-G", "H3-G"):
            if h in rep["hypotheses"]:
                rep["hypotheses"][h] = "VOID"

    # H2-G memory context (card H2-G): ratio for the routed count k, points per GB
    mem_cfg = load_memory_config(a.memory)
    k = len(routes_cfg["routes"])
    try:
        mem_row = memory_for_k(mem_cfg, k)
    except KeyError:
        mem_row = None
    rep["h2_memory"] = {}
    if mem_row is not None:
        g8_gb = mem_cfg.get("g8_total_b1x8192_GB")
        for sname in SETS:
            lib = rep["systems"].get("Granite-3B lora", {}).get(sname)
            eight = rep["systems"].get("Granite-3B 8B", {}).get(sname)
            if lib:
                rep["h2_memory"][sname] = {
                    "k": k, "ratio_vs_g8": mem_row["ratio_vs_g8"],
                    "library_total_b1x8192_GB": mem_row["total_b1x8192_GB"], "g8_total_b1x8192_GB": g8_gb,
                    "library_score": lib["score"],
                    "library_points_per_gb": points_per_gb(lib["score"], mem_row["total_b1x8192_GB"]),
                    "g8_score": eight["score"] if eight else None,
                    "g8_points_per_gb": points_per_gb(eight["score"], g8_gb) if eight and g8_gb else None}
    for t in rep["tests"]:
        if t["hyp"] == "H2-G" and t["set"] in rep["h2_memory"]:
            t["memory"] = rep["h2_memory"][t["set"]]

    # Replication table vs paper 3 Qwen3-4B (same split/router analysis JSON + per-item scores)
    qwen_root = Path(a.qwen_root)
    q_roots = [qwen_root / "partbtest"] if a.split == "test" else \
        [qwen_root / s for s in ("partb", "step6", "step4", "step3")]
    q_data = qwen_root.parent / "data"
    _qrep, q_arrays = analyse_family(qwen4b_family(), a.split, q_roots,
                                     data_root=q_data if q_data.exists() else ROOT / "data",
                                     router=a.router)
    rep["replication"] = build_replication(
        rep, g_arrays, q_arrays, qwen_root / f"analysis/partb_{a.split}_{a.router}.json",
        routes_cfg["routes"], PB.ROUTES["4B"])
    rep["seed_sds"] = {name: {s: v[s]["seed_sd"] for s in v} for name, v in rep["systems"].items()}

    out_path = Path(a.out) if a.out else ROOT / f"results/analysis/v1_{a.split}_{a.router}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=1))
    print(f"== V1 analysis: split={a.split} router={a.router}")
    for n, v in rep["systems"].items():
        print(f"  {n:22s} " + "  ".join(
            f"{s} {v[s]['score']:6.2f} (n={v[s]['seeds']}, sd={v[s]['seed_sd']:.2f})" if s in v
            else f"{s}   --  " for s in SETS))
    for t in rep["tests"]:
        print(f"  {t['hyp']:22s} {t['test']:34s} " + (
            f"{t['diff']:+6.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] {t['verdict']}" if "diff" in t else t["verdict"]))
    print("  HYPOTHESES:", rep["hypotheses"])
    if rep["missing"]:
        print("  missing:", sorted(set(rep["missing"]))[:40])
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
