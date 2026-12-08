"""Appendix tables for the paper (exploratory, no model output is generated): per-benchmark scores of the Table 1
systems and the router's confusion counts on the Part B test split (core, para, mixed) and the Part C fresh
paraphrase set (para2).

Reuses scripts/partb_analysis.py unchanged (imported): same arms, routes, frozen router (artifacts/router_e5lr.pkl),
seed averaging and composite. Before writing anything it checks that each recomputed composite equals the locked
value in results/analysis/partb_test_embed-lr.json / partc_embed-lr.json to 2 decimals, and stops otherwise.

Eval items (prompt text, for routing) are gitignored; --data-root points at a checkout that holds data/eval and
data_partc/eval (default: this repo).
usage: <venv>/bin/python -P scripts/paper/appendix_tables.py [--data-root DIR]
Writes results/analysis/appendix_tables.json.
"""
import argparse
import importlib.util
import json
import os
import pickle

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("pb", "scripts/partb_analysis.py")
pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)

TABLE1 = {"1.7B": ["base", "pooled", "distill", "lora", "replay"], "4B": ["base", "pooled", "distill", "lora", "8B"]}


def rows(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path)}


def texts(data_root, sname, bench, ids):
    if sname == "para2":
        path = f"{data_root}/data_partc/eval/para/{bench}/test.jsonl"
    elif sname in ("para", "mixed"):
        path = f"{data_root}/data/eval/{sname}/{bench}/test.jsonl"
    else:
        path = next(f"{data_root}/data/eval/{d}/{bench}/test.jsonl" for d in pb.D
                    if os.path.exists(f"{data_root}/data/eval/{d}/{bench}/test.jsonl"))
    r = rows(path)
    dom = pb.SETS["core"].get(bench) or pb.PARA.get(bench) or pb.MIX.get(bench)
    return ([next(m["content"] for m in r[i]["messages"] if m["role"] == "user") for i in ids],
            [r[i].get("meta", {}).get("source_domain", dom) for i in ids])


def load(run, sname):
    if sname == "para2":
        p = f"results/partc/{run}/scores.json"
        if not os.path.exists(p):
            return None
        sc = json.load(open(p))
        return sc["benchmarks"] if sc.get("split") == "test" else None
    return pb.load(run, "test", sname)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-root", default=ROOT)
    a = ap.parse_args()
    rt = pickle.load(open("artifacts/router_e5lr.pkl", "rb"))
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(rt["emb_model"], device="cpu", revision=rt["emb_revision"]); emb.max_seq_length = 512
    locked_b = json.load(open("results/analysis/partb_test_embed-lr.json"))
    locked_c = json.load(open("results/analysis/partc_embed-lr.json"))
    sets = {**pb.SETS, "para2": pb.PARA}
    out = {"note": "exploratory; per-benchmark test scores (0-100, seed means) of the Table 1 systems and router "
                   "confusion counts; composites reproduce the locked analysis to 2 decimals",
           "scores": {}, "router": {}, "false_positive": {}}
    route = {}
    for sname, bset in sets.items():
        for size, arms in TABLE1.items():
            allarms = pb.ARMS[size]
            ref = load(allarms["base"][0], sname)
            ids = {b: ref[b]["ids"] for b in bset}
            for b in bset:
                key = f"{sname}/{b}"
                t, truth = texts(a.data_root, sname, b, ids[b])
                if key not in route:
                    E = emb.encode(["query: " + x[:4000] for x in t], batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=False)
                    route[key] = list(rt["clf"].predict(E))
                    conf = {}
                    for p, q in zip(route[key], truth):
                        conf.setdefault(q, {}).setdefault(p, 0)
                        conf[q][p] += 1
                    out["router"][key] = {"n": len(t), "confusion": conf}
            cache = {}
            for arm in arms:
                names = allarms[arm]
                seeds = []
                for rn in names:
                    arrs = {}
                    for b in bset:
                        col = []
                        for i, dom in enumerate(route[f"{sname}/{b}"]):
                            if arm in pb.LIB_BASE:
                                r = rn.format(d=dom) if dom in pb.ROUTES[size] else allarms[pb.LIB_BASE[arm]][0]
                            else:
                                r = rn
                            sc = cache[r] if r in cache else cache.setdefault(r, load(r, sname))
                            assert sc is not None and sc[b]["ids"] == ids[b], (r, sname, b)
                            col.append(sc[b]["correct"][i])
                        arrs[b] = np.array(col, float) * (1 if b.startswith("flores") else 100)
                    seeds.append(arrs)
                arr = {b: np.mean([s[b] for s in seeds], axis=0) for b in bset}
                c = pb.comp(arr, bset)
                lk = (locked_c["systems"][f"{size} {arm}"]["para2"] if sname == "para2"
                      else locked_b["systems"][f"{size} {arm}"][sname]["score"])
                if round(c, 2) != round(lk, 2):
                    raise SystemExit(f"composite mismatch {size} {arm} {sname}: {c:.4f} vs locked {lk:.4f}")
                doms = {}
                for b, d in bset.items():
                    doms.setdefault(d, []).append(float(arr[b].mean()))
                out["scores"].setdefault(f"{size} {arm}", {})[sname] = {
                    "benchmarks": {b: float(arr[b].mean()) for b in bset},
                    "domains": {d: float(np.mean(v)) for d, v in doms.items()}, "composite": c, "seeds": len(seeds)}
    # false positives: items whose true domain has no adapter at that size but were routed to one
    for size, routes in pb.ROUTES.items():
        fp = {}
        for key, r in out["router"].items():
            other = {q: v for q, v in r["confusion"].items() if q not in routes}
            n = sum(sum(v.values()) for v in other.values())
            f = {"n_non_routed": n}
            for p in routes:
                f[f"to_{p}"] = sum(v.get(p, 0) for v in other.values())
            f["n_to_adapter"] = sum(f[f"to_{p}"] for p in routes)
            f["rate"] = f["n_to_adapter"] / n if n else 0.0
            fp[key] = f
        out["false_positive"][size] = fp
    # per-set summary: items of a domain without an adapter that reached an adapter (false positives), and items of
    # an adapter domain that reached their own adapter, another adapter, or the untouched base
    out["summary"] = {}
    for size, routes in pb.ROUTES.items():
        for sname in sets:
            s = {"n": 0, "other_n": 0, "other_to_adapter": 0, "adapter_n": 0, "adapter_own": 0, "adapter_other": 0,
                 "adapter_to_base": 0}
            for key, r in out["router"].items():
                if not key.startswith(sname + "/"):
                    continue
                for q, preds in r["confusion"].items():
                    n = sum(preds.values()); s["n"] += n
                    to_ad = sum(k for p, k in preds.items() if p in routes)
                    if q in routes:
                        s["adapter_n"] += n; s["adapter_own"] += preds.get(q, 0)
                        s["adapter_other"] += to_ad - preds.get(q, 0); s["adapter_to_base"] += n - to_ad
                    else:
                        s["other_n"] += n; s["other_to_adapter"] += to_ad
            s["other_to_adapter_pct"] = 100 * s["other_to_adapter"] / s["other_n"]
            s["adapter_own_pct"] = 100 * s["adapter_own"] / s["adapter_n"]
            out["summary"][f"{size} {sname}"] = s
    json.dump(out, open("results/analysis/appendix_tables.json", "w"), indent=1)
    for n, v in out["scores"].items():
        for s, x in v.items():
            print(f"{n:12s} {s:6s} comp {x['composite']:6.2f} " + " ".join(f"{b}={y:.1f}" for b, y in x["benchmarks"].items()))
    for size, fp in out["false_positive"].items():
        for key, f in fp.items():
            if f["n_non_routed"]:
                print(size, key, f)
    print("wrote results/analysis/appendix_tables.json")


if __name__ == "__main__":
    main()
