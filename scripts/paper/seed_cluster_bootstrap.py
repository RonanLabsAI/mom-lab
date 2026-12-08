"""Seed-and-cluster bootstrap for the headline locked tests (paper Task A2). EXPLORATORY: no locked verdict changes.

For every headline locked test (Part B H-tests on the test split, Part C para2 components and combined verdicts,
Part D-B Spider/BFCL, Part D-C C1-C4, Part D-F F1-F5 and the MedCalc sensitivity rows, gate G1-G3):
  1. Reproduce the locked point estimate and the locked CI with the locked paired item bootstrap (same per-item score
     files, same seed sets, same rng draw order as the frozen analysis scripts, which are imported, never run).
  2. Two-stage resample within each benchmark (never pooled across benchmarks): per resample, draw seed indices with
     replacement for every arm with K > 1 runs (a training seed for trained arms, a sampling seed for thinking arms;
     one draw per arm, shared by all benchmarks of that arm), then draw clusters with replacement within each
     benchmark and take every item of each drawn cluster. Benchmark score = mean over the drawn items of the
     drawn-seed mean; the locked composite weights (mean over domains of the mean over the domain's benchmarks) are
     then applied. 2,000 resamples, numpy default_rng(0) per family (a family = one prompt set of one part), 95%
     percentile CI. Paired: x and y share the cluster draws; their seed draws are independent (different models).
  3. Second row ("inflated"): the drawn-seed deviation from the all-seed mean is scaled by sqrt(K/(K-1)), so the seed
     variance of the bootstrap is inflated by K/(K-1) (1.5 for K = 3), correcting the 1/K bias of a K-point bootstrap.
Single-seed arms contribute no seed variance and are listed per test in "single_seed_arms".

Cluster keys (from stored item metadata): Spider (Part D-B SQL) meta.db_id; METAR station = first token of meta.raw;
MedCalc meta.calid (calculator); FLORES (core flores200, para flores_pp, para2 flores_pp) meta.sentence_id;
mixed-language sets meta.source_id (the es/de/zh translations of one source item); everything else the item.
BIRD (core, para, para2) is clustered by item, as the cluster list names Spider only; it has 11 databases, too few
clusters for a percentile bootstrap. This is recorded in the JSON.

Data: the eval JSONL files live in the main checkout (../mom-lab) for data/ and data_partd/; every file read is
checked against the sha256 in artifacts/*.sha256 and the check is recorded.
Router: libraries route with the frozen artifacts/router_e5lr.pkl. Its predictions are computed once (needs
sentence-transformers + scikit-learn, e.g. ../mom-lab/.venv) and cached in results/analysis/seed_cluster_routes.json:
  ../mom-lab/.venv/bin/python -P scripts/paper/seed_cluster_bootstrap.py --routes-only
  python3 -P scripts/paper/seed_cluster_bootstrap.py            -> results/analysis/seed_cluster.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
NB = 2000
NI = -2.0
MARGIN = 2.0
ROUTES_PATH = os.path.join(ROOT, "results/analysis/seed_cluster_routes.json")
OUT_PATH = os.path.join(ROOT, "results/analysis/seed_cluster.json")
LOCKED = {"partb": "results/analysis/partb_test_embed-lr.json", "partc": "results/analysis/partc_embed-lr.json",
          "partdB": "results/analysis/partd_b_embed-lr.json", "partdC": "results/analysis/partd_c.json",
          "partdF": "results/analysis/partd_f.json", "gate": "results/analysis/gate_metar_schema.json"}


def _mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- data files and hashes
def data_root(name):
    """Directory holding `name` (data, data_partd, ...): this checkout if present, else the main checkout."""
    for r in (ROOT, os.path.abspath(os.path.join(ROOT, "..", "mom-lab"))):
        if os.path.isdir(os.path.join(r, name)):
            return r
    raise SystemExit(f"cannot find {name}/ in {ROOT} or ../mom-lab")


_MANIFEST = None
HASH_LOG = {}


def manifest():
    """repo-relative path -> {sha256: manifest file} over every artifacts/*.sha256 (a fix manifest may supersede)."""
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "artifacts", "*.sha256"))):
            for line in open(f):
                p = line.split()
                if len(p) == 2:
                    _MANIFEST.setdefault(p[1], {})[p[0]] = os.path.basename(f)
    return _MANIFEST


def read_jsonl(rel):
    """Rows of a data file given by its repo-relative path; sha256-checked against the freeze manifests."""
    top = rel.split("/")[0]
    path = os.path.join(data_root(top), rel)
    raw = open(path, "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    want = manifest().get(rel)
    HASH_LOG[rel] = {"root": os.path.relpath(data_root(top), ROOT), "sha256": h[:16],
                     "manifest": want.get(h, "NO MATCH") if want else "not in any manifest"}
    if want and h not in want:
        raise SystemExit(f"{rel}: sha256 {h[:12]} matches no manifest entry {sorted(want)}")
    return [json.loads(l) for l in raw.decode().split("\n") if l.strip()]


def rows_by_id(rel):
    return {r["id"]: r for r in read_jsonl(rel)}


def user_text(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


# ---------------------------------------------------------------- cluster keys
PB_DIRS = {"gsm8k": "math", "math500": "math", "humaneval_plus": "code", "mbpp_plus": "code", "livecodebench": "code",
           "bird_dev": "sql", "bfcl": "tools", "flores200": "translate", "mmlu_pro": "general", "ifeval": "general"}


def partb_file(bench):
    if bench.endswith("_pp"):
        return f"data/eval/para/{bench}/test.jsonl"
    if bench.endswith("_ml"):
        return f"data/eval/mixed/{bench}/test.jsonl"
    return f"data/eval/{PB_DIRS[bench]}/{bench}/test.jsonl"


def cluster_key(bench, family):
    if family == "partdB" and bench == "bird_dev":
        return "db_id"
    if bench in ("metar",):
        return "station"
    if bench in ("medcalc",):
        return "calculator"
    if bench in ("flores200", "flores_pp"):
        return "sentence_id"
    if bench.endswith("_ml"):
        return "source_id"
    return "item"


def cluster_labels(bench, family, ids, rows):
    k = cluster_key(bench, family)
    if k == "item":
        return k, list(ids)
    if k == "station":
        return k, [rows[i]["meta"]["raw"].split()[0] for i in ids]
    if k == "calculator":
        return k, [rows[i]["meta"]["calid"] for i in ids]
    return k, [rows[i]["meta"][k] for i in ids]


# ---------------------------------------------------------------- verdicts
def verdict(kind, lo, hi, delta=MARGIN):
    if kind == "beats":
        return "PASS" if lo > 0 else "FAIL" if hi < 0 else "INCONCLUSIVE"
    if kind == "ni":
        return "PASS" if lo > -delta else "FAIL" if hi < -delta else "INCONCLUSIVE"
    if kind == "g3":
        return "schema ahead" if hi < 0 else "equivalent" if (lo > -delta and hi < delta) else "not equivalent"
    raise ValueError(kind)


def conj(vs):
    return "PASS" if all(v == "PASS" for v in vs) else "MISSING" if "MISSING" in vs else \
        "FAIL" if "FAIL" in vs else "INCONCLUSIVE"


def pct(bs):
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------------------------------------------------------------- the two-stage engine
class Family:
    """One prompt set of one part: benches with cluster labels, arms as per-seed per-item arrays, paired tests."""

    def __init__(self, name, bset, clusters):
        self.name, self.bset, self.arms, self.tests = name, bset, {}, []
        self.benches = list(bset)
        self.clu = {}
        for b in self.benches:
            key, labels = clusters[b]
            keys = sorted(set(labels), key=str)
            pos = {k: j for j, k in enumerate(keys)}
            self.clu[b] = (key, np.array([pos[l] for l in labels]), len(keys))

    def add_arm(self, name, per_seed):
        """per_seed: {bench: array (K, n)} of 0/100 (chrF for FLORES) per-item scores."""
        if name in self.arms:
            return
        K = next(iter(per_seed.values())).shape[0]
        sums, sizes = {}, {}
        for b in self.benches:
            _, lab, C = self.clu[b]
            S = per_seed[b]
            assert S.shape[0] == K
            sums[b] = np.stack([np.bincount(lab, weights=S[k], minlength=C) for k in range(K)])
            sizes[b] = np.bincount(lab, minlength=C).astype(float)
        self.arms[name] = {"K": K, "sums": sums, "sizes": sizes, "mean": {b: per_seed[b].mean(0) for b in self.benches}}

    def comp(self, means):
        ds = {}
        for b, d in self.bset.items():
            ds.setdefault(d, []).append(means[b])
        return float(np.mean([np.mean(v) for v in ds.values()]))

    def point(self, arm):
        return self.comp({b: float(self.arms[arm]["mean"][b].mean()) for b in self.benches})

    def run(self, nb=NB, seed=0):
        rng = np.random.default_rng(seed)
        used = sorted({t["x"] for t in self.tests} | {t["y"] for t in self.tests})
        c = {a: (np.sqrt(self.arms[a]["K"] / (self.arms[a]["K"] - 1)) if self.arms[a]["K"] > 1 else 0.0) for a in used}
        bs = {t["id"]: np.empty(nb) for t in self.tests}
        bsi = {t["id"]: np.empty(nb) for t in self.tests}
        for r in range(nb):
            sd = {a: rng.integers(0, self.arms[a]["K"], self.arms[a]["K"]) for a in used if self.arms[a]["K"] > 1}
            w = {b: np.bincount(rng.integers(0, self.clu[b][2], self.clu[b][2]), minlength=self.clu[b][2]).astype(float)
                 for b in self.benches}
            sc, sci = {}, {}
            for a in used:
                A = self.arms[a]
                m, mi = {}, {}
                for b in self.benches:
                    T = A["sums"][b]
                    tbar = T.mean(0)
                    tstar = T[sd[a]].mean(0) if a in sd else tbar
                    den = w[b] @ A["sizes"][b]
                    m[b] = (w[b] @ tstar) / den
                    mi[b] = (w[b] @ (tbar + c[a] * (tstar - tbar))) / den
                sc[a], sci[a] = self.comp(m), self.comp(mi)
            for t in self.tests:
                bs[t["id"]][r] = sc[t["x"]] - sc[t["y"]]
                bsi[t["id"]][r] = sci[t["x"]] - sci[t["y"]]
        out = {}
        for t in self.tests:
            lo, hi = pct(bs[t["id"]])
            loi, hii = pct(bsi[t["id"]])
            out[t["id"]] = {"seed_cluster": {"d": self.point(t["x"]) - self.point(t["y"]), "lo": lo, "hi": hi,
                                             "verdict": verdict(t["kind"], lo, hi)},
                            "inflated": {"lo": loi, "hi": hii, "verdict": verdict(t["kind"], loi, hii)}}
        return out

    def meta(self, t):
        keys = {b: self.clu[b][0] for b in self.benches}
        ncl = {b: self.clu[b][2] for b in self.benches}
        single = len(self.benches) == 1
        b0 = self.benches[0]
        return {"clusters": keys[b0] if single else keys, "n_clusters": ncl[b0] if single else ncl,
                "seeds": {t["x"]: self.arms[t["x"]]["K"], t["y"]: self.arms[t["y"]]["K"]},
                "single_seed_arms": [a for a in (t["x"], t["y"]) if self.arms[a]["K"] == 1]}


# ---------------------------------------------------------------- router predictions (cached)
def route_specs():
    """(cache key, data file, ids) for every item set a library is routed on."""
    pb = _mod("pb", "scripts/partb_analysis.py")
    specs = []
    for sname, bset in pb.SETS.items():
        ref = pb.load("base-qwen3-1.7b", "test", sname)
        for b in bset:
            specs.append((f"partb/{b}", partb_file(b), ref[b]["ids"]))
    pc = _mod("pc", "scripts/partc_analysis.py")
    ref = pc.load("base-qwen3-1.7b")
    for b in pc.BSET:
        specs.append((f"partc/{b}", f"data_partc/eval/para/{b}/test.jsonl", ref[b]["ids"]))
    pdb = _mod("pdb", "scripts/partd_b_analysis.py")
    for d, b in pdb.BENCH.items():
        specs.append((f"partdB/{d}", f"data_partd/eval/{d}/{b}/test.jsonl", pdb.load("base-qwen3-4b", b)["ids"]))
    return specs


def compute_routes():
    os.chdir(ROOT)
    rt = pickle.load(open("artifacts/router_e5lr.pkl", "rb"))
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(rt["emb_model"], device="cpu", revision=rt["emb_revision"])
    emb.max_seq_length = 512
    out = {"router_sha256": hashlib.sha256(open("artifacts/router_e5lr.pkl", "rb").read()).hexdigest(),
           "emb_model": rt["emb_model"], "emb_revision": rt["emb_revision"], "routes": {}}
    if os.path.exists(ROUTES_PATH):  # resume
        prev = json.load(open(ROUTES_PATH))
        if prev.get("router_sha256") == out["router_sha256"]:
            out["routes"] = prev["routes"]
    for key, rel, ids in route_specs():
        if key in out["routes"] and out["routes"][key]["ids"] == ids:
            continue
        rows = rows_by_id(rel)
        t = [user_text(rows[i]) for i in ids]
        E = emb.encode(["query: " + x[:4000] for x in t], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        out["routes"][key] = {"ids": ids, "pred": [str(p) for p in rt["clf"].predict(E)]}
        print(f"routed {key}: {len(ids)} items")
        json.dump(out, open(ROUTES_PATH, "w"))
    json.dump(out, open(ROUTES_PATH, "w"))
    print("wrote", ROUTES_PATH)


_ROUTES = None


def routes(key, ids):
    global _ROUTES
    if _ROUTES is None:
        if not os.path.exists(ROUTES_PATH):
            raise SystemExit(f"{ROUTES_PATH} missing: run with --routes-only under a Python with sentence-transformers")
        _ROUTES = json.load(open(ROUTES_PATH))
    r = _ROUTES["routes"][key]
    assert r["ids"] == ids, f"route cache ids differ for {key}"
    return r["pred"]


# ---------------------------------------------------------------- Part B (and Part C) per-seed arrays
def pb_seed_arrays(pb, load, names, lib_routes, fallback, bset, route, ids):
    """As partb_analysis.per_item, but keeps the per-seed arrays (seeds with any missing file are skipped, as there)."""
    seeds, cache = [], {}
    for rn in names:
        arrs = {}
        for b in bset:
            col = []
            for i, dom in enumerate(route[b]):
                r = rn.format(d=dom) if (lib_routes and dom in lib_routes) else (fallback if lib_routes else rn)
                if r not in cache:
                    cache[r] = load(r)
                sc = cache[r]
                if sc is None or sc[b]["ids"] != ids[b]:
                    arrs = None
                    break
                col.append(sc[b]["correct"][i])
            if arrs is None:
                break
            arrs[b] = np.array(col, float) * (1 if b.startswith("flores") else 100)
        if arrs is not None:
            seeds.append(arrs)
    if not seeds:
        return None
    return {b: np.stack([s[b] for s in seeds]) for b in bset}


def locked_item_ci(rng, ids, bset, tests, means, comp):
    """Locked paired item bootstrap, streaming the frozen draw order: per resample, one index vector per benchmark."""
    bs = {k: np.empty(NB) for k in tests}
    for r in range(NB):
        idx = {b: rng.integers(0, len(ids[b]), len(ids[b])) for b in bset}
        for k, (x, y) in tests.items():
            bs[k][r] = comp(means[x], bset, idx) - comp(means[y], bset, idx)
    return {k: pct(v) for k, v in bs.items()}


def part_b():
    pb = _mod("pb", "scripts/partb_analysis.py")
    locked = json.load(open(LOCKED["partb"]))
    lk = {(t["hyp"], t["test"]): t for t in locked["tests"]}
    rng = np.random.default_rng(0)  # the frozen script's single stream
    fams, rows_out = [], {}
    for size, arms in pb.ARMS.items():
        for sname, bset in pb.SETS.items():
            ref = pb.load(arms["base"][0], "test", sname)
            ids = {b: ref[b]["ids"] for b in bset}
            route = {b: routes(f"partb/{b}", ids[b]) for b in bset}
            T = [t for t in pb.tests(size) if t[4] == sname]
            need = sorted({t[2] for t in T} | {t[3] for t in T})
            per = {}
            for arm in need:
                names = arms[arm]
                if arm in pb.LIB_BASE:
                    per[arm] = pb_seed_arrays(pb, lambda r: pb.load(r, "test", sname), names, pb.ROUTES[size],
                                              arms[pb.LIB_BASE[arm]][0], bset, route, ids)
                else:
                    per[arm] = pb_seed_arrays(pb, lambda r: pb.load(r, "test", sname), names, None, None, bset, route, ids)
                n_locked = locked["systems"][f"{size} {arm}"][sname]["seeds"]
                assert per[arm][next(iter(bset))].shape[0] == n_locked, (size, arm, sname)
            means = {a: {b: per[a][b].mean(0) for b in bset} for a in need}
            tid = {f"partb:{h}:{lab}": (x, y) for h, lab, x, y, s, k in T}
            ci = locked_item_ci(rng, ids, bset, tid, means, pb.comp)
            rows = {}
            for b in bset:
                rows[b] = rows_by_id(partb_file(b))
            fam = Family(f"partb/{size}/{sname}", bset, {b: cluster_labels(b, "partb", ids[b], rows[b]) for b in bset})
            for a in need:
                fam.add_arm(a, per[a])
            for h, lab, x, y, s, k in T:
                L = lk[(h, lab)]
                t_id = f"partb:{h}:{lab}"
                d = pb.comp(means[x], bset) - pb.comp(means[y], bset)
                fam.tests.append({"id": t_id, "x": x, "y": y, "kind": k})
                rows_out[t_id] = {"part": "partb", "hyp": h, "test": lab, "set": sname, "kind": k, "x": f"{size} {x}",
                                  "y": f"{size} {y}",
                                  "locked": {"d": L["diff"], "lo": L["lo"], "hi": L["hi"], "verdict": L["verdict"]},
                                  "reproduced": {"d": d, "lo": ci[t_id][0], "hi": ci[t_id][1],
                                                 "verdict": verdict(k, *ci[t_id])}}
            fams.append(fam)
    return fams, rows_out


def part_c():
    pb = _mod("pb", "scripts/partb_analysis.py")
    pc = _mod("pc", "scripts/partc_analysis.py")
    locked = json.load(open(LOCKED["partc"]))
    lk = {(t["hyp"], t["test"]): t for t in locked["tests"]}
    BSET = pc.BSET
    rng = np.random.default_rng(0)
    fams, rows_out = [], {}
    rows = {b: rows_by_id(f"data_partc/eval/para/{b}/test.jsonl") for b in BSET}
    for size, arms in pc.ARMS.items():
        ref = pc.load(arms["base"][0])
        ids = {b: ref[b]["ids"] for b in BSET}
        route = {b: routes(f"partc/{b}", ids[b]) for b in BSET}
        comps = [(h, l.replace("[para]", "[para2]"), x, y, k) for h, l, x, y, s, k in pb.tests(size) if s == "para"]
        if size == "4B":
            comps += pc.SECONDARY
        need = sorted({c[2] for c in comps} | {c[3] for c in comps})
        per = {}
        for arm in need:
            if arm in pc.LIB_BASE:
                per[arm] = pb_seed_arrays(pb, pc.load, arms[arm], pb.ROUTES[size], arms[pc.LIB_BASE[arm]][0], BSET, route, ids)
            else:
                per[arm] = pb_seed_arrays(pb, pc.load, arms[arm], None, None, BSET, route, ids)
            assert per[arm][next(iter(BSET))].shape[0] == locked["systems"][f"{size} {arm}"]["seeds"], (size, arm)
        means = {a: {b: per[a][b].mean(0) for b in BSET} for a in need}
        tid = {f"partc:{h}:{lab}": (x, y) for h, lab, x, y, k in comps}
        ci = locked_item_ci(rng, ids, BSET, tid, means, pb.comp)
        fam = Family(f"partc/{size}/para2", BSET, {b: cluster_labels(b, "partc", ids[b], rows[b]) for b in BSET})
        for a in need:
            fam.add_arm(a, per[a])
        for h, lab, x, y, k in comps:
            L = lk[(h, lab)]
            t_id = f"partc:{h}:{lab}"
            fam.tests.append({"id": t_id, "x": x, "y": y, "kind": k})
            rows_out[t_id] = {"part": "partc", "hyp": h, "test": lab, "set": "para2", "kind": k, "x": f"{size} {x}",
                              "y": f"{size} {y}", "secondary": h.startswith("C-sec"),
                              "locked": {"d": L["diff"], "lo": L["lo"], "hi": L["hi"], "verdict": L["verdict"]},
                              "reproduced": {"d": pb.comp(means[x], BSET) - pb.comp(means[y], BSET), "lo": ci[t_id][0],
                                             "hi": ci[t_id][1], "verdict": verdict(k, *ci[t_id])}}
        fams.append(fam)
    return fams, rows_out


# ---------------------------------------------------------------- single-benchmark parts
def single_family(name, bench, family, ids, rows, tests, per, locked_ci, part, subset=None):
    """tests: [(t_id, hyp, x, y, kind, locked_row)]; per: arm -> (K, n); locked_ci: t_id -> (lo, hi)."""
    keep = np.ones(len(ids), bool) if subset is None else subset
    ids_k = [i for i, k in zip(ids, keep) if k]
    fam = Family(name, {bench: bench}, {bench: cluster_labels(bench, family, ids_k, rows)})
    out = {}
    for t_id, h, x, y, k, L in tests:
        for a in (x, y):
            fam.add_arm(a, {bench: per[a][:, keep]})
        fam.tests.append({"id": t_id, "x": x, "y": y, "kind": k})
        d = float(per[x][:, keep].mean(0).mean() - per[y][:, keep].mean(0).mean())
        out[t_id] = {"part": part, "hyp": h, "bench": bench, "kind": k, "x": x, "y": y,
                     "locked": {"d": L["diff"], "lo": L["lo"], "hi": L["hi"],
                                "verdict": L["verdict"] if k != "g3" else L["verdict"]},
                     "reproduced": {"d": d, "lo": locked_ci[t_id][0], "hi": locked_ci[t_id][1],
                                    "verdict": verdict(k, *locked_ci[t_id])}}
        if subset is not None:
            out[t_id]["subset"] = L.get("subset")
    return fam, out


def item_ci(X, Y, idx_list):
    bs = np.array([X[i].mean() - Y[i].mean() for i in idx_list])
    return pct(bs)


def part_db():
    pdb = _mod("pdb", "scripts/partd_b_analysis.py")
    locked = json.load(open(LOCKED["partdB"]))
    S3 = pdb.S3
    ids = {d: pdb.load("base-qwen3-4b", b)["ids"] for d, b in pdb.BENCH.items()}
    routed = {d: np.array([p == d for p in routes(f"partdB/{d}", ids[d])]) for d in pdb.BENCH}

    def single(runs, b, i):
        return np.stack([np.array(pdb.load(r, b)["correct"], float) * 100 for r in runs])

    def library(adapters, base, b, i, rt):
        bse = single([base], b, i)[0]
        return np.stack([np.where(rt, single([r], b, i)[0], bse) for r in adapters])

    def system(name, d):
        b = pdb.BENCH[d]
        lib = {"4B lib": ("pt4-lora16-{d}-lr2e-4", "base-qwen3-4b"), "FP8-4B lib": ("fp84-lora16-{d}-lr2e-4", "base-qwen3-4b-fp8"),
               "1.7B lib (LoRA)": ("pt17-lora16-{d}-lr2e-4", "base-qwen3-1.7b"),
               "1.7B replay specialist": ("pt17-replay-sql-r20-lr2e-5", "base-qwen3-1.7b")}
        if name in lib:
            stem, base = lib[name]
            return library([stem.format(d=d) + s for s in S3], base, b, ids[d], routed[d])
        if name in ("4B distill", "4B pooled"):
            stem = {"4B distill": "pt4-distill-lr2e-5", "4B pooled": "pt4-pooled-lr2e-5"}[name]
            return single([stem + s for s in S3], b, ids[d])
        return single([name], b, ids[d])

    rng = np.random.default_rng(0)
    idx = {d: [rng.integers(0, len(ids[d]), len(ids[d])) for _ in range(NB)] for d in pdb.BENCH}
    fams, out = [], {}
    for d, b in pdb.BENCH.items():
        rows = rows_by_id(f"data_partd/eval/{d}/{b}/test.jsonl")
        T = [t for t in locked["tests"] if t["set"] == d and t["verdict"] != "MISSING"]
        per = {}
        tests, ci = [], {}
        for t in T:
            for a in (t["x"], t["y"]):
                if a not in per:
                    per[a] = system(a, d)
            t_id = f"partdB:{t['hyp']}:{d}:{t['x']} vs {t['y']}"
            ci[t_id] = item_ci(per[t["x"]].mean(0), per[t["y"]].mean(0), idx[d])
            tests.append((t_id, t["hyp"], t["x"], t["y"], t["kind"], t))
        fam, o = single_family(f"partdB/{d}", b, "partdB", ids[d], rows, tests, per, ci, "partdB")
        for t_id in o:
            o[t_id]["set"] = d
            o[t_id]["secondary"] = o[t_id]["hyp"] in ("sec", "B6", "B7")
        fams.append(fam)
        out.update(o)
    return fams, out


def part_dc():
    pdc = _mod("pdc", "scripts/partd_c_analysis.py")
    locked = json.load(open(LOCKED["partdC"]))
    ref = pdc.load("base-qwen3-4b")
    ids = {b: ref[b]["ids"] for b in pdc.BENCH}
    per = {}
    for name, runs in pdc.SYS.items():
        per[name] = {b: np.stack([np.array(pdc.load(r)[b]["correct"], float) * 100 for r in runs]) for b in pdc.BENCH}
    rng = np.random.default_rng(0)
    idx = {b: [rng.integers(0, len(ids[b]), len(ids[b])) for _ in range(NB)] for b in pdc.BENCH}
    files = {"metar": "data_partd_c/eval/aviation/metar/test.jsonl", "medcalc": "data_partd_c/eval/medcalc/medcalc/test.jsonl",
             "preflight": "data_partd_c/eval/avknow/preflight/test.jsonl"}
    fams, out = [], {}
    for b in pdc.BENCH:
        T = [t for t in locked["tests"] if t["bench"] == b and t["kind"] != "desc"]
        if not T:
            continue
        rows = rows_by_id(files[b])
        tests, ci, pb_ = [], {}, {}
        for t in T:
            t_id = f"partdC:{t['hyp']}:{b}:{t['x']} vs {t['y']}"
            pb_[t["x"]], pb_[t["y"]] = per[t["x"]][b], per[t["y"]][b]
            ci[t_id] = item_ci(pb_[t["x"]].mean(0), pb_[t["y"]].mean(0), idx[b])
            tests.append((t_id, t["hyp"], t["x"], t["y"], t["kind"], t))
        fam, o = single_family(f"partdC/{b}", b, "partdC", ids[b], rows, tests, pb_, ci, "partdC")
        fams.append(fam)
        out.update(o)
    return fams, out


def part_df():
    pf = _mod("pf", "scripts/partd_f_analysis.py")
    locked = json.load(open(LOCKED["partdF"]))
    sc0 = json.load(open(f"{pf.RC}/base-qwen3-4b/scores.json"))["benchmarks"]
    ids = {b: sc0[b]["ids"] for b in pf.BENCH}
    per = {}
    for name, (root, runs, benches, sampled) in pf.SYS.items():
        cols = {b: [] for b in benches}
        got = []
        for r in runs:
            s = pf.load(root, r, benches, ids)
            if s is None:
                if sampled and r != runs[0]:
                    continue
                got = None
                break
            got.append(r)
            for b in benches:
                cols[b].append(np.array(s[b]["correct"], float) * 100)
        if got:
            assert got == locked["seeds_used"][name], name
            per[name] = {b: np.stack(cols[b]) for b in benches}
    rng = np.random.default_rng(0)
    idx = {b: [rng.integers(0, len(ids[b]), len(ids[b])) for _ in range(NB)] for b in pf.BENCH}
    ov = set(json.load(open("data_partd_f/build.json"))["overlap"]["test"]["any_exemplar"])
    keep = np.array([i not in ov for i in ids["medcalc"]])
    rng2 = np.random.default_rng(0)
    nk = int(keep.sum())
    idx_k = [rng2.integers(0, nk, nk) for _ in range(NB)]
    files = {"metar": "data_partd_c/eval/aviation/metar/test.jsonl", "medcalc": "data_partd_c/eval/medcalc/medcalc/test.jsonl"}
    fams, out = [], {}
    for b in ("metar", "medcalc"):
        rows = rows_by_id(files[b])
        for sens in (False, True):
            T = [t for t in locked["tests"] if t["bench"] == b and t["kind"] == "beats" and ("-sens" in t["hyp"]) == sens]
            if not T:
                continue
            tests, ci, pb_ = [], {}, {}
            for t in T:
                t_id = f"partdF:{t['hyp']}:{b}:{t['x']} vs {t['y']}"
                X, Y = per[t["x"]][b], per[t["y"]][b]
                pb_[t["x"]], pb_[t["y"]] = X, Y
                ci[t_id] = item_ci(X[:, keep].mean(0), Y[:, keep].mean(0), idx_k) if sens else \
                    item_ci(X.mean(0), Y.mean(0), idx[b])
                tests.append((t_id, t["hyp"], t["x"], t["y"], "beats", t))
            fam, o = single_family(f"partdF/{b}{'-sens' if sens else ''}", b, "partdF", ids[b], rows, tests, pb_, ci,
                                   "partdF", subset=keep if sens else None)
            fams.append(fam)
            out.update(o)
    return fams, out


def gate():
    ga = _mod("gate_analysis", "scripts/gate/gate_analysis.py")
    locked = json.load(open(LOCKED["gate"]))
    data = os.path.join(ROOT, "data_partd_c/eval/aviation/metar/test.jsonl")
    res = ga.analyse(os.path.join(ROOT, "results"), os.path.join(ROOT, "results"), data, require_gens=False)
    ids = json.load(open("results/partdC/base-qwen3-8b/scores.json"))["benchmarks"]["metar"]["ids"]
    rows = rows_by_id("data_partd_c/eval/aviation/metar/test.jsonl")
    S = ga.systems(os.path.join(ROOT, "results"), os.path.join(ROOT, "results"))
    rep = {t["hyp"]: t for t in res["tests"]}
    per, tests, ci = {}, [], {}
    for h in ("G1", "G2", "G3"):
        L = next(t for t in locked["tests"] if t["hyp"] == h)
        for a in (L["x"], L["y"]):
            per[a] = np.stack([np.array(ga.load_metar(r, st, run, ids)["correct"], float) * 100 for r, st, run in S[a]])
        t_id = f"gate:{h}"
        ci[t_id] = (rep[h]["lo"], rep[h]["hi"])
        tests.append((t_id, h, L["x"], L["y"], "g3" if h == "G3" else "beats", L))
    fam, o = single_family("gate/metar", "metar", "gate", ids, rows, tests, per, ci, "gate")
    for t_id in o:
        o[t_id]["reproduced"]["d"] = rep[o[t_id]["hyp"]]["diff"]
        o[t_id]["reproduced"]["verdict_frozen_code"] = rep[o[t_id]["hyp"]]["verdict"]
    o["_headline_reproduced"] = res["headline"]  # require_gens=False: gate outputs (gen/) are not in this checkout
    return [fam], o, res


# ---------------------------------------------------------------- composite verdicts
def hypotheses(rows, field):
    """Part B hypotheses, Part C combined (Part B non-para + para2 components), gate headline, under `field`."""
    pbv, comb = {}, {}
    for r in rows.values():
        if r["part"] == "partb":
            pbv.setdefault(r["hyp"], []).append(r[field]["verdict"])
            if "[para]" not in r["test"]:
                comb.setdefault(r["hyp"], []).append(r[field]["verdict"])
    for r in rows.values():
        if r["part"] == "partc" and not r["hyp"].startswith("C-sec"):
            comb.setdefault(r["hyp"], []).append(r[field]["verdict"])
    g = {r["hyp"]: r for r in rows.values() if r["part"] == "gate"}
    lo3 = g["G3"][field]["lo"]
    if g["G3"][field]["verdict"] in ("schema ahead", "equivalent"):
        head = "Rewritten"
    elif g["G1"][field]["verdict"] == "PASS" and g["G2"][field]["verdict"] == "PASS" and lo3 > MARGIN:
        head = "Stands"
    else:
        head = "Narrowed"
    return {"partb_hypotheses": {h: conj(v) for h, v in pbv.items()},
            "partc_combined": {h: conj(v) for h, v in comb.items()}, "gate_headline": head}


def analyse():
    os.chdir(ROOT)
    fams, rows = [], {}
    for fn in (part_b, part_c, part_db, part_dc, part_df):
        f, r = fn()
        fams += f
        rows.update(r)
    f, r, gres = gate()
    head_rep = r.pop("_headline_reproduced")
    fams += f
    rows.update(r)
    for fam in fams:
        res = fam.run()
        for t in fam.tests:
            rows[t["id"]].update(res[t["id"]])
            rows[t["id"]].update(fam.meta(t))
            rows[t["id"]]["family"] = fam.name
    # locked composite verdicts as stored, for the reproduction check
    pbl = json.load(open(LOCKED["partb"]))
    pcl = json.load(open(LOCKED["partc"]))
    gl = json.load(open(LOCKED["gate"]))
    comp = {"locked": {"partb_hypotheses": pbl["hypotheses"], "partc_combined": pcl["combined"],
                       "gate_headline": gl["headline"]},
            "reproduced": hypotheses(rows, "reproduced"), "seed_cluster": hypotheses(rows, "seed_cluster"),
            "inflated": hypotheses({k: {**v, "inflated": {**v["inflated"], "d": v["seed_cluster"]["d"]}}
                                    for k, v in rows.items()}, "inflated")}
    comp["reproduced"]["gate_headline_frozen_code"] = head_rep
    comp["reproduced"]["gate_void_reasons_frozen_code"] = gres["void_reasons"]
    changed = {"seed_cluster": sorted(k for k, v in rows.items() if v["seed_cluster"]["verdict"] != v["locked"]["verdict"]),
               "inflated": sorted(k for k, v in rows.items() if v["inflated"]["verdict"] != v["locked"]["verdict"])}
    for f in ("seed_cluster", "inflated"):
        changed[f + "_composites"] = {grp: {h: [comp["locked"][grp][h], v] for h, v in comp[f][grp].items()
                                            if comp["locked"][grp].get(h) != v}
                                      for grp in ("partb_hypotheses", "partc_combined")}
        changed[f + "_composites"]["gate_headline"] = [comp["locked"]["gate_headline"], comp[f]["gate_headline"]]
    out = {"label": "EXPLORATORY sensitivity analysis (paper Task A2); locked verdicts are unchanged by it",
           "rules": {"resamples": NB, "rng": "numpy default_rng(0), one stream per family", "ci": "95% percentile",
                     "stage1": "seed indices with replacement per arm with K>1 runs (shared across that arm's benchmarks)",
                     "stage2": "clusters with replacement within each benchmark; every item of a drawn cluster",
                     "composite": "locked weights: mean over domains of the mean over the domain's benchmarks",
                     "inflated": "drawn-seed deviation scaled by sqrt(K/(K-1)): seed variance x K/(K-1)",
                     "verdicts": "beats PASS lo>0, FAIL hi<0; NI PASS lo>-2, FAIL hi<-2; G3 TOST margin 2; "
                                 "else INCONCLUSIVE / not equivalent"},
           "cluster_notes": {
               "Spider (partdB bird_dev)": "meta.db_id",
               "METAR": "station = first token of meta.raw",
               "MedCalc": "meta.calid (calculator id)",
               "FLORES (flores200, flores_pp)": "meta.sentence_id (one source sentence across its translation directions)",
               "mixed (*_ml)": "meta.source_id (the es/de/zh translations of one source item)",
               "BIRD (bird_dev core, bird_pp)": "item: the cluster list names Spider only; BIRD has 11 databases",
               "everything else": "item (no grouping key in the stored metadata; fallback)"},
           "data_files": HASH_LOG, "router_cache": os.path.relpath(ROUTES_PATH, ROOT),
           "tests": rows, "composites": comp, "changed_vs_locked": changed}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes-only", action="store_true")
    ap.add_argument("--out", default=OUT_PATH)
    a = ap.parse_args(argv)
    if a.routes_only:
        compute_routes()
        return
    out = analyse()
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{'test':70s} {'locked':>24s} {'seed-cluster':>24s} {'inflated':>18s}")
    for k, r in out["tests"].items():
        L, S, I = r["locked"], r["seed_cluster"], r["inflated"]
        print(f"{k[:70]:70s} {L['d']:+6.2f} [{L['lo']:+6.2f},{L['hi']:+6.2f}] {L['verdict'][:4]}  "
              f"[{S['lo']:+6.2f},{S['hi']:+6.2f}] {S['verdict'][:4]}  [{I['lo']:+6.2f},{I['hi']:+6.2f}] {I['verdict'][:4]}")
    print("changed:", json.dumps(out["changed_vs_locked"], indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
