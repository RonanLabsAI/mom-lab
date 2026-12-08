"""Non-inferiority margin sensitivity (paper Task A4). EXPLORATORY: the locked margin is 2.0 and no locked verdict changes.

For every locked non-inferiority test (stored CI from the locked analysis JSON, primary router embed-lr), recompute
the verdict at delta in {0.5, 1.0, 2.0, 3.0} with the preregistered rule (content/PART_B_PREREG.md, PART_D_PREREG.md:
"non-inferior" PASS if CI low > -delta; FAIL if CI high < -delta; else INCONCLUSIVE). "Beats" components (bar 0) do
not depend on delta and keep their stored verdicts. Composite verdicts are propagated with the locked conjunction
rules: Part B hypotheses (PASS only if every component passes; FAIL if any fails; else INCONCLUSIVE), Part C combined
(Part B non-paraphrase components + Part C para2 components, same rule), and the gate (G3 two one-sided tests with
margin delta: "schema ahead" if CI high < 0, "equivalent" if CI low > -delta and CI high < delta, else "not
equivalent"; headline "Rewritten" if G3 is schema ahead or equivalent, "Stands" if G1 PASS, G2 PASS and CI low of
d > delta, else "Narrowed").
Part D A1/A2/D2 and the D-B/D-C NI tests have no locked conjunction (PART_D_PREREG.md: "Each test is reported on its
own"); they are reported per test. A1 and A2 all-sets summaries use the Part B rule and are marked as not locked.

usage: python3 -P scripts/paper/margin_sensitivity.py     -> results/analysis/margin_sensitivity.json
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DELTAS = [0.5, 1.0, 2.0, 3.0]
LOCKED_DELTA = 2.0
OUT = os.path.join(ROOT, "results/analysis/margin_sensitivity.json")
SRC = {"partb": "results/analysis/partb_test_embed-lr.json", "partc": "results/analysis/partc_embed-lr.json",
       "partd": "results/analysis/partd_embed-lr.json", "partdB": "results/analysis/partd_b_embed-lr.json",
       "partdC": "results/analysis/partd_c.json", "gate": "results/analysis/gate_metar_schema.json"}


def ni_verdict(lo, hi, delta):
    return "PASS" if lo > -delta else "FAIL" if hi < -delta else "INCONCLUSIVE"


def conj(vs):
    return "PASS" if all(v == "PASS" for v in vs) else "MISSING" if "MISSING" in vs else \
        "FAIL" if "FAIL" in vs else "INCONCLUSIVE"


def g3_verdict(lo, hi, delta):
    return "schema ahead" if hi < 0 else "equivalent" if (lo > -delta and hi < delta) else "not equivalent"


def load(k):
    return json.load(open(os.path.join(ROOT, SRC[k])))


def is_ni(t):
    return t.get("kind") == "ni" or t.get("bar") == -2.0


def analyse():
    L = {k: load(k) for k in SRC}
    tests = {}  # id -> row

    def add(part, t, label, hyp):
        row = {"part": part, "hyp": hyp, "test": label, "source": SRC[part], "locked_verdict": t["verdict"]}
        if t["verdict"] == "MISSING":
            row["ni"] = is_ni(t)
            row["by_delta"] = {str(d): "MISSING" for d in DELTAS}
        else:
            row.update({"d": t["diff"], "lo": t["lo"], "hi": t["hi"], "ni": is_ni(t)})
            row["by_delta"] = {str(d): (ni_verdict(t["lo"], t["hi"], d) if is_ni(t) else t["verdict"]) for d in DELTAS}
        tests[f"{part}:{hyp}:{label}"] = row

    for t in L["partb"]["tests"]:
        add("partb", t, t["test"], t["hyp"])
    for t in L["partc"]["tests"]:
        add("partc", t, t["test"], t["hyp"])
    for t in L["partd"]["tests"]:
        if is_ni(t):
            add("partd", t, t["test"], t["hyp"])
    for t in L["partdB"]["tests"]:
        if is_ni(t):
            add("partdB", t, f"{t['set']}: {t['x']} >= {t['y']} - delta", t["hyp"])
    for t in L["partdC"]["tests"]:
        if is_ni(t):
            add("partdC", t, f"{t['bench']}: {t['x']} >= {t['y']} - delta", t["hyp"])

    by = {}
    for d in DELTAS:
        ds = str(d)
        pbh, comb = {}, {}
        for r in tests.values():
            if r["part"] == "partb":
                pbh.setdefault(r["hyp"], []).append(r["by_delta"][ds])
                if "[para]" not in r["test"]:
                    comb.setdefault(r["hyp"], []).append(r["by_delta"][ds])
        for r in tests.values():
            if r["part"] == "partc" and not r["hyp"].startswith("C-sec"):
                comb.setdefault(r["hyp"], []).append(r["by_delta"][ds])
        g = {t["hyp"]: t for t in L["gate"]["tests"] if t["hyp"] in ("G1", "G2", "G3")}
        g3 = g3_verdict(g["G3"]["lo"], g["G3"]["hi"], d)
        if g3 in ("schema ahead", "equivalent"):
            head = "Rewritten"
        elif g["G1"]["verdict"] == "PASS" and g["G2"]["verdict"] == "PASS" and g["G3"]["lo"] > d:
            head = "Stands"
        else:
            head = "Narrowed"
        unl = {}
        for h in ("A1", "A2"):
            unl[f"{h} (all sets; NOT a locked conjunction)"] = conj(
                [r["by_delta"][ds] for r in tests.values() if r["part"] == "partd" and r["hyp"] == h])
        by[ds] = {"partb_hypotheses": {h: conj(v) for h, v in pbh.items()},
                  "partc_combined": {h: conj(v) for h, v in comb.items()},
                  "gate": {"G3": g3, "G3_lo": g["G3"]["lo"], "G3_hi": g["G3"]["hi"], "headline": head},
                  "partd_unlocked_summaries": unl}
    locked = {"partb_hypotheses": L["partb"]["hypotheses"], "partc_combined": L["partc"]["combined"],
              "gate": {"G3": next(t for t in L["gate"]["tests"] if t["hyp"] == "G3")["verdict"],
                       "headline": L["gate"]["headline"]}}
    changes = {}
    for d in DELTAS:
        ds = str(d)
        if d == LOCKED_DELTA:
            continue
        changes[ds] = {
            "tests": {k: [r["locked_verdict"], r["by_delta"][ds]] for k, r in tests.items()
                      if r["ni"] and r["by_delta"][ds] != r["locked_verdict"]},
            "partb_hypotheses": {h: [locked["partb_hypotheses"][h], v] for h, v in by[ds]["partb_hypotheses"].items()
                                 if v != locked["partb_hypotheses"][h]},
            "partc_combined": {h: [locked["partc_combined"][h], v] for h, v in by[ds]["partc_combined"].items()
                               if v != locked["partc_combined"][h]},
            "gate": {k: [locked["gate"][k], by[ds]["gate"][k]] for k in ("G3", "headline")
                     if by[ds]["gate"][k] != locked["gate"][k]}}
    return {"label": "EXPLORATORY margin sensitivity (paper Task A4); the locked margin is 2.0 and locked verdicts stand",
            "rule": {"ni": "PASS iff CI low > -delta; FAIL iff CI high < -delta; else INCONCLUSIVE (as the preregs, "
                           "with -2.0 replaced by -delta)",
                     "beats": "unchanged (bar 0 does not depend on delta)",
                     "g3": "TOST with margin delta; headline Stands needs G1 PASS, G2 PASS and G3 CI low > delta",
                     "conjunction": "PASS only if every component passes; MISSING if any missing; FAIL if any fails; "
                                    "else INCONCLUSIVE",
                     "prereg_difference": "none: the preregistered NI rule is the task's rule at delta = 2.0"},
            "deltas": DELTAS, "locked_delta": LOCKED_DELTA, "sources": SRC,
            "n_ni_tests": sum(1 for r in tests.values() if r["ni"] and r["locked_verdict"] != "MISSING"),
            "tests": tests, "composites": by, "locked_composites": locked, "changes_vs_locked": changes}


def main():
    out = analyse()
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"{'NI test':62s} " + " ".join(f"{d:>5}" for d in DELTAS))
    for k, r in out["tests"].items():
        if r["ni"]:
            print(f"{k[:62]:62s} " + " ".join(f"{r['by_delta'][str(d)][:4]:>5}" for d in DELTAS))
    for d in DELTAS:
        c = out["composites"][str(d)]
        print(f"delta {d}: B {c['partb_hypotheses']}\n           C {c['partc_combined']}\n           gate {c['gate']}")
    print("changes:", json.dumps(out["changes_vs_locked"], indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
