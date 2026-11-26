"""Addendum smoke check (preregs/2026-11-26-addendum-baselines.md, "Smoke"; dev split, first 30 items per job).

Rules are chosen from the job list (configs/addendum/addendum_jobs.txt), never from run-name parsing (Part G
deviation 2 was a run-name bug). No scores are computed.
  METAR schema arms (B1, B4; schema=1), the gate's rules:
    exit 4  canary: a non-truncated output that is unparseable, fails schema v1, or holds a ``` fence;
            or more than 2 of 30 truncated (stop and investigate; no automatic change);
            or a nullable field null in >= 3 of the 30 gold items but never null in the output (lost null branch),
            EXCEPT for zero-shot arms (zs=1): there the finding is recorded and the outputs are scored as errors
            (Part G deviation 2: the grammar keeps the null branch; zero-shot models write 0 for calm wind).
  SQL grammar arms (B2; grammar=1):
    exit 4  canary: a non-truncated output that the item's grammar does not accept (grammar not applied).
    exit 3  more than 2 of 30 truncated: the pre-registered fallback (strict-whitespace grammars) is set by the
            launcher; deviation entry and ADDENDUM_FREEZE_fix1.sha256 before the smoke is rerun.
  Exec-guided samples (n=5):
    exit 4  a record without exactly 5 outputs, or all 5 samples identical to the greedy output on all 30 items
            (temperature/seed not applied).
  Thinking arms (think=1): mean output tokens under 300 -> "token counts unreliable" (reported, not a stop).
  B6 (Amendment 2): exit 4 if more than 2 of 30 outputs are empty; two-stage arms exit 4 if any stage-2 prompt exceeds
            the item prompt by less than max(20, half the stage-1 completion) tokens (the reasoning did not reach it).
  exit 0  pass.
usage: <python with xgrammar 0.2.7 + jsonschema> -P scripts/addendum/smoke_check.py [--results-root results]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/addendum"))
import jobs as J  # noqa: E402

NULLABLE = ["wind_dir_deg", "wind_gust_kt", "ceiling_ft", "dewpoint_c"]


def read_gen(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def metar_summary(rows, validator, gold):
    from harness_d.score import metar as M
    s = {"n": len(rows), "truncated": 0, "unparseable": 0, "schema_invalid": 0, "fenced": 0,
         "mean_out_tokens": round(sum(r.get("n_out_tokens") or 0 for r in rows) / max(1, len(rows)), 1),
         "nulls": {f: {"gold": 0, "out": 0} for f in NULLABLE}}
    for r in rows:
        out = r.get("output") or ""
        if r.get("finish_reason") == "length":
            s["truncated"] += 1
            continue
        s["fenced"] += "```" in out.split("</think>")[-1]
        obj = M.parse_output(out)
        if obj is None:
            s["unparseable"] += 1
            continue
        if not validator.is_valid(obj):
            s["schema_invalid"] += 1
        g = gold.get(r["id"])
        for f in NULLABLE:
            s["nulls"][f]["out"] += obj.get(f, 0) is None
            s["nulls"][f]["gold"] += g is not None and g[f] is None
    return s


def metar_verdict(j, s):
    if s["unparseable"] or s["schema_invalid"] or s["fenced"] or s["truncated"] > 2:
        return 4, None
    lost = [f for f, v in s["nulls"].items() if v["gold"] >= 3 and v["out"] == 0]
    if lost:
        if J.is_on(j, "zs"):
            return 0, f"lost null branch {lost}: zero-shot arm, scored as errors (card B1/B4 smoke)"
        return 4, None
    return 0, None


def sql_summary(rows, items, grammar_for):
    from xgrammar.testing import _is_grammar_accept_string as accepts
    s = {"n": len(rows), "truncated": 0, "not_in_grammar": 0,
         "mean_out_tokens": round(sum(r.get("n_out_tokens") or 0 for r in rows) / max(1, len(rows)), 1)}
    for r in rows:
        if r.get("finish_reason") == "length":
            s["truncated"] += 1
            continue
        if not accepts(grammar_for(items[r["id"]]["meta"]["db_id"]), r.get("output") or ""):
            s["not_in_grammar"] += 1
    return s


def sql_verdict(s):
    if s["not_in_grammar"]:
        return 4
    if s["truncated"] > 2:
        return 3
    return 0


def samples_verdict(rows, greedy):
    if any(len(r.get("outputs") or []) != 5 for r in rows):
        return 4, {"bad_n": True}
    same = sum(1 for r in rows if r["id"] in greedy and all(o == greedy[r["id"]] for o in r["outputs"]))
    st = {"n": len(rows), "all_samples_equal_greedy": same}
    return (4 if rows and same == len(rows) else 0), st


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    res_root = Path(argv[argv.index("--results-root") + 1]) if "--results-root" in argv else ROOT / "results"
    jobs_path = Path(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else ROOT / "configs/addendum/addendum_jobs.txt"
    lane = argv[argv.index("--lane") + 1] if "--lane" in argv else None  # B6: lane=L / lane=R lines only
    main_ = Path(os.environ.get("MOM_MAIN", str(ROOT.parent / "mom-lab")))
    worst, n_checked = 0, 0
    validator = gold_metar = None
    grammars = {}
    suffix = ".strict.ebnf" if (ROOT / "configs/addendum/sql_strict_ws").exists() else ".ebnf"

    def grammar_for(db):
        import xgrammar as xg
        if db not in grammars:
            grammars[db] = xg.Grammar.from_ebnf((ROOT / f"configs/addendum/sql_grammar/{db}{suffix}").read_text())
        return grammars[db]

    for j in J.read_jobs(jobs_path):
        if lane and j.get("lane") != lane:
            continue
        if j.get("smoke", "none") == "none" or j["kind"] != "gen":
            continue
        d = res_root / J.step(j, smoke=True) / j["run"] / "gen"
        paths = sorted(glob.glob(f"{d}/*/*.dev.jsonl"))
        if not paths:
            print(j["run"], "no smoke outputs found -> 4")
            worst = 4
            continue
        rows = read_gen(paths)
        n_checked += 1
        v, note, s = 0, None, {"n": len(rows)}
        if J.is_on(j, "schema"):
            import jsonschema
            if validator is None:
                validator = jsonschema.Draft202012Validator(json.loads((ROOT / "configs/gate/metar_schema.json").read_text()))
                gp = ROOT / "data_partd_c/eval/aviation/metar/dev.jsonl"
                gold_metar = {json.loads(l)["id"]: json.loads(l)["reference"] for l in open(gp) if l.strip()}
            s = metar_summary(rows, validator, gold_metar)
            v, note = metar_verdict(j, s)
        elif J.is_on(j, "grammar"):
            dp = J.data_root(j, ROOT, main_, smoke=True) / "eval/sql/bird_dev/dev.jsonl"
            items = {json.loads(l)["id"]: json.loads(l) for l in open(dp) if l.strip()}
            s = sql_summary(rows, items, grammar_for)
            v = sql_verdict(s)
        elif int(j.get("n", "1")) > 1:
            gname = j.get("greedy") or j["run"].replace("samples", "greedy")
            gp = sorted(glob.glob(f"{res_root / J.step(j, smoke=True) / gname / 'gen'}/*/*.dev.jsonl"))
            greedy = {r["id"]: r["output"] for r in read_gen(gp)}
            v, s = samples_verdict(rows, greedy)
        if j["block"] == "B6":
            s["empty_output"] = sum(1 for r in rows if not r.get("output"))
            if J.is_on(j, "twostage"):
                ok2 = [r for r in rows if r.get("stage2_prompt_tokens") is not None]
                # the adapter must see the stage-1 reasoning: its prompt grows by the reasoning, i.e. by at least half of
                # the stage-1 completion (which also holds stage 1's own answer, not passed on) and at least 20 tokens
                # (Amendment 2a correction: the first rule required the whole completion and failed every item)
                short = [r["id"] for r in ok2 if r["stage2_prompt_tokens"] - r["stage1_prompt_tokens"]
                         < max(20, 0.5 * (r["stage1_out_tokens"] or 0))]
                s.update(stage2_n=len(ok2), reasoning_not_passed=len(short),
                         stage1_mean_out=round(sum(r["stage1_out_tokens"] or 0 for r in rows) / max(1, len(rows)), 1),
                         stage2_mean_out=round(sum(r.get("stage2_out_tokens") or 0 for r in ok2) / max(1, len(ok2)), 1))
                if short or not ok2:
                    v = 4
                    note = "stage-1 reasoning did not reach the adapter (B6 two-stage canary)"
            else:
                s["no_think_block"] = sum(1 for r in rows if r.get("think_block") is False)
            if s["empty_output"] > 2:
                v = 4
                note = (note + "; " if note else "") + "more than 2 of 30 outputs empty (B6 canary)"
        if J.is_on(j, "think"):
            mt = sum(r.get("n_out_tokens") or 0 for r in rows) / max(1, len(rows))
            s["mean_out_tokens"] = round(mt, 1)
            if mt < 300:
                note = (note + "; " if note else "") + "thinking token counts unreliable (mean < 300)"
        print(j["run"], json.dumps(s), "->", v, f"({note})" if note else "")
        worst = 4 if 4 in (worst, v) else max(worst, v)
    if not n_checked:
        print("no smoke outputs found")
        return 1
    print("SMOKE:", {0: "PASS", 3: "RAISE (strict-whitespace SQL grammars)", 4: "CANARY FAILED (stop)"}[worst])
    return worst


if __name__ == "__main__":
    sys.exit(main())
