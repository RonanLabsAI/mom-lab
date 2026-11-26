"""Smoke rules (scripts/addendum/smoke_check.py, card "Smoke")."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/addendum"))
spec = importlib.util.spec_from_file_location("add_smoke", ROOT / "scripts/addendum/smoke_check.py")
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)

OK = {"truncated": 0, "unparseable": 0, "schema_invalid": 0, "fenced": 0,
      "nulls": {f: {"gold": 5, "out": 5} for f in SC.NULLABLE}}
LOST = dict(OK, nulls=dict(OK["nulls"], wind_dir_deg={"gold": 5, "out": 0}))


def test_metar_pass_and_canary():
    j = {"zs": "0"}
    assert SC.metar_verdict(j, OK) == (0, None)
    for k in ("fenced", "schema_invalid", "unparseable"):
        assert SC.metar_verdict(j, dict(OK, **{k: 1}))[0] == 4
    assert SC.metar_verdict(j, dict(OK, truncated=3))[0] == 4
    assert SC.metar_verdict(j, dict(OK, truncated=2))[0] == 0


def test_lost_null_branch_stops_few_shot_but_not_zero_shot():
    assert SC.metar_verdict({"zs": "0"}, LOST)[0] == 4
    v, note = SC.metar_verdict({"zs": "1"}, LOST)
    assert v == 0 and "scored as errors" in note
    # the canary still stops a zero-shot arm
    assert SC.metar_verdict({"zs": "1"}, dict(LOST, fenced=1))[0] == 4


def test_sql_rules():
    assert SC.sql_verdict({"not_in_grammar": 0, "truncated": 2}) == 0
    assert SC.sql_verdict({"not_in_grammar": 0, "truncated": 3}) == 3
    assert SC.sql_verdict({"not_in_grammar": 1, "truncated": 0}) == 4


def test_samples_rules():
    g = {"a": "x", "b": "y"}
    same = [{"id": "a", "outputs": ["x"] * 5}, {"id": "b", "outputs": ["y"] * 5}]
    assert SC.samples_verdict(same, g)[0] == 4  # temperature not applied
    diff = [{"id": "a", "outputs": ["x"] * 5}, {"id": "b", "outputs": ["y", "z", "y", "y", "y"]}]
    assert SC.samples_verdict(diff, g)[0] == 0
    assert SC.samples_verdict([{"id": "a", "outputs": ["x"] * 4}], g)[0] == 4


def test_sql_summary_uses_grammar():
    xg = pytest.importorskip("xgrammar")
    g = xg.Grammar.from_ebnf('root ::= "SELECT 1"')
    rows = [{"id": "a", "output": "SELECT 1", "finish_reason": "stop"},
            {"id": "b", "output": "SELECT 2", "finish_reason": "stop"},
            {"id": "c", "output": "SELECT", "finish_reason": "length"}]
    items = {k: {"meta": {"db_id": "d"}} for k in "abc"}
    s = SC.sql_summary(rows, items, lambda db: g)
    assert s["not_in_grammar"] == 1 and s["truncated"] == 1


def test_rules_come_from_job_list(tmp_path):
    """A schema run is checked by its job entry, not by its name (Part G deviation 2)."""
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("block=B1 kind=gen run=oddname route=r served=s model=m root=data_gate_zs domains=aviation "
                    "benchmarks=metar schema=1 grammar=0 n=1 think=0 maxtok=4096 mml=32768 zs=0 smoke=data_gate_zs\n")
    d = tmp_path / "addB1-smoke" / "oddname" / "gen" / "aviation"
    d.mkdir(parents=True)
    (d / "metar.dev.jsonl").write_text(json.dumps({"id": "metar-dev-0000", "output": "```json\n{}\n```",
                                                   "finish_reason": "stop"}) + "\n")
    pytest.importorskip("jsonschema")
    assert SC.main(["--results-root", str(tmp_path), "--jobs", str(jobs)]) == 4
