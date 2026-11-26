"""B2 exec-guided selector and majority vote (scripts/addendum/execguided.py, card "B2 exec-guided selector")."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("execguided", ROOT / "scripts/addendum/execguided.py")
EG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EG)

OK = lambda *rows: (True, frozenset(rows))  # noqa: E731
ERR = (False, None)


def test_greedy_kept_when_it_executes():
    assert EG.select([OK((1,)), OK((2,)), OK((2,)), OK((2,)), OK((2,)), OK((2,))]) == (0, "greedy")


def test_greedy_kept_even_with_empty_result():
    assert EG.select([OK(), OK((2,)), OK((2,)), ERR, ERR, ERR]) == (0, "greedy")


def test_majority_vote_when_greedy_fails():
    # samples 1, 3 give {a}; samples 2, 4, 5 give {b}: {b} wins, earliest member is 2
    r = [ERR, OK(("a",)), OK(("b",)), OK(("a",)), OK(("b",)), OK(("b",))]
    assert EG.select(r) == (2, "vote")


def test_tie_goes_to_group_with_earliest_member():
    r = [ERR, ERR, OK(("b",)), OK(("a",)), OK(("a",)), OK(("b",))]
    assert EG.select(r) == (2, "vote")  # {b} = [2, 5], {a} = [3, 4]: tie, {b} starts first


def test_failed_samples_do_not_vote():
    r = [ERR, ERR, ERR, ERR, ERR, OK(("z",))]
    assert EG.select(r) == (5, "vote")


def test_no_candidate_executes_keeps_greedy():
    assert EG.select([ERR] * 6) == (0, "none")


def test_result_sets_compare_like_the_scorer():
    # order and duplicates ignored (harness_d/score/sql.py set comparison)
    assert EG.result_key([(1,), (2,), (2,)]) == EG.result_key([(2,), (1,)])
    r = [ERR, (True, EG.result_key([(1,), (2,)])), (True, EG.result_key([(2,), (1,), (1,)])), OK((3,)), ERR, ERR]
    assert EG.select(r) == (1, "vote")


@pytest.fixture()
def tiny(tmp_path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE t (a int, b text); INSERT INTO t VALUES (1,'x'),(2,'y'),(3,'y');")
    con.commit(); con.close()
    item = lambda i: {"id": f"q{i}", "meta": {"db_path": str(db)}, "reference": "SELECT 1"}  # noqa: E731
    return tmp_path, [item(0), item(1), item(2)]


def _w(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_end_to_end(tiny):
    d, items = tiny
    _w(d / "data.jsonl", items)
    fence = lambda s: f"```sql\n{s}\n```"  # noqa: E731
    _w(d / "g.jsonl", [{"id": "q0", "output": fence("SELECT a FROM t"), "finish_reason": "stop", "n_out_tokens": 5},
                       {"id": "q1", "output": fence("SELECT nope FROM t"), "finish_reason": "stop", "n_out_tokens": 5},
                       {"id": "q2", "output": "", "finish_reason": "length", "n_out_tokens": 5}])
    s_ok = [fence("SELECT count(*) FROM t WHERE b = 'y'"), fence("SELECT 2"), fence("SELECT bad"),
            fence("SELECT 1+1"), fence("SELECT a FROM t")]
    _w(d / "s.jsonl", [{"id": i, "output": s_ok[0], "outputs": s_ok, "finish_reasons": ["stop"] * 5,
                        "n_out_tokens": 50} for i in ("q0", "q1", "q2")])
    st = EG.build(d / "g.jsonl", d / "s.jsonl", d / "data.jsonl", d / "out.jsonl", workers=1)
    assert st == {"n": 3, "missing": 0, "greedy": 1, "vote": 2, "none": 0}
    out = {json.loads(l)["id"]: json.loads(l) for l in open(d / "out.jsonl")}
    assert out["q0"]["selected"] == 0 and out["q0"]["output"] == fence("SELECT a FROM t")
    # q1: greedy fails; samples 1, 2, 4 all return {(2,)} -> earliest is sample 1
    assert out["q1"]["selected"] == 1 and out["q1"]["rule"] == "vote"
    assert out["q1"]["n_out_tokens"] == 55 and out["q1"]["n_executing"] == 4
    from harness_d.score.sql import extract_sql
    assert extract_sql(out["q1"]["output"]) == "SELECT count(*) FROM t WHERE b = 'y'"


def test_build_requires_five_samples(tiny):
    d, items = tiny
    _w(d / "data.jsonl", items[:1])
    _w(d / "g.jsonl", [{"id": "q0", "output": "SELECT 1"}])
    _w(d / "s.jsonl", [{"id": "q0", "output": "SELECT 1", "outputs": ["SELECT 1"] * 4}])
    with pytest.raises(ValueError):
        EG.build(d / "g.jsonl", d / "s.jsonl", d / "data.jsonl", d / "out.jsonl", workers=1)


def test_gold_never_executed(tiny, monkeypatch):
    d, items = tiny
    seen = []
    real = EG.execute
    monkeypatch.setattr(EG, "execute", lambda db, sql, *a, **k: (seen.append(sql), real(db, sql))[1])
    items[0]["reference"] = "SELECT 'GOLD'"
    _w(d / "data.jsonl", items[:1])
    _w(d / "g.jsonl", [{"id": "q0", "output": "SELECT 1"}])
    _w(d / "s.jsonl", [{"id": "q0", "output": "SELECT 2", "outputs": ["SELECT 2"] * 5}])
    EG.build(d / "g.jsonl", d / "s.jsonl", d / "data.jsonl", d / "out.jsonl", workers=1)
    assert "SELECT 'GOLD'" not in seen and seen
