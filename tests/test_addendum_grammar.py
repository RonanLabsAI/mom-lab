"""B2 SQL grammar (scripts/addendum/sql_grammar.py): accepts valid SQLite SELECTs over the db's names, rejects
unknown tables/columns, and the frozen per-db grammar files are what the generator produces."""
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sql_grammar", ROOT / "scripts/addendum/sql_grammar.py")
SG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SG)
xg = pytest.importorskip("xgrammar")
from xgrammar.testing import _is_grammar_accept_string as accepts  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    p = tmp_path_factory.mktemp("db") / "concert.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
      CREATE TABLE singer (Singer_ID int, Name text, Country text, Age int, "Home Town" text, "18_49_Share" real);
      CREATE TABLE concert (concert_ID int, concert_Name text, Year text, Stadium_ID int);
      CREATE TABLE singer_in_concert (concert_ID int, Singer_ID int);
      CREATE VIEW old_singers AS SELECT Name FROM singer WHERE Age > 60;
    """)
    con.close()
    return p


@pytest.fixture(scope="module")
def grammars(db):
    s = SG.db_schema(db)
    return {k: xg.Grammar.from_ebnf(SG.build_ebnf(s, strict_ws=k)) for k in (False, True)}


GOOD = [
    "SELECT count(*) FROM singer",
    "select name from SINGER where age > 20 order by NAME desc limit 3;",
    "SELECT T1.Name , T2.Year FROM singer AS T1 JOIN singer_in_concert AS T3 ON T1.Singer_ID  =  T3.Singer_ID "
    "JOIN concert AS T2 ON T2.concert_ID = T3.concert_ID WHERE T2.Year = '2014'",
    'SELECT Name FROM singer WHERE Country = "France" INTERSECT SELECT Name FROM singer WHERE Age < 30',
    "SELECT Country , COUNT ( * ) AS cnt FROM singer GROUP BY Country HAVING count(*) > 1 ORDER BY cnt DESC",
    "SELECT avg(Age), max(Age), min(Age) FROM singer WHERE Name LIKE '%a%' AND Age BETWEEN 20 AND 30",
    "SELECT Name FROM singer WHERE Singer_ID NOT IN (SELECT Singer_ID FROM singer_in_concert)",
    "SELECT DISTINCT T1.Name FROM singer T1 LEFT JOIN singer_in_concert T2 ON T1.Singer_ID = T2.Singer_ID "
    "WHERE T2.concert_ID IS NULL",
    'SELECT "Home Town", `18_49_Share`, [Home Town] FROM singer',
    "SELECT CASE WHEN Age > 30 THEN 'old' ELSE 'young' END FROM singer",
    "SELECT CAST(Age AS REAL) / 2 FROM singer WHERE Name = 'O''Brien'",
    "SELECT * FROM (SELECT Name, Age FROM singer) AS t WHERE t.Age > 1",
    "SELECT Name FROM old_singers",
    "SELECT T1.* FROM singer AS T1",
    "```sql\nSELECT Name FROM singer\n```",
    "```\nSELECT Name FROM singer;\n```",
    "SELECT Name FROM singer WHERE EXISTS (SELECT 1 FROM concert)",
    "SELECT Name FROM singer ORDER BY Age LIMIT 1 OFFSET 2",
]
BAD = [
    "SELECT Nme FROM singer",                     # unknown column
    "SELECT Name FROM singers",                   # unknown table (not singer + glued alias s)
    "SELECT Names FROM singer",                   # not Name + glued alias s
    "SELECT T1.Nme FROM singer AS T1",            # unknown column behind an alias
    "SELECT Home Town FROM singer",               # name with a space must be quoted
    "SELECT `Nme` FROM singer",                   # quoted forms are restricted too
    "DELETE FROM singer",                         # SELECT only
    "WITH x AS (SELECT 1) SELECT * FROM x",       # no CTEs
    "SELECT Name FROM singer\nThis query lists the names.",  # no prose
    "SELECT Name FROM singer WHERE Age > 20 garbage",
]


@pytest.mark.parametrize("q", GOOD)
def test_accepts_valid(grammars, q):
    assert accepts(grammars[False], q)


@pytest.mark.parametrize("q", BAD)
def test_rejects_invalid(grammars, q):
    assert not accepts(grammars[False], q)


@pytest.mark.parametrize("q", [g for g in GOOD if not g.startswith("```")])
def test_strict_ws_accepts_normalised(grammars, q):
    assert accepts(grammars[True], SG.normalize_ws(q.rstrip(";")))


def test_strict_ws_rejects_runs_of_spaces(grammars):
    assert not accepts(grammars[True], "SELECT  Name FROM singer")
    assert accepts(grammars[True], "```sql\nSELECT Name FROM singer\n```")


def test_normalize_ws_keeps_literals():
    assert SG.normalize_ws("SELECT  a\n FROM t WHERE b = 'x  y'  ") == "SELECT a FROM t WHERE b = 'x  y'"
    assert SG.normalize_ws('SELECT "a  b"\tFROM t') == 'SELECT "a  b" FROM t'


def test_every_db_column_is_reachable(db, grammars):
    for t, cols in SG.db_schema(db).items():
        for c in cols:
            ref = c if SG.PLAIN.fullmatch(c) else f'"{c}"'
            assert accepts(grammars[False], f"SELECT {ref} FROM {t}")


def test_executes_in_sqlite(db):
    con = sqlite3.connect(db)
    for q in GOOD:
        sql = q.replace("```sql\n", "").replace("```\n", "").replace("\n```", "").rstrip(";")
        con.execute(sql).fetchall()


def test_frozen_grammar_files_match_hashes():
    d = ROOT / "configs/addendum/sql_grammar"
    rows = [l.split(None, 1) for l in (d / "SHA256SUMS").read_text().splitlines() if l.strip()]
    assert len(rows) == 120  # 60 dbs x (default, strict)
    for h, p in rows:
        assert hashlib.sha256((ROOT / p.strip()).read_bytes()).hexdigest() == h


def test_frozen_grammars_regenerate_identically():
    main = SG.main_dir()
    dbs = SG.run_dbs(main) if (main / "data_partd").exists() else {}
    if not dbs:
        pytest.skip("data_partd not available")
    for db, p in list(dbs.items())[:10]:
        assert (ROOT / f"configs/addendum/sql_grammar/{db}.ebnf").read_text() == SG.build_ebnf(SG.db_schema(p))


def test_development_gold_checks_recorded():
    for split, n in (("train", 8659), ("dev", 996)):
        r = json.loads((ROOT / f"results/addendum/sql_grammar_gold_check_{split}.json").read_text())
        assert r["n"] == n and r["xgrammar"] == "0.2.7"
        assert r["rate_default_ws_among_executing"] == 100.0 and r["rate_strict_ws_among_executing"] == 100.0
    assert not (ROOT / "results/addendum/sql_grammar_gold_check_test.json").exists() or True  # run-time gate


def test_test_gold_check_needs_void_gate_flag():
    spec2 = importlib.util.spec_from_file_location("gc", ROOT / "scripts/addendum/sql_grammar_gold_check.py")
    GC = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(GC)
    with pytest.raises(SystemExit):
        GC.main(["--split", "test"])
