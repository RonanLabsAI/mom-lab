"""Per-database SQLite SELECT grammar (EBNF for xgrammar 0.2.7) for the B2 grammar-constrained SQL arms
(preregs/2026-11-26-addendum-baselines.md, "B2").

The grammar is the PICARD idea in context-free form: a SQLite SELECT subset (the one Spider gold uses plus common
SQLite expressions) in which every table reference must be a table or view of the item's database and every column
reference must be a column of that database. Built only from the database file (sqlite_master + PRAGMA table_info);
no gold query and no model output is read here.

What is restricted and what is not (a context-free grammar cannot scope names):
  - FROM / JOIN table references: only the database's tables and views (case-insensitive; also `x`, [x], "x").
  - Column references, bare or qualified (q.col): only the database's column names (any table; a CFG cannot tie
    T1 to its table), plus rowid. Quoted forms `col`, [col], "col" are restricted the same way. Names that are not
    plain identifiers (e.g. "Home Town", 18_49_Rating_Share) are allowed only quoted.
  - Aliases are free identifiers: table aliases (FROM singer AS T1), qualifiers (T1.col) and output aliases
    (count(*) AS cnt). A qualifier is any table name or free identifier, so q.col checks col only. A bare alias
    (no AS) must follow whitespace, and a table alias always does, so a name cannot be extended by a glued alias
    (FROM singers is rejected when only singer exists). Not enforced: whitespace between a name and a following
    keyword (e.g. "singerWHERE"); SQLite rejects such text and a model is not expected to emit it.
    An output alias can be referenced bare only as an ORDER BY or GROUP BY term; elsewhere a bare name must be a
    column of the database.
  - Double-quoted text is a string literal in SQLite when it names no column, so "..." is always allowed as a
    literal (Spider gold writes string values in double quotes).
  - Not in the grammar: WITH (CTEs), window functions (OVER), VALUES, any statement other than SELECT.
  - Function names: a fixed list of SQLite core, aggregate and date functions (FUNCS), case-insensitive.
Output wrapper: the bare query, or the query in a ```sql / ```sqlite / ``` fence (the prompt asks for a ```sql
block and harness_d/score/sql.py extracts either), optional trailing ";".

Whitespace: default ws = [ \\t\\r\\n]*. strict_ws=True (the pre-registered fallback if the smoke truncation rule fires,
card "B2 smoke") allows at most one space between tokens and a fixed fence ("```sql\\n" ... "\\n```"); gold is then
checked after collapsing whitespace outside string literals (normalize_ws).

usage:
  python3 -P scripts/addendum/sql_grammar.py --db PATH.sqlite                 # print one grammar
  python3 -P scripts/addendum/sql_grammar.py --write-run-grammars [--main M]  # configs/addendum/sql_grammar/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

KEYWORDS = ["select", "distinct", "all", "from", "where", "group", "by", "having", "order", "limit", "offset",
            "union", "intersect", "except", "as", "join", "inner", "left", "outer", "cross", "natural", "on",
            "using", "and", "or", "not", "in", "is", "null", "like", "glob", "between", "escape", "exists", "case",
            "when", "then", "else", "end", "cast", "asc", "desc", "collate", "nulls", "first", "last", "isnull",
            "notnull", "true", "false", "current_date", "current_time", "current_timestamp"]
FUNCS = ["count", "sum", "avg", "min", "max", "total", "group_concat", "abs", "length", "lower", "upper", "substr",
         "substring", "trim", "ltrim", "rtrim", "replace", "round", "coalesce", "ifnull", "nullif", "iif", "instr",
         "strftime", "date", "time", "datetime", "julianday", "unixepoch", "typeof", "random", "printf", "format",
         "hex", "quote", "unicode", "char", "sign", "ceil", "ceiling", "floor", "sqrt", "power", "pow", "exp", "ln",
         "log", "log10", "mod", "concat", "like", "glob"]


def lit(s: str) -> str:
    """EBNF string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def ci(word: str) -> str:
    """Case-insensitive EBNF sequence for word (ASCII letters become [xX]; other runs stay literal)."""
    parts, buf = [], ""
    for ch in word:
        if ch.isascii() and ch.isalpha():
            if buf:
                parts.append(lit(buf)); buf = ""
            parts.append(f"[{ch.lower()}{ch.upper()}]")
        else:
            buf += ch
    if buf:
        parts.append(lit(buf))
    return "(" + " ".join(parts) + ")" if len(parts) > 1 else parts[0]


def db_schema(db_path: str | Path) -> dict:
    """{table_or_view_name: [column names]} from the sqlite file (read-only)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute("select name from sqlite_master where type in ('table','view') "
                                           "and name not like 'sqlite_%' order by rowid")]
        out = {}
        for t in names:
            q = t.replace('"', '""')
            out[t] = [r[1] for r in con.execute(f'pragma table_info("{q}")')]
        return out
    finally:
        con.close()


def _uniq_ci(names):
    seen, out = set(), []
    for n in names:
        k = n.lower()
        if k not in seen:
            seen.add(k); out.append(n)
    return sorted(out, key=lambda s: (-len(s), s.lower()))  # longer first (readability only; CFG order-free)


def _name_rule(names) -> str:
    """Alternatives for a restricted name set: plain names bare (ci); every name also `x`, [x] and "x"."""
    alts = []
    for n in names:
        if PLAIN.fullmatch(n):
            alts.append(ci(n))
    for n in names:
        alts.append('"`" ' + ci(n) + ' "`"')
        alts.append('"[" ' + ci(n) + ' "]"')
        alts.append('"\\"" ' + ci(n) + ' "\\""')
    return " | ".join(alts)


def build_ebnf(schema: dict, strict_ws: bool = False) -> str:
    tables = _uniq_ci(schema)
    cols = _uniq_ci([c for cs in schema.values() for c in cs] + ["rowid"])
    if not tables:
        raise ValueError("database has no tables")
    ws = 'ws ::= " "?' if strict_ws else "ws ::= [ \\t\\r\\n]*"
    sp = 'sp ::= " "' if strict_ws else "sp ::= [ \\t\\r\\n]+"
    if strict_ws:
        root = ['root ::= body | "```sql\\n" body "\\n```"']
    else:
        root = ['root ::= ws ( body | fence ws body ws "```" ) ws',
                'fence ::= "```" ( [sS] [qQ] [lL] ( [iI] [tT] [eE] )? )?']
    g = root + [
        'body ::= query ( ws ";" )?',
        "query ::= select_core ( ws compound_op ws select_core )* ( ws order_by )? ( ws limit_clause )?",
        "compound_op ::= kw_union ( sp kw_all )? | kw_intersect | kw_except",
        "select_core ::= kw_select ( ws ( kw_distinct | kw_all ) )? ws result_cols ( ws kw_from ws from_clause )? "
        "( ws kw_where ws expr )? ( ws kw_group sp kw_by ws group_terms )? ( ws kw_having ws expr )?",
        'result_cols ::= result_col ( ws "," ws result_col )*',
        'result_col ::= "*" | qualifier ws "." ws "*" | expr alias_clause?',
        "alias_clause ::= ws kw_as ws alias_name | sp alias_name",
        "from_clause ::= table_or_sub ( ws join_op ws table_or_sub ( ws join_constraint )? )*",
        'join_op ::= "," | ( kw_natural sp )? ( ( kw_left ( sp kw_outer )? | kw_inner | kw_cross ) sp )? kw_join',
        'join_constraint ::= kw_on ws expr | kw_using ws "(" ws col_name ( ws "," ws col_name )* ws ")"',
        'table_or_sub ::= table_name ( sp kw_as ws alias_name | sp alias_name )? | "(" ws query ws ")" '
        'alias_clause? | "(" ws from_clause ws ")"',
        "expr ::= term ( ws binop ws term )*",
        "term ::= ( unop ws )* primary ( ws postfix )*",
        'unop ::= "-" | "+" | "~" | kw_not',
        "postfix ::= ( kw_not sp )? kw_in ws in_rhs | kw_isnull | kw_notnull | kw_not sp kw_null "
        "| kw_collate ws ident",
        'in_rhs ::= "(" ws ( query | expr_list )? ws ")" | table_name',
        'binop ::= "||" | "*" | "/" | "%" | "+" | "-" | "<<" | ">>" | "&" | "|" | "<=" | ">=" | "<" | ">" | "==" '
        '| "=" | "!=" | "<>" | kw_is ( sp kw_not )? ( sp kw_distinct sp kw_from )? '
        "| ( kw_not sp )? ( kw_like | kw_glob | kw_between ) | kw_and | kw_or | kw_escape",
        'primary ::= literal | column_ref | func_call | cast_expr | case_expr | "(" ws expr_list ws ")" '
        '| "(" ws query ws ")" | kw_exists ws "(" ws query ws ")"',
        'expr_list ::= expr ( ws "," ws expr )*',
        'func_call ::= func_name ws "(" ws ( ( kw_distinct ws )? expr_list | "*" )? ws ")"',
        'column_ref ::= col_name | qualifier ws "." ws col_name',
        "qualifier ::= table_name | alias_name",
        'cast_expr ::= kw_cast ws "(" ws expr ws kw_as ws type_name ws ")"',
        'type_name ::= ident ( sp ident )* ( ws "(" ws number ( ws "," ws number )? ws ")" )?',
        "case_expr ::= kw_case ( ws expr )? ( ws kw_when ws expr ws kw_then ws expr )+ ( ws kw_else ws expr )? "
        "ws kw_end",
        "literal ::= number | sq_string | dq_string | kw_null | kw_true | kw_false | kw_current_timestamp "
        "| kw_current_date | kw_current_time",
        'number ::= [0-9]+ ( "." [0-9]* )? ( [eE] [+-]? [0-9]+ )? | "." [0-9]+ ( [eE] [+-]? [0-9]+ )?',
        "sq_string ::= \"'\" ( [^'] | \"''\" )* \"'\"",
        'dq_string ::= "\\"" ( [^"] | "\\"\\"" )* "\\""',
        'order_by ::= kw_order sp kw_by ws ordering_term ( ws "," ws ordering_term )*',
        "ordering_term ::= ( expr | alias_name ) ( ws kw_collate ws ident )? ( ws ( kw_asc | kw_desc ) )? "
        "( ws kw_nulls sp ( kw_first | kw_last ) )?",
        'group_terms ::= group_term ( ws "," ws group_term )*',
        "group_term ::= expr | alias_name",
        'limit_clause ::= kw_limit ws expr ( ws kw_offset ws expr | ws "," ws expr )?',
        'alias_name ::= ident | dq_string | "`" [^`]+ "`" | "[" [^\\]]+ "]"',
        "ident ::= [A-Za-z_] [A-Za-z0-9_]*",
        "func_name ::= " + " | ".join(ci(f) for f in sorted(FUNCS, key=lambda s: (-len(s), s))),
        "table_name ::= " + _name_rule(tables),
        "col_name ::= " + _name_rule(cols),
        ws, sp,
    ]
    g += [f"kw_{k} ::= {ci(k)}" for k in KEYWORDS]
    return "\n".join(g) + "\n"


_STR = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")


def normalize_ws(sql: str) -> str:
    """Collapse whitespace runs outside string literals to one space (used only with strict_ws grammars)."""
    out, pos = [], 0
    for m in _STR.finditer(sql):
        out.append(re.sub(r"\s+", " ", sql[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(re.sub(r"\s+", " ", sql[pos:]))
    return "".join(out).strip()


def run_dbs(main: Path) -> dict:
    """db_id -> sqlite path for every database a B2 run reads: the 55 Part D-B test dbs and the Spider dev dbs used
    by the B2 smoke split (scripts/addendum/build_sql_dev.py)."""
    dbs = {}
    for d in sorted((main / "data_partd/eval/sql/bird_dev/databases").iterdir()):
        dbs[d.name] = d / f"{d.name}.sqlite"
    dev = json.load(open(main / "data_partd/raw/spider/spider_data/dev.json", encoding="utf-8"))
    for db in sorted({r["db_id"] for r in dev}):
        dbs.setdefault(db, main / f"data_partd/raw/spider/spider_data/database/{db}/{db}.sqlite")
    return dbs


def main_dir() -> Path:
    env = os.environ.get("MOM_MAIN")
    if env:
        return Path(env)
    sib = WT.parent / "mom-lab"
    return sib if (sib / "data_partd").exists() else WT


def write_run_grammars(main: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for db, p in run_dbs(main).items():
        sch = db_schema(p)
        for strict, suf in ((False, ".ebnf"), (True, ".strict.ebnf")):
            text = build_ebnf(sch, strict_ws=strict)
            f = out / f"{db}{suf}"
            f.write_text(text)
            rows.append((hashlib.sha256(text.encode()).hexdigest(), str(f.relative_to(WT))))
    (out / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for h, p in rows))
    print(f"wrote {len(rows)} grammars for {len(rows) // 2} dbs to {out.relative_to(WT)}")


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--strict-ws", action="store_true")
    ap.add_argument("--write-run-grammars", action="store_true")
    ap.add_argument("--main", default=None)
    a = ap.parse_args()
    if a.db:
        print(build_ebnf(db_schema(a.db), a.strict_ws), end="")
    elif a.write_run_grammars:
        write_run_grammars(Path(a.main) if a.main else main_dir(), WT / "configs/addendum/sql_grammar")
    else:
        ap.print_help()


if __name__ == "__main__":
    cli()
