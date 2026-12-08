"""Prompt builders (scripts/addendum/build_addendum_prompts.py) and the METAR rules text (configs/addendum/
metar_rules.txt) checked against the gold decoder (scripts/partd_c/metar_decode.py)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("bap", "scripts/addendum/build_addendum_prompts.py")
D = _load("metar_decode", "scripts/partd_c/metar_decode.py")
RULES = (ROOT / "configs/addendum/metar_rules.txt").read_text()


def rows(p):
    return [json.loads(l) for l in open(ROOT / p) if l.strip()]


def test_prompt_hashes():
    for l in (ROOT / "configs/addendum/prompts.sha256").read_text().splitlines():
        h, p = l.split(None, 1)
        assert hashlib.sha256((ROOT / p.strip()).read_bytes()).hexdigest() == h, p


# ---- B4 ----
@pytest.mark.parametrize("split,n", [("dev", 300), ("test", 1000)])
def test_b4_is_gate_prompt_plus_rules(split, n):
    src = rows(f"data_gate_zs/eval/aviation/metar/{split}.jsonl")
    new = rows(f"data_addendum/b4_rules/eval/aviation/metar/{split}.jsonl")
    assert len(new) == len(src) == n
    for a, b in zip(src, new):
        assert {k: v for k, v in a.items() if k != "messages"} == {k: v for k, v in b.items() if k != "messages"}
        assert b["messages"][0]["content"] == a["messages"][0]["content"] + "\n\n" + RULES.strip()


def test_add_rules_refuses_fenced_or_few_shot():
    with pytest.raises(ValueError):
        B.add_rules({"id": "x", "messages": [{"role": "user", "content": "(in a ```json block)"}]}, "r")
    with pytest.raises(ValueError):
        B.add_rules({"id": "x", "messages": [{"role": "user", "content": "(raw JSON, no code fence)"},
                                             {"role": "assistant", "content": "{}"}]}, "r")


DECODE_CASES = [
    ("KSFO 050355Z 04012G20KT 1 1/2SM -RA BR BKN030CB OVC250 M05/ A2997 RMK AO2",
     dict(station="KSFO", day=5, time_utc="03:55", wind_dir_deg=40, wind_speed_kt=12, wind_gust_kt=20,
          visibility_sm=1.5, weather=["-RA", "BR"], clouds=[{"cover": "BKN", "base_ft": 3000},
                                                             {"cover": "OVC", "base_ft": 25000}],
          ceiling_ft=3000, temperature_c=-5, dewpoint_c=None, altimeter_inhg=29.97, flight_category="IFR")),
    ("K1F0 050355Z AUTO 00000KT 10SM CLR 14/06 A2997 RMK AO2",
     dict(wind_dir_deg=None, wind_speed_kt=0, wind_gust_kt=None, visibility_sm=10.0, clouds=[], ceiling_ft=None,
          flight_category="VFR")),
    ("METAR KXYZ 011200Z COR VRB03KT 180V240 M1/4SM R28L/2400FT FG VV002 00/M00 A3012",
     dict(station="KXYZ", day=1, time_utc="12:00", wind_dir_deg="VRB", visibility_sm=0.25, weather=["FG"],
          clouds=[{"cover": "VV", "base_ft": 200}], ceiling_ft=200, temperature_c=0, dewpoint_c=0,
          altimeter_inhg=30.12, flight_category="LIFR")),
    ("KABC 101853Z 27015KT P6SM VCSH FEW008 SCT020 22/18 A3001",
     dict(visibility_sm=6.0, weather=["VCSH"], ceiling_ft=None, flight_category="VFR")),
    ("KABC 101853Z 27015KT 1/2SM +TSRA BKN008 22/18 A3001",
     dict(visibility_sm=0.5, weather=["+TSRA"], ceiling_ft=800, flight_category="LIFR")),
]


@pytest.mark.parametrize("raw,want", DECODE_CASES)
def test_rules_examples_agree_with_decoder(raw, want):
    got = D.decode(raw)
    assert got is not None
    for k, v in want.items():
        assert got[k] == v, k


@pytest.mark.parametrize("ceil,vis,cat", [(500, 10, "IFR"), (499, 10, "LIFR"), (1000, 10, "MVFR"), (3000, 10, "MVFR"),
                                          (3100, 10, "VFR"), (None, 1, "IFR"), (None, 0.75, "LIFR"),
                                          (None, 3, "MVFR"), (None, 5, "MVFR"), (None, 6, "VFR")])
def test_rules_boundaries_agree_with_decoder(ceil, vis, cat):
    assert D.flight_category(ceil, vis) == cat


def test_rules_text_states_every_boundary_and_example():
    for s in ("ceiling 500 is IFR", "1000 is MVFR", "3000 is MVFR", "3100 is VFR", "visibility 1 is IFR",
              "3 is MVFR", "5 is MVFR", "6 is VFR", "00000KT is calm", "1 1/2SM -> 1.5", "M1/4SM -> 0.25",
              "P6SM -> 6.0", "BKN008 -> 800", "A2997 -> 29.97", "M05 -> -5", "14/", "CB or TCU", "VV",
              "180V240", "R28L/2400FT", "AUTO and COR", 'time_utc = "HH:MM"', "before \" RMK\""):
        assert s in RULES, s
    assert "—" not in RULES and "–" not in RULES  # no em/en dashes


# ---- B2 smoke split ----
def test_b2_dev_excludes_partd_b_test_items():
    dev = rows("data_addendum/b2_dev/eval/sql/bird_dev/dev.jsonl")
    assert len(dev) == 996 and len({r["id"] for r in dev}) == 996
    main = B.main_dir()
    t = main / "data_partd/eval/sql/bird_dev/test.jsonl"
    if not t.exists():
        pytest.skip("data_partd not available")
    held = {json.loads(l)["id"] for l in open(t)}
    assert not held & {r["id"] for r in dev}
    assert len({r["meta"]["db_id"] for r in dev[:30]}) == 20  # round-robin over the 20 dev dbs


def test_b2_dev_prompt_format_matches_partd_b():
    dev = rows("data_addendum/b2_dev/eval/sql/bird_dev/dev.jsonl")
    c = dev[0]["messages"][0]["content"]
    assert c.startswith("Write a SQLite query that answers the question, given the database schema.\n\n")
    assert c.endswith("\n\nAnswer with only the SQL query in a ```sql block.") and "External knowledge" not in c
    assert dev[0]["max_tokens"] == 512 and set(dev[0]) == {"id", "messages", "reference", "meta", "max_tokens"}


def test_interleave():
    assert B.interleave({"b": [1, 2, 3], "a": [10]}) == [10, 1, 2, 3]
    assert B.interleave({"a": [1, 2], "b": [3, 4]}) == [1, 3, 2, 4]


# ---- B3 ----
EX = json.loads((ROOT / "configs/addendum/b3_exemplars.json").read_text())


def test_exemplars_fixed():
    assert EX["seed"] == 20261126 and EX["n_shot"] == 5
    for d, fence in (("sql", "```sql\n"), ("tools", "```json\n")):
        assert len(EX[d]) == 5
        for e in EX[d]:
            assert [m["role"] for m in e["messages"]] == ["user", "assistant"]
            assert e["messages"][1]["content"].startswith(fence)
    assert all(e["messages"][0]["content"].count("CREATE TABLE") >= 2 for e in EX["sql"])


def test_exemplars_reproduce_from_training_file():
    main = B.main_dir()
    if not (main / "data/mixtures/N14M/spec/sql.jsonl").exists():
        pytest.skip("training data not available")
    for d in ("sql", "tools"):
        lines = open(main / f"data/mixtures/N14M/spec/{d}.jsonl", encoding="utf-8").read().splitlines()
        for e in EX[d]:
            assert hashlib.sha256(lines[e["line"]].encode()).hexdigest() == e["sha256_line"]
            assert json.loads(lines[e["line"]])["messages"] == e["messages"]


def test_select_exemplars_deterministic_and_filtered():
    mk = lambda i, u, a: json.dumps({"id": str(i), "messages": [{"role": "user", "content": u},  # noqa: E731
                                                                 {"role": "assistant", "content": a}]})
    sql = [mk(i, "CREATE TABLE a; CREATE TABLE b; q%d" % i, "```sql\nSELECT 1\n```") for i in range(20)]
    sql.append(mk(99, "CREATE TABLE a; only one table", "```sql\nSELECT 1\n```"))
    tools = [mk(i, "t%d" % i, "```json\n[]\n```") for i in range(20)] + [mk(98, "x", "no fence")]
    forbid = {B.norm("t3")}
    a = B.select_exemplars({"sql": sql, "tools": tools}, forbid)
    b = B.select_exemplars({"sql": sql, "tools": tools}, forbid)
    assert a == b
    assert all(e["id"] not in ("99",) for e in a["sql"]) and all(e["id"] not in ("98", "3") for e in a["tools"])


def test_few_shot_layout():
    it = {"id": "x", "messages": [{"role": "user", "content": "Q"}], "reference": "r", "meta": {}}
    out = B.few_shot(it, EX["sql"])
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"] * 5 + ["user"]
    assert out["messages"][-1]["content"] == "Q" and it["messages"] == [{"role": "user", "content": "Q"}]
    assert {k: v for k, v in out.items() if k != "messages"} == {k: v for k, v in it.items() if k != "messages"}


ROUTES = json.loads((ROOT / "configs/addendum/b3_routes.json").read_text())


def test_routes_reproduce_locked_router_accuracy():
    assert ROUTES["matches_locked"] is True
    for s, d in ROUTES["router_acc"].items():
        for b, v in d.items():
            assert v == ROUTES["locked_router_acc"][s][b]


def test_b3_files_hold_exactly_the_routed_items():
    layout = {"core": {"bird_dev": "sql/bird_dev", "bfcl": "tools/bfcl"}, "para2": {"bird_pp": "para/bird_pp",
              "bfcl_pp": "para/bfcl_pp"}, "spider": {"bird_dev": "sql/bird_dev"}, "bfcl": {"bfcl": "tools/bfcl"}}
    for s, benches in ROUTES["sets"].items():
        for b, r in benches.items():
            routed = [(i, p) for i, p in zip(r["ids"], r["pred"]) if p in ("sql", "tools")]
            if not routed:
                assert b not in layout[s]
                continue
            zs = rows(f"data_addendum/b3/{s}/zs/eval/{layout[s][b]}/test.jsonl")
            fs = rows(f"data_addendum/b3/{s}/fs/eval/{layout[s][b]}/test.jsonl")
            assert [x["id"] for x in zs] == [x["id"] for x in fs] == [i for i, _ in routed]
            for x, y, (_, p) in zip(zs, fs, routed):
                assert len(x["messages"]) == 1 and y["messages"][:10] == [m for e in EX[p] for m in e["messages"]]
                assert y["messages"][10:] == x["messages"]
