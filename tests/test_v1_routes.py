import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts/v1/routes.py"

def load():
    spec = importlib.util.spec_from_file_location("v1_routes", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

SHARES = {"math": 0.30, "code": 0.49, "sql": 1.00, "tools": 0.50, "translate": 0.75, "general": 0.10}

def test_rule_thresholds_k_and_sensitivity():
    m = load(); r = m.decide_routes(SHARES)
    assert r["routes"] == ["sql", "tools", "translate"]  # >=0.50 inclusive, DOMAINS6 order
    assert r["routes_ge_075"] == ["sql", "translate"]
    assert r["k"] == 3 and not r["flagged_k1"] and not r["void"]

def test_rule_k1_flag_and_none_void():
    m = load()
    r1 = m.decide_routes({**SHARES, "tools": 0.1, "translate": 0.1})
    assert r1["routes"] == ["sql"] and r1["k"] == 1 and r1["flagged_k1"] and not r1["void"]
    r0 = m.decide_routes({d: 0.0 for d in SHARES})
    assert r0["routes"] == [] and r0["k"] == 0 and r0["void"] and not r0["flagged_k1"]

def test_parse_cv_routes_output():
    m = load()
    out = ("specialists found: {'sql': 'g3-lora16-sql-lr2e-4'} ; others route to base\n"
           "g3 lr 2e-4: cross-validated base+specialists A=60.00  base=55.00  pooled=58.00\n"
           "  share of splits routing domain to its specialist: {'math': 0.3, 'code': 0.49, 'sql': 1.0, "
           "'tools': 0.5, 'translate': 0.75, 'general': 0.1}\n")
    assert m.parse_cv_shares(out) == SHARES

def test_domain_scores_flores_not_scaled():
    m = load()
    sc = {"benchmarks": {"gsm8k": {"domain": "math", "correct": [1, 0]},
                         "math500": {"domain": "math", "correct": [1, 1]},
                         "flores200": {"domain": "translate", "correct": [0.5, 0.7]}}}
    d = m.domain_scores(sc)
    assert d["math"] == 75.0 and abs(d["translate"] - 0.6) < 1e-9
