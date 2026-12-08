"""V1 distill: g3 routed domains, router mode, Granite kwargs omission, pilot, teacher argv.

All file I/O uses tmp_path; data/ is never written.
"""
import importlib.util
import json
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DISTILL = ROOT / "scripts/make_distill.py"
TEACHER = ROOT / "scripts/v1/teacher.py"
DOMAINS6 = ["math", "code", "sql", "tools", "translate", "general"]


def load_distill():
    spec = importlib.util.spec_from_file_location("v1_make_distill", DISTILL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_teacher():
    spec = importlib.util.spec_from_file_location("v1_teacher", TEACHER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self._p).encode()


def _capture(monkeypatch, m, payload=None):
    cap = {}
    payload = payload or {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    def fake_urlopen(req, timeout=None):
        cap["url"] = req.full_url
        cap["data"] = req.data
        cap["headers"] = dict(req.headers)
        cap["timeout"] = timeout
        return _Resp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # make_distill does `import urllib.request`, so patch its reference too
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    return cap


# ---------- request body: paper 3 unchanged, g3 omits kwargs ----------

def test_size4_request_body_unchanged(monkeypatch):
    m = load_distill()
    cap = _capture(monkeypatch, m)
    text, fin = m.chat("http://station.invalid:8690", "sql", "Write SQL.")
    assert (text, fin) == ("ok", "stop")
    assert cap["url"] == "http://station.invalid:8690/v1/chat/completions"
    expected = json.dumps({"model": "sql", "temperature": 0, "max_tokens": 4096,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "messages": [{"role": "user", "content": "Write SQL."}]}).encode()
    assert cap["data"] == expected
    body = json.loads(cap["data"])
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    # no auth header in legacy mode
    assert "Authorization" not in cap["headers"]


def test_g3_request_body_omits_chat_template_kwargs(monkeypatch):
    m = load_distill()
    cap = _capture(monkeypatch, m)
    # g3 path goes through the size-aware body builder / chat flag
    if hasattr(m, "request_body"):
        body = m.request_body("sql", "hi", include_chat_template_kwargs=False)
        assert "chat_template_kwargs" not in body
        assert body == {"model": "sql", "temperature": 0, "max_tokens": 4096,
                        "messages": [{"role": "user", "content": "hi"}]}
    text, fin = m.chat("http://x.invalid:8695", "sql", "hi", include_chat_template_kwargs=False)
    assert (text, fin) == ("ok", "stop")
    assert "chat_template_kwargs" not in json.loads(cap["data"])


def test_router_mode_auth_header_and_prefixed_model(monkeypatch):
    m = load_distill()
    cap = _capture(monkeypatch, m)
    m.chat("http://127.0.0.1:4001", "research-mom-v1-teacher-sql", "hi",
           api_key="sekrit", include_chat_template_kwargs=False)
    assert cap["headers"].get("Authorization") == "Bearer sekrit"
    assert json.loads(cap["data"])["model"] == "research-mom-v1-teacher-sql"
    # helper: prefix joining
    if hasattr(m, "routed_model"):
        assert m.routed_model("sql", "research-mom-v1-teacher-") == "research-mom-v1-teacher-sql"
        assert m.routed_model("base", "research-mom-v1-teacher-") == "research-mom-v1-teacher-base"
        assert m.routed_model("sql", None) == "sql"
        assert m.routed_model("sql", "") == "sql"


# ---------- routed domains ----------

def test_g3_routed_domains_from_routes_json(tmp_path):
    m = load_distill()
    p = tmp_path / "routes.json"
    p.write_text(json.dumps({"routes": ["sql", "tools"], "k": 2, "shares": {}}))
    fn = getattr(m, "load_routed", None) or getattr(m, "routed_domains")
    assert fn("g3", str(p)) == ["sql", "tools"]
    assert fn("4") == ["sql", "tools"]
    assert fn("17") == ["code", "sql", "tools"]
    # order preserved as written, not DOMAINS6-sorted beyond file order
    p.write_text(json.dumps({"routes": ["tools", "sql"]}))
    assert fn("g3", str(p)) == ["tools", "sql"]


# ---------- pilot sampling ----------

def _rows():
    rows = []
    for d in DOMAINS6:
        for i in range(20):
            # ids deliberately unsorted in file order (reverse)
            rows.append({"id": f"{d}-{19 - i:02d}", "domain": d,
                         "messages": [{"role": "user", "content": f"prompt {d} {i}"}]})
    return rows


def test_pilot_stratified_counts_and_remainder_order():
    m = load_distill()
    fn = getattr(m, "pilot_sample", None) or getattr(m, "stratified_pilot")
    rows = _rows()
    s = fn(rows, 500 // 50)  # N=10: floor 1 each + remainder 4 -> math,code,sql,tools get +1
    # use explicit N checks below instead
    s10 = fn(rows, 10)
    from collections import Counter
    c = Counter(r["domain"] for r in s10)
    assert [c[d] for d in DOMAINS6] == [2, 2, 2, 2, 1, 1]
    s5 = fn(rows, 5)
    c5 = Counter(r["domain"] for r in s5)
    assert [c5.get(d, 0) for d in DOMAINS6] == [1, 1, 1, 1, 1, 0]
    s6 = fn(rows, 6)
    assert [Counter(r["domain"] for r in s6)[d] for d in DOMAINS6] == [1] * 6
    assert len(s10) == 10 and len(s5) == 5


def test_pilot_deterministic_sorted_by_id():
    m = load_distill()
    fn = getattr(m, "pilot_sample", None) or getattr(m, "stratified_pilot")
    rows = _rows()
    a = fn(rows, 12)
    b = fn(list(reversed(rows)), 12)
    # sampling pools are sorted by id before drawing with Random(20261127),
    # so input file order must not change the result
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert a == fn(rows, 12)


def test_pilot_report_stop_thresholds():
    m = load_distill()
    fn = getattr(m, "pilot_report", None) or getattr(m, "compute_pilot_report")
    rows = [{"id": f"{d}-{i}", "domain": d} for d in DOMAINS6 for i in range(10)]

    def ans(rows_, drop_ids):
        return {r["id"]: ({"id": r["id"], "teacher": "base", "finish": "length", "output": "x"}
                           if r["id"] in drop_ids else
                           {"id": r["id"], "teacher": "base", "finish": "stop", "output": "ok"})
                for r in rows_}

    rep = fn(rows, ans(rows, set()))
    assert rep["overall"] == {"n": 60, "dropped": 0, "drop_rate": 0.0}
    assert rep["stop"] is False
    assert rep["domains"]["sql"] == {"n": 10, "dropped": 0, "drop_rate": 0.0}
    # >5% overall (4/60) -> stop even if no domain >10% spread out
    rep = fn(rows, ans(rows, {"math-0", "code-0", "sql-0", "tools-0"}))
    assert rep["overall"]["dropped"] == 4 and rep["stop"] is True
    # exactly 5% overall (3/60) and no domain >10% -> no stop
    rep = fn(rows, ans(rows, {"math-0", "code-0", "sql-0"}))
    assert rep["overall"]["drop_rate"] == pytest.approx(0.05) and rep["stop"] is False
    # one domain >10% (2/10) -> stop even though overall low
    rep = fn(rows, ans(rows, {"sql-0", "sql-1"}))
    assert rep["domains"]["sql"]["drop_rate"] == pytest.approx(0.2) and rep["stop"] is True
    # empty output and error count as dropped
    a2 = ans(rows, set())
    a2["math-0"] = {"id": "math-0", "teacher": "base", "finish": "stop", "output": "  "}
    a2["math-1"] = {"id": "math-1", "teacher": "base", "finish": "error", "output": ""}
    rep = fn(rows, a2)
    assert rep["domains"]["math"]["dropped"] == 2


# ---------- pilot end-to-end (tmp only, fake teacher) ----------

def _write_pooled(tmp_path, rows):
    p = tmp_path / "pooled.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _fake_chat_factory(drop_domains=()):
    def fake(ep, model, user, **kw):
        # model may be prefixed; domain prompts carry domain in a fake marker via user text
        if any(f"prompt {d} " in user for d in drop_domains):
            return "", "length"
        return "answer", "stop"
    return fake


def test_pilot_writes_partial_and_report_no_assembly(tmp_path, monkeypatch, capsys):
    m = load_distill()
    rows = _rows()
    # keep n_tokens in some rows to ensure assembly stripping is not pilot's concern
    pooled = _write_pooled(tmp_path, rows)
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql", "tools"]}))
    out = tmp_path / "g3.jsonl"
    pilot_json = tmp_path / "g3.pilot.json"
    monkeypatch.setattr(m, "chat", _fake_chat_factory())
    rc = m.main(["--endpoint", "http://x.invalid:8695", "--size", "g3",
                 "--routes", str(routes), "--pooled", str(pooled),
                 "--out", str(out), "--pilot", "12", "--pilot-out", str(pilot_json),
                 "--workers", "4"])
    assert rc == 0
    assert not out.exists()  # pilot never assembles
    partial = Path(str(out) + ".pilot.partial")
    assert partial.exists()
    recs = [json.loads(l) for l in partial.read_text().splitlines() if l.strip()]
    assert len(recs) == 12
    rep = json.loads(pilot_json.read_text())
    assert rep["overall"]["n"] == 12 and rep["overall"]["dropped"] == 0 and rep["stop"] is False
    assert rep["domains"]["math"]["n"] == 2
    assert "stop" in capsys.readouterr().out


def test_pilot_stop_exits_2(tmp_path, monkeypatch):
    m = load_distill()
    rows = _rows()
    pooled = _write_pooled(tmp_path, rows)
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql"]}))
    out = tmp_path / "g3.jsonl"
    pilot_json = tmp_path / "g3.pilot.json"
    # drop everything in sql: sql has 2 of 12 in pilot -> domain rate 1.0 -> stop
    monkeypatch.setattr(m, "chat", _fake_chat_factory(drop_domains=("sql",)))
    rc = m.main(["--endpoint", "http://x.invalid:8695", "--size", "g3",
                 "--routes", str(routes), "--pooled", str(pooled),
                 "--out", str(out), "--pilot", "12", "--pilot-out", str(pilot_json),
                 "--workers", "4"])
    assert rc == 2
    rep = json.loads(pilot_json.read_text())
    assert rep["stop"] is True and rep["domains"]["sql"]["dropped"] == 2
    assert not out.exists()


def test_full_g3_assembles_and_reuses_pilot_partial(tmp_path, monkeypatch):
    m = load_distill()
    # tiny pooled: 6 rows, one per domain
    rows = [{"id": f"{d}-0", "domain": d, "n_tokens": 3,
             "messages": [{"role": "user", "content": f"prompt {d} 0"}]} for d in DOMAINS6]
    pooled = _write_pooled(tmp_path, rows)
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql"]}))
    out = tmp_path / "g3.jsonl"
    pilot_json = tmp_path / "g3.pilot.json"
    monkeypatch.setattr(m, "chat", _fake_chat_factory())
    rc = m.main(["--endpoint", "http://x.invalid:8695", "--size", "g3",
                 "--routes", str(routes), "--pooled", str(pooled),
                 "--out", str(out), "--pilot", "6", "--pilot-out", str(pilot_json),
                 "--workers", "2"])
    assert rc == 0 and not out.exists()
    # full run reuses pilot partial (chat must not be called again for those ids)
    calls = []
    monkeypatch.setattr(m, "chat", lambda *a, **k: (calls.append(a), ("answer", "stop"))[1])
    rc = m.main(["--endpoint", "http://x.invalid:8695", "--size", "g3",
                 "--routes", str(routes), "--pooled", str(pooled),
                 "--out", str(out), "--workers", "2"])
    assert rc == 0 and calls == []
    got = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(got) == 6
    assert all("n_tokens" not in r for r in got)
    by_id = {r["id"]: r for r in got}
    assert by_id["sql-0"]["teacher"] == "sql"
    assert by_id["math-0"]["teacher"] == "base"
    assert by_id["sql-0"]["messages"][1] == {"role": "assistant", "content": "answer"}


def test_router_mode_via_main_uses_prefixed_models(tmp_path, monkeypatch):
    m = load_distill()
    rows = [{"id": f"{d}-0", "domain": d,
             "messages": [{"role": "user", "content": f"prompt {d} 0"}]} for d in DOMAINS6]
    pooled = _write_pooled(tmp_path, rows)
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql"]}))
    out = tmp_path / "g3.jsonl"
    keyf = tmp_path / "key"
    keyf.write_text("sekrit\n")
    seen = []

    def fake(ep, model, user, **kw):
        seen.append((ep, model, kw))
        return "answer", "stop"

    monkeypatch.setattr(m, "chat", fake)
    rc = m.main(["--endpoint", "http://127.0.0.1:4001", "--size", "g3",
                 "--routes", str(routes), "--pooled", str(pooled), "--out", str(out),
                 "--api-key-file", str(keyf), "--model-prefix", "research-mom-v1-teacher-",
                 "--workers", "2"])
    assert rc == 0
    models = sorted(s[1] for s in seen)
    assert "research-mom-v1-teacher-sql" in models
    assert "research-mom-v1-teacher-base" in models
    assert all(s[2].get("api_key") == "sekrit" for s in seen)
    assert all(s[2].get("include_chat_template_kwargs") is False for s in seen)


# ---------- teacher server argv / routes ----------

def test_teacher_argv_partb_flags_and_lora_modules():
    t = load_teacher()
    a = t.argv("/models/hf/ibm-granite__granite-4.1-3b", ["sql", "tools"], "2e-4",
               "GPU-test-uuid", "mom-v1-teacher-8695", 8695)
    s = " ".join(a)
    assert "mom-lab:v1" in a and "VLLM_BATCH_INVARIANT=1" in a
    assert "device=GPU-test-uuid" in a and "CUDA_VISIBLE_DEVICES=GPU-test-uuid" in a
    assert a[a.index("--name") + 1] == "mom-v1-teacher-8695"
    assert "8695:8000" in a and "--shm-size" in a
    assert a[a.index("serve") + 1] == "/models/hf/ibm-granite__granite-4.1-3b"
    assert a[a.index("--served-model-name") + 1] == "base"
    assert a[a.index("--dtype") + 1] == "bfloat16"
    assert a[a.index("--max-model-len") + 1] == "8192"
    assert a[a.index("--gpu-memory-utilization") + 1] == "0.85"
    assert a[a.index("--seed") + 1] == "0"
    assert "--enable-lora" in a
    assert a[a.index("--max-lora-rank") + 1] == "16"
    assert a[a.index("--max-loras") + 1] == "2"
    assert "sql=/lab/runs/g3-lora16-sql-lr2e-4/adapter" in a
    assert "tools=/lab/runs/g3-lora16-tools-lr2e-4/adapter" in a
    assert "/lab/adapters" not in s


def test_teacher_argv_defaults_name_and_port():
    t = load_teacher()
    a = t.argv("/models/hf/ibm-granite__granite-4.1-3b", ["sql"], "2e-4", "GPU-x")
    assert a[a.index("--name") + 1] == "mom-v1-teacher-8695"
    assert "8695:8000" in a
    assert a[a.index("--max-loras") + 1] == "1"


def test_teacher_routes_yaml_router_entries():
    t = load_teacher()
    y = t.routes_yaml("research-mom-v1-teacher-", ["sql", "tools"])
    assert "research-mom-v1-teacher-base" in y and "hosted_vllm/base" in y
    assert "research-mom-v1-teacher-sql" in y and "hosted_vllm/sql" in y
    assert "research-mom-v1-teacher-tools" in y and "hosted_vllm/tools" in y
    assert "http://host-teacher.invalid:8695/v1" in y
    assert y.count("drop_params: false") == 3
    y2 = t.routes_yaml("research-mom-v1-teacher-", ["sql"], api_base="http://h.invalid:8695/v1")
    assert "http://h.invalid:8695/v1" in y2 and y2.count("model_name:") == 2


# ---------- Deviation 3: merged-checkpoint teacher ----------

def test_domain_filter_answers_only_that_routed_domain(tmp_path, monkeypatch):
    m = load_distill()
    rows = [{"id": f"{d}-{i}", "domain": d,
             "messages": [{"role": "user", "content": f"prompt {d} {i}"}]} for d in DOMAINS6 for i in range(2)]
    pooled = _write_pooled(tmp_path, rows)
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql", "tools"]}))
    seen = []
    monkeypatch.setattr(m, "chat", lambda ep, model, user, **kw: (seen.append((model, user)), ("a", "stop"))[1])
    m.main(["--endpoint", "http://x", "--size", "g3", "--routes", str(routes), "--pooled", str(pooled),
            "--out", str(tmp_path / "g3.jsonl"), "--only", "lora", "--domain", "sql", "--workers", "1"])
    assert sorted(u for _, u in seen) == ["prompt sql 0", "prompt sql 1"]
    assert {mo for mo, _ in seen} == {"sql"}


def test_domain_filter_rejects_unrouted_domain_for_lora(tmp_path):
    m = load_distill()
    pooled = _write_pooled(tmp_path, [{"id": "a", "domain": "math", "messages": [{"role": "user", "content": "x"}]}])
    routes = tmp_path / "routes.json"
    routes.write_text(json.dumps({"routes": ["sql"]}))
    with pytest.raises(SystemExit):
        m.main(["--endpoint", "http://x", "--size", "g3", "--routes", str(routes), "--pooled", str(pooled),
                "--out", str(tmp_path / "g3.jsonl"), "--only", "lora", "--domain", "math"])


def test_teacher_argv_merged_serves_run_root_without_lora():
    t = load_teacher()
    a = t.argv_merged("/lab/runs/g3-lora16-sql-lr4e-4", "sql", "GPU-test-uuid")
    assert "--enable-lora" not in a and "--lora-modules" not in a
    i = a.index("serve")
    assert a[i + 1] == "/lab/runs/g3-lora16-sql-lr4e-4"
    assert a[a.index("--served-model-name") + 1] == "sql"
    assert "VLLM_BATCH_INVARIANT=1" in a and "mom-lab:v1" in a and a[a.index("--max-model-len") + 1] == "8192"
    assert t.merged_model("sql", "4e-4") == "/lab/runs/g3-lora16-sql-lr4e-4"
