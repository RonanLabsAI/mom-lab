"""Job list, servers and requests match the card (configs/addendum/addendum_jobs.txt, scripts/addendum/jobs.py)."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jobs", ROOT / "scripts/addendum/jobs.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)
JOBS = J.read_jobs(ROOT / "configs/addendum/addendum_jobs.txt")
BY = {j["run"]: j for j in JOBS}
UUID = "GPU-00000000-0000-0000-0000-2cd434a6b8f5"

B1 = ["gate-qwen3-4b-zs-free", "gate-qwen3-4b-fs-free", "gate-qwen3-4b-zs-schema", "gate-qwen3-4b-fs-schema",
      "gate-qwen3-4b-fsthink-schema-s0", "gate-qwen3-4b-think-schema-s0", "gate-qwen3-4b-fsthink-free-s0"]
B2 = ["sql-qwen3-4b-grammar", "sql-qwen3-4b-execguided", "sql-qwen3-8b-grammar", "sql-qwen3-8b-execguided"] + \
     [f"sql-4blib-{x}{s}" for x in ("grammar", "execguided") for s in ("", "-s1", "-s2")]
B4 = ["rules-qwen3-4b-zs-schema", "rules-qwen3-8b-zs-schema", "rules-qwen3-32b-zs-schema",
      "rules-qwen3-32b-think-schema-s0"]


def test_validates():
    assert J.validate(JOBS) == []


def test_arms_present():
    names = set(BY)
    assert set(B1) <= names and set(B2) <= names and set(B4) <= names
    b3 = {r for r in names if r.startswith("b3-")}
    assert b3 == {f"b3-qwen3-{m}-{a}-{s}" for m in ("4b", "8b") for a in ("fs5", "think-s0")
                  for s in ("core", "para2", "spider", "bfcl")}
    assert [j["run"] for j in JOBS if j["block"] == "B1"] == B1[:4] + B1[4:]  # B1 order in the file


def test_parity_control_runs_first_and_matches_part_c():
    gen = [j for j in JOBS if j["kind"] == "gen"]
    assert gen[0]["run"] == "gate-qwen3-4b-zs-free"
    j = gen[0]
    assert (j["root"], j["schema"], j["think"], j["maxtok"]) == ("data_partd_c", "0", "0", "4096")


def test_b1_arms_as_card():
    want = {"gate-qwen3-4b-zs-free": ("data_partd_c", "0", "0", "1"),
            "gate-qwen3-4b-fs-free": ("data_partd_f", "0", "0", "0"),
            "gate-qwen3-4b-zs-schema": ("data_gate_zs", "1", "0", "1"),
            "gate-qwen3-4b-fs-schema": ("data_gate_fs", "1", "0", "0"),
            "gate-qwen3-4b-fsthink-schema-s0": ("data_gate_fs", "1", "1", "0"),
            "gate-qwen3-4b-think-schema-s0": ("data_gate_zs", "1", "1", "1"),
            "gate-qwen3-4b-fsthink-free-s0": ("data_partd_f", "0", "1", "0")}
    for r, (root, schema, think, zs) in want.items():
        j = BY[r]
        assert (j["root"], j["schema"], j["think"], j["zs"]) == (root, schema, think, zs), r
        assert j["model"] == "/models/hf/Qwen__Qwen3-4B"


def test_b4_arms_as_card():
    for r in B4:
        j = BY[r]
        assert j["root"] == "data_addendum/b4_rules" and j["schema"] == "1" and j["zs"] == "1"
    assert BY["rules-qwen3-32b-think-schema-s0"]["think"] == "1"
    assert all(BY[r]["think"] == "0" for r in B4[:3])


def test_b2_select_inputs_and_lora():
    for j in JOBS:
        if j["kind"] == "select":
            g, s = j["from"].split(",")
            assert g.replace("greedy", "") == s.replace("samples", "")
            assert BY[g]["n"] == "1" and BY[s]["n"] == "5" and BY[g]["route"] == BY[s]["route"]
    for s, i in (("", 0), ("-s1", 1), ("-s2", 2)):
        j = BY[f"sql-4blib-grammar{s}"]
        assert j["route"] == f"research-mom-add-qwen3-4b-sql-s{i}" and j["grammar"] == "1"
        assert j["lora"] == "pt4-lora16-sql-lr2e-4,pt4-lora16-sql-lr2e-4-s1,pt4-lora16-sql-lr2e-4-s2"
    for j in JOBS:
        if j["block"] == "B2" and j["kind"] == "gen":
            assert j["root"] == "data_partd" and j["benchmarks"] == "bird_dev" and j["smoke"] == "data_addendum/b2_dev"


def test_server_matches_gate_flags():
    j = BY["gate-qwen3-4b-zs-schema"]
    a = J.server_args(j, UUID, "mom-add-8692", 8692)
    s = " ".join(a)
    for flag in ("-e VLLM_BATCH_INVARIANT=1", f"--gpus device={UUID}", f"CUDA_VISIBLE_DEVICES={UUID}",
                 "--dtype bfloat16", "--max-model-len 32768", "--gpu-memory-utilization 0.85", "--seed 0",
                 J.IMAGE):
        assert flag in s
    so = json.loads(a[a.index("--structured-outputs-config") + 1])
    assert so == {"backend": "xgrammar", "enable_in_reasoning": False}
    assert "--reasoning-parser" not in a and "--enable-lora" not in a
    t = J.server_args(BY["gate-qwen3-4b-think-schema-s0"], UUID, "n", 1)
    assert t[t.index("--reasoning-parser") + 1] == "qwen3"


def test_gate_image_unchanged():
    gate = (ROOT / "scripts/gate/run_gate.py").read_text()
    assert f'IMAGE = "{J.IMAGE}"' in gate


def test_lora_server():
    a = J.server_args(BY["sql-4blib-grammar-s1"], UUID, "n", 1)
    i = a.index("--lora-modules")
    assert a[i + 1:i + 4] == [f"pt4-lora16-sql-lr2e-4{s}=/lab/adapters/pt4-lora16-sql-lr2e-4{s}"
                              for s in ("", "-s1", "-s2")]
    assert "--enable-lora" in a and a[a.index("--max-lora-rank") + 1] == "16"
    cmd = J.server_cmd(BY["sql-4blib-grammar-s1"], UUID, "n", 1)
    assert "-v $HOME/mom-lab/adapters:/lab/adapters:ro" in cmd


def test_gen_args():
    kw = dict(py="py", wt=ROOT, main=Path("/M"), router="http://r/v1", keyfile="k", smoke=False)
    a = J.gen_args(BY["gate-qwen3-4b-think-schema-s0"], **kw)
    assert a[a.index("--step") + 1] == "addB1" and "--allow-test" in a and "--thinking" in a
    assert a[a.index("--schema") + 1].endswith("configs/gate/metar_schema.json")
    assert [a[a.index(k) + 1] for k in ("--temperature", "--top-p", "--top-k", "--seed")] == ["0.6", "0.95", "20", "0"]
    s = J.gen_args(BY["sql-qwen3-8b-samples"], **kw)
    assert s[s.index("--n") + 1] == "5" and "--thinking" not in s and "--temperature" in s
    assert s[s.index("--data-root") + 1] == "/M/data_partd"
    g = J.gen_args(BY["sql-qwen3-8b-grammar"], **dict(kw, smoke=True, limit=30), grammar_suffix=".strict.ebnf")
    assert g[g.index("--split") + 1] == "dev" and "--allow-test" not in g and g[g.index("--limit") + 1] == "30"
    assert g[g.index("--grammar-suffix") + 1] == ".strict.ebnf"
    assert g[g.index("--data-root") + 1] == str(ROOT / "data_addendum/b2_dev")
    assert "--temperature" not in g  # greedy
    f = J.gen_args(BY["b3-qwen3-4b-fs5-core"], **kw)
    assert f[f.index("--max-tokens-override") + 1] == "4096" and "--temperature" not in f


def test_routes_documented_with_drop_params_false():
    y = (ROOT / "docs/addendum/litellm-routes.yaml").read_text()
    for r in {j["route"] for j in JOBS if j["kind"] == "gen"}:
        line = next(l for l in y.splitlines() if f"model_name: {r}" in l)
        nxt = y.splitlines()[y.splitlines().index(line) + 1]
        assert "drop_params: false" in nxt and ":8692/v1" in nxt
    for i, s in enumerate(("", "-s1", "-s2")):
        assert f"research-mom-add-qwen3-4b-sql-s{i}\n  litellm_params: {{model: hosted_vllm/pt4-lora16-sql-lr2e-4{s}," in y


def test_worktree_roots_exist():
    for j in JOBS:
        for k in ("root", "smoke"):
            r = j.get(k, "none")
            if r.startswith(("data_gate", "data_addendum")):
                assert (ROOT / r).exists(), (j["run"], r)


def test_no_production_router():
    src = (ROOT / "scripts/addendum/run_addendum.py").read_text()
    assert 'ROUTER = "http://127.0.0.1:4001/v1"' in src and ":4000" not in re.sub(r"#.*", "", src)
