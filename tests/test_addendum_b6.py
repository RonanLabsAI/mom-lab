"""Amendment 2 (block B6): the library's own adapters with thinking, all three training seeds, two arms
(b6- switch: the adapter with thinking on; b6t- two-stage: the untouched 4B thinks, the adapter answers)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jobs", ROOT / "scripts/addendum/jobs.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)
B6 = J.read_jobs(ROOT / "configs/addendum/addendum_jobs_b6.txt")
MAIN = {j["run"]: j for j in J.read_jobs(ROOT / "configs/addendum/addendum_jobs.txt")}
SEEDS = ["", "-s1", "-s2"]
CELLS = {("sql", "core"), ("sql", "para2"), ("sql", "spider"), ("tools", "core"), ("tools", "para2"),
         ("tools", "bfcl"), ("metar", "metar")}
HOST = {"L": "host-3cc546d0.invalid", "R": "host-7e1b52a9.invalid"}


def dom_of(j):
    return j["run"].split("-")[1]


def set_of(j):
    return j["run"].rsplit("-", 1)[1]


def test_validates():
    assert J.validate(B6) == []
    assert J.validate(list(MAIN.values())) == []


def test_every_cell_has_three_adapter_seeds_in_both_arms():
    assert len(B6) == 42
    assert {(dom_of(j), set_of(j)) for j in B6} == CELLS
    for dom, setn in CELLS:
        for two in (False, True):
            for s in SEEDS:
                run = f"b6t-{dom}{s}-{setn}" if two else f"b6-{dom}{s}-think-{setn}"
                j = next(x for x in B6 if x["run"] == run)
                ad = f"pt4-lora16-{dom}-lr2e-4"
                assert j["lora"] == ",".join(ad + x for x in SEEDS)
                assert j["route"] == f"research-mom-addT-{dom}-" + ("s0" if s == "" else s[1:])
                assert J.is_on(j, "twostage") == two
                if two:
                    assert j["base_route"] == f"research-mom-addT-base-{j['lane']}"
                    assert j["s1cache"] == f"b6s1-{j['lane']}-{setn}"


def test_lanes_and_thinking_settings_match_b3():
    b3 = MAIN["b3-qwen3-4b-think-s0-core"]
    for j in B6:
        assert j["lane"] == ("L" if dom_of(j) == "sql" else "R")
        for k in ("think", "maxtok", "temp", "top_p", "top_k", "gseed", "rparser", "mml", "model", "served", "n"):
            assert j[k] == b3[k], (j["run"], k)
        assert j["schema"] == "0" and j["grammar"] == "0"


def test_prompts_are_the_librarys_own():
    for j in B6:
        setn = set_of(j)
        assert j["root"] == ("data_partd_c" if setn == "metar" else f"data_addendum/b3/{setn}/zs")


def test_one_smoke_per_adapter_domain_and_arm():
    sm = sorted(j["run"] for j in B6 if j["smoke"] != "none")
    assert sm == ["b6-metar-think-metar", "b6-sql-think-core", "b6-tools-think-core",
                  "b6t-metar-metar", "b6t-sql-core", "b6t-tools-core"]


def test_routes_documented_on_the_right_host():
    y = (ROOT / "docs/addendum/litellm-routes.yaml").read_text()
    block = y.split("# >>> research-mom-addT ", 1)[1].split("# <<< research-mom-addT", 1)[0]
    lines = block.splitlines()

    def nxt(name):
        line = next(l for l in lines if f"model_name: {name}" in l)
        return lines[lines.index(line) + 1]

    for j in B6:
        sd = j["route"].rsplit("-", 1)[1]
        ad = j["lora"].split(",")[int(sd[1])]
        n = nxt(j["route"])
        assert f"hosted_vllm/{ad}," in n and HOST[j["lane"]] in n and "drop_params: false" in n
    for lane in ("L", "R"):
        n = nxt(f"research-mom-addT-base-{lane}")
        assert "hosted_vllm/qwen3-4b," in n and HOST[lane] in n and "drop_params: false" in n


def test_gen_args_two_stage_and_fallback():
    j = next(x for x in B6 if x["run"] == "b6t-tools-s2-bfcl")
    a = J.gen_args(j, py="py", wt=Path("/W"), main=Path("/M"), router="http://r/v1", keyfile="k", smoke=False)
    assert "--reasoning-fallback" in a and a[a.index("--two-stage-base") + 1] == "research-mom-addT-base-R"
    assert a[a.index("--stage1-cache") + 1] == "/W/results/addB6/_stage1/b6s1-R-bfcl"
    assert a[a.index("--model") + 1] == "research-mom-addT-tools-s2" and "--thinking" in a
    j = next(x for x in B6 if x["run"] == "b6-sql-think-core")
    a = J.gen_args(j, py="py", wt=Path("/W"), main=Path("/M"), router="http://r/v1", keyfile="k", smoke=True)
    assert "--reasoning-fallback" in a and "--two-stage-base" not in a
    a = J.gen_args(MAIN["b3-qwen3-4b-think-s0-core"], py="py", wt=Path("/W"), main=Path("/M"), router="r",
                   keyfile="k", smoke=False)
    assert "--reasoning-fallback" not in a


def test_record_fallback_and_stage2_payload():
    spec2 = importlib.util.spec_from_file_location("ag", ROOT / "scripts/addendum/addendum_generate.py")
    AG = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(AG)
    d = {"choices": [{"message": {"content": None, "reasoning_content": "SELECT 1"}, "finish_reason": "stop"}],
         "usage": {"completion_tokens": 5, "prompt_tokens": 9}}
    r0 = AG.record("x", d, 0.1)
    assert r0["output"] == "" and "think_block" not in r0  # default: B1-B5 behaviour unchanged
    r = AG.record("x", d, 0.1, reasoning_fallback=True)
    assert r["output"] == "SELECT 1" and r["think_block"] is False
    d2 = {"choices": [{"message": {"content": "A", "reasoning_content": "R"}, "finish_reason": "stop"}], "usage": {}}
    r2 = AG.record("x", d2, 0.1, reasoning_fallback=True)
    assert r2["output"] == "A" and r2["think_block"] is True
    p = AG.stage2_payload({"messages": [{"role": "user", "content": "q"}]}, "ad", "  why  ")
    assert p["messages"][-1] == {"role": "assistant", "content": "<think>\nwhy\n</think>\n\n"}
    assert p["continue_final_message"] and p["add_generation_prompt"] is False
    assert p["temperature"] == 0.0 and p["seed"] == 0 and p["max_tokens"] == 4096 and p["model"] == "ad"
