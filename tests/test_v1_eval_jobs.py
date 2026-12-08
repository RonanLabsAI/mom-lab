import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts/v1/eval_jobs.py"

def load():
    spec = importlib.util.spec_from_file_location("v1_eval_jobs", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_dev_jobs_file():
    m = load(); jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    names = [j["run"] for j in jobs]
    assert names[0] == "base-granite41-3b"
    assert names[1:4] == ["g3-pooled-lr1e-5", "g3-pooled-lr2e-5", "g3-pooled-lr5e-5"]
    assert names[4:10] == [f"g3-lora16-{d}-lr{lr}" for d in ("sql", "tools") for lr in ("1e-4", "2e-4", "4e-4")]
    # fix3 (speculative 2e-4, discarded) and fix4 (lr winner 4e-4): the four other domains' seed-0 adapters
    assert names[10:18] == [f"g3-lora16-{d}-lr{lr}" for lr in ("2e-4", "4e-4")
                            for d in ("math", "code", "translate", "general")]
    assert names[18:] == ["base-granite41-8b"]  # fix7: G8 dev for the H2-G prediction
    assert m.validate(jobs) == []
    base = jobs[0]
    assert base["model"] == "/models/hf/ibm-granite__granite-4.1-3b" and base["split"] == "dev"
    assert base["domains"] == "math,code,sql,tools,translate,general,mixed,para"
    assert base["route"] == "research-mom-v1-base-granite41-3b"

def test_adapter_generator_all_six():
    m = load(); jobs = m.adapter_jobs("2e-4")
    assert [j["run"] for j in jobs] == [f"g3-lora16-{d}-lr2e-4" for d in m.DOMAINS6]
    assert m.validate(jobs) == []
    assert all(j["model"] == f"/lab/runs/{j['run']}" for j in jobs)

def test_server_args_partb_flags_merged_and_lora():
    m = load(); jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    a = m.server_args(jobs[0], "GPU-test-uuid", "mom-v1-8694", 8694)
    assert "mom-lab:v1" in a and "VLLM_BATCH_INVARIANT=1" in a and "device=GPU-test-uuid" in a
    assert a[a.index("--dtype") + 1] == "bfloat16" and a[a.index("--max-model-len") + 1] == "8192"
    assert "--lora-modules" not in a and "151645" not in " ".join(a)
    lora_job = dict(jobs[0], run="g3-fp8-sql", served="g3-base-fp8",
                    model="/models/hf/ibm-granite__granite-4.1-3b-fp8",
                    lora="g3-lora16-sql-lr2e-4=/lab/runs/g3-lora16-sql-lr2e-4/adapter")
    b = m.server_args(lora_job, "GPU-test-uuid", "mom-v1-8694", 8694)
    assert b[b.index("--served-model-name") + 1] == "g3-base-fp8-base"  # Part B: base gets -base with LoRA
    assert "--enable-lora" in b and "g3-lora16-sql-lr2e-4=/lab/runs/g3-lora16-sql-lr2e-4/adapter" in b

def test_gen_args_go_via_router_not_vllm_port():
    m = load(); jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    a = m.gen_args(jobs[0], py="PY", wt=ROOT, router="http://127.0.0.1:4001/v1", keyfile="KEY")
    s = " ".join(a)
    assert "scripts/v1/v1_generate.py" in s and "http://127.0.0.1:4001/v1" in s
    assert "--model" in a and a[a.index("--model") + 1] == "research-mom-v1-base-granite41-3b"
    assert "--step" in a and a[a.index("--step") + 1] == "v1gen" and "--allow-test" not in a
    assert "--api-key-file" in a

def test_route_block_placeholder_host_and_drop_params():
    m = load(); jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    block = m.route_block(jobs, host="HOST.invalid", port=8694)
    assert "research-mom-v1-base-granite41-3b" in block and "http://HOST.invalid:8694/v1" in block
    assert block.count("drop_params: false") == len(jobs)
    assert "127.0.0.1:4001" not in block and "GPU-" not in block

def test_validate_rejects_and_stop_token():
    m = load(); jobs = m.read_jobs(ROOT / "configs/v1/dev_jobs.txt")
    bad = dict(jobs[0], maxtok="2048")
    assert any("4096" in x for x in m.validate([bad]))
    # split=test is now accepted (V1 test split); a bogus split is still rejected
    assert m.validate([dict(jobs[0], split="test")]) == []
    bad2 = dict(jobs[0], split="bogus")
    assert any("dev" in x or "test" in x for x in m.validate([bad2]))
    assert m.stop_token_ok({"eos_token_id": 100257}) and m.stop_token_ok({"eos_token_id": [100257, 0]})
    assert not m.stop_token_ok({"eos_token_id": 151645}) and not m.stop_token_ok({})
