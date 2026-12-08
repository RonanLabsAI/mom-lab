import importlib.util, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "v1" / "make_queues.py"

def load():
    spec = importlib.util.spec_from_file_location("make_queues", MOD)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

TPU = {"mixtures": {d: {"tokens_per_update_granite": 60000 + i} for i, d in
       enumerate(["pooled", "sql", "tools", "math", "code", "translate", "general"])}}

def arg(job, flag):
    a = job["args"]; return a[a.index(flag) + 1]

def test_format_lr():
    m = load()
    assert m.format_lr(2e-4) == "2e-4" and m.format_lr(1e-5) == "1e-5" and m.format_lr(5e-5) == "5e-5"
    assert m.format_lr(0.00025) == "2.5e-4"

def test_v1lr_jobs():
    m = load(); jobs = m.build_v1lr_jobs(TPU)
    names = [j["name"] for j in jobs]
    assert names[:3] == ["g3-pooled-lr1e-5", "g3-pooled-lr2e-5", "g3-pooled-lr5e-5"]
    assert "g3-lora16-sql-lr2e-4" in names and "g3-lora16-tools-lr4e-4" in names and len(jobs) == 9
    pooled = jobs[0]
    assert pooled["model"] == "/models/hf/ibm-granite__granite-4.1-3b"
    assert pooled["prefer"] == []
    assert pooled["data"] == ["data/mixtures/N14M/pooled.jsonl"]
    assert arg(pooled, "--tokens-per-update") == str(TPU["mixtures"]["pooled"]["tokens_per_update_granite"])
    assert "--grad-ckpt" in pooled["args"]
    lora = [j for j in jobs if j["name"] == "g3-lora16-sql-lr2e-4"][0]
    assert lora["data"] == ["data/mixtures/N14M/spec/sql.jsonl"]
    assert arg(lora, "--lora-rank") == "16"
    assert arg(lora, "--tokens-per-update") == str(TPU["mixtures"]["sql"]["tokens_per_update_granite"])

def test_v1lora0_other_four():
    m = load(); jobs = m.build_v1lora0_jobs(TPU, 2e-4)
    assert [j["name"] for j in jobs] == ["g3-lora16-math-lr2e-4", "g3-lora16-code-lr2e-4",
                                         "g3-lora16-translate-lr2e-4", "g3-lora16-general-lr2e-4"]

def test_write_queues_and_missing_tpu(tmp_path):
    m = load()
    tpu = tmp_path / "tpu.json"; tpu.write_text(json.dumps(TPU))
    out = tmp_path / "q"
    assert m.write_queues(tpu, out) == 0
    assert (out / "v1lr.jsonl").exists() and not (out / "v1lora0.jsonl").exists()
    assert m.write_queues(tpu, out, lora_lr=2e-4) == 0 and (out / "v1lora0.jsonl").exists()
    out2 = tmp_path / "q2"
    p = subprocess.run([sys.executable, str(MOD), "--tpu", str(tmp_path / "nope.json"), "--out-dir", str(out2)],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "tpu" in (p.stderr + p.stdout).lower()
    assert not (out2 / "v1lr.jsonl").exists()
