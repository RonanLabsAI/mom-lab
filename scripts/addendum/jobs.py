"""Job list, server and request construction for the addendum queue (preregs/2026-11-26-addendum-baselines.md).

Pure functions (no ssh, no network) so tests/test_addendum_jobs.py can check every arm's request and server against
the card. scripts/addendum/run_addendum.py does the I/O.

configs/addendum/addendum_jobs.txt, one job per line, key=value:
  block      B1 | B2 | B3 | B4
  run        run id (results/<step>/<run>/...), step = add<block> (smoke: add<block>-smoke)
  kind       gen (a model call) | select (B2 exec-guided selection on CPU from two gen runs: from=<greedy>,<samples>)
  route      LiteLLM research route name; served = vLLM --served-model-name of the base model
  model      /models/hf/... base checkpoint; lora = comma list of adapter names served from /lab/adapters/<name>
  root       data root (data_gate_* and data_addendum/* in this worktree, data_partd_* / data_partd in MOM_MAIN)
  domains, benchmarks   passed to harness_d.generate
  schema=1   METAR schema v1 (response_format);  grammar=1  per-db SQL EBNF (structured_outputs.grammar)
  n          completions per request (5 for the exec-guided samples, else 1)
  think=1    Qwen3 thinking (then temp/top_p/top_k/gseed and a reasoning-parser server)
  maxtok, mml   max new tokens, --max-model-len
  zs=1       zero-shot METAR arm: a lost null branch in the smoke is recorded and scored as errors, not a stop
  smoke      data root for the dev smoke (first 30 items) or "none"
  B6 only (amendment 2, configs/addendum/addendum_jobs_b6.txt): lane = L (Station LEFT) | R (Station RIGHT);
  twostage=1 (run ids b6t-): base_route = stage-1 route, s1cache = stage-1 cache name under results/<step>/_stage1/
  B5 only (amendment 1, configs/addendum/addendum_jobs_b5.txt): src = the B1-B4 job it copies; gseed=1 on the seed-1
  arms (run ids r-...-g1); greedy = the greedy run whose output the smoke compares the n=5 samples with
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path

IMAGE = "vllm/vllm-openai:nightly-af7f9488c2210d67e1033ecdc845b087ee7fe92b"
SAMPLING = {"temp": "0.6", "top_p": "0.95", "top_k": "20", "gseed": "0"}  # gate thinking settings
REQUIRED = {"block", "run", "kind"}


def read_jobs(path: Path) -> list[dict]:
    jobs = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            j = dict(kv.split("=", 1) for kv in line.split())
            missing = REQUIRED - set(j)
            if missing:
                raise ValueError(f"job line lacks {missing}: {line}")
            jobs.append(j)
    runs = [j["run"] for j in jobs]
    if len(runs) != len(set(runs)):
        raise ValueError("duplicate run ids in the job list")
    return jobs


def step(j: dict, smoke: bool = False) -> str:
    return f"add{j['block']}" + ("-smoke" if smoke else "")


def data_root(j: dict, wt: Path, main: Path, smoke: bool = False) -> Path:
    r = j["smoke"] if smoke else j["root"]
    return wt / r if r.startswith(("data_gate", "data_addendum")) else main / r


def is_on(j, k):
    return j.get(k, "0") == "1"


def server_key(j: dict, ws_strict: bool = False) -> tuple:
    return (j["model"], j["served"], j["mml"], j.get("rparser", ""), j.get("lora", ""), ws_strict)


def server_args(j: dict, gpu_uuid: str, name: str, port: int) -> list[str]:
    """docker run argv for the job's server: the gate's flags (card "Serving"), plus LoRA modules when lora= is set."""
    so = {"backend": "xgrammar", "enable_in_reasoning": False}
    a = ["docker", "run", "-d", "--name", name, "-e", "VLLM_BATCH_INVARIANT=1", "--gpus", f"device={gpu_uuid}",
         "-e", f"CUDA_VISIBLE_DEVICES={gpu_uuid}", "--shm-size", "16g", "-p", f"{port}:8000",
         "-v", "/models/hf:/models/hf:ro"]
    if j.get("lora"):
        a += ["-v", "$HOME/mom-lab/adapters:/lab/adapters:ro"]
    a += ["--entrypoint", "vllm", IMAGE, "serve", j["model"], "--served-model-name", j["served"],
          "--dtype", "bfloat16", "--max-model-len", j["mml"], "--gpu-memory-utilization", "0.85", "--seed", "0",
          "--structured-outputs-config", json.dumps(so, separators=(",", ":"))]
    if j.get("rparser"):
        a += ["--reasoning-parser", j["rparser"]]
    if j.get("lora"):
        mods = [f"{n}=/lab/adapters/{n}" for n in j["lora"].split(",")]
        a += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1", "--lora-modules", *mods]
    return a


def server_cmd(j, gpu_uuid, name, port) -> str:
    # $HOME must expand on the Station, so that one token is left unquoted
    return " ".join(x if x.startswith("$HOME/") else shlex.quote(x) for x in server_args(j, gpu_uuid, name, port))


def gen_args(j: dict, *, py: str, wt: Path, main: Path, router: str, keyfile: str, smoke: bool, limit=None,
             grammar_suffix: str = ".ebnf", hardware: str = "RTX PRO 6000 batch-invariant (Station LEFT)") -> list[str]:
    split = "dev" if smoke else "test"
    a = [py, "-P", "scripts/addendum/addendum_generate.py", "--endpoint", router, "--model", j["route"],
         "--api-key-file", keyfile, "--run-id", j["run"], "--step", step(j, smoke), "--split", split,
         "--data-root", str(data_root(j, wt, main, smoke)), "--results-root", str(wt / "results"),
         "--domains", j["domains"], "--concurrency", "128", "--max-tokens-override", j["maxtok"],
         "--timeout", "3600", "--hardware", hardware,
         "--revision", "vllm-0.30.1rc1.dev245+gaf7f9488c xgrammar-0.2.7"]
    if j.get("benchmarks"):
        a += ["--benchmarks", j["benchmarks"]]
    if split == "test":
        a.append("--allow-test")
    if limit:
        a += ["--limit", str(limit)]
    if is_on(j, "schema"):
        a += ["--schema", str(wt / "configs/gate/metar_schema.json")]
    if is_on(j, "grammar"):
        a += ["--grammar-dir", str(wt / "configs/addendum/sql_grammar"), "--grammar-suffix", grammar_suffix]
    n = int(j.get("n", "1"))
    if n > 1:
        a += ["--n", str(n)]
    if is_on(j, "think") or n > 1:
        a += ["--temperature", j["temp"], "--top-p", j["top_p"], "--top-k", j["top_k"], "--seed", j["gseed"]]
    if is_on(j, "think"):
        a.append("--thinking")
    if j["block"] == "B6":
        a.append("--reasoning-fallback")
        if is_on(j, "twostage"):
            a += ["--two-stage-base", j["base_route"],
                  "--stage1-cache", str(wt / "results" / step(j, smoke) / "_stage1" / j["s1cache"])]
    return a


def seed_of(j: dict) -> str:
    """Sampling seed the card allows for this job: 0, except the B5 seed-1 arms (amendment 1)."""
    return "1" if j["block"] == "B5" and "-g1" in j["run"] else "0"


def validate(jobs: list[dict]) -> list[str]:
    """Card invariants every job must satisfy; returns a list of violations (empty = OK)."""
    bad = []
    for j in jobs:
        r = j["run"]
        samp = dict(SAMPLING, gseed=seed_of(j))
        if j["kind"] == "select":
            if len(j.get("from", "").split(",")) != 2:
                bad.append(f"{r}: select needs from=<greedy>,<samples>")
            continue
        if j.get("mml") != "32768":
            bad.append(f"{r}: --max-model-len must be 32768 (gate)")
        if is_on(j, "think"):
            if j.get("maxtok") != "16384" or j.get("rparser") != "qwen3":
                bad.append(f"{r}: thinking arms use 16,384 new tokens and --reasoning-parser qwen3")
            if any(j.get(k) != v for k, v in samp.items()):
                bad.append(f"{r}: thinking sampling must be T 0.6, top_p 0.95, top_k 20, seed {samp['gseed']}")
        else:
            if j.get("maxtok") != "4096":
                bad.append(f"{r}: non-thinking arms use 4,096 new tokens")
            if j.get("rparser"):
                bad.append(f"{r}: non-thinking arms are served without a reasoning parser")
        if int(j.get("n", "1")) > 1:
            if int(j["n"]) != 5 or any(j.get(k) != v for k, v in samp.items()) or is_on(j, "think"):
                bad.append(f"{r}: exec-guided samples are n=5, T 0.6, top_p 0.95, top_k 20, seed {samp['gseed']}, "
                           "no thinking")
        if is_on(j, "schema") and is_on(j, "grammar"):
            bad.append(f"{r}: schema and grammar are exclusive")
        if is_on(j, "grammar") and j["block"] != "B2":
            bad.append(f"{r}: SQL grammar only in B2")
        if j["block"] == "B5" and not r.startswith("r-"):
            bad.append(f"{r}: B5 run ids start with r-")
        if j["block"] == "B6":
            two = is_on(j, "twostage")
            if not r.startswith("b6t-" if two else "b6-") or j.get("lane") not in ("L", "R"):
                bad.append(f"{r}: B6 run ids start with b6- (b6t- two-stage) and carry lane=L|R")
            if two and not (j.get("base_route", "").startswith("research-mom-addT-base-") and j.get("s1cache")):
                bad.append(f"{r}: two-stage jobs need base_route=research-mom-addT-base-* and s1cache=")
            if not (is_on(j, "think") and j.get("lora")):
                bad.append(f"{r}: B6 arms are adapter + thinking")
            if not j["route"].startswith("research-mom-addT-"):
                bad.append(f"{r}: B6 routes are research-mom-addT-*")
        elif j.get("lane"):
            bad.append(f"{r}: lane= is a B6 key")
    return bad
