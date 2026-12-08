"""Job list, server and request construction for V1 dev evaluation (stage eval).

Pure functions (no ssh, no network): scripts/v1/run_eval.py does the I/O.
Serving keeps Part B's station stack (scripts/evalq.py evaluate_station):
image mom-lab:v1, VLLM_BATCH_INVARIANT=1, bf16, 8192, gpu-mem 0.85, seed 0.
Requests go only through the research router via scripts/v1/v1_generate.py.
Scored LoRA runs are served as merged checkpoints (train.py saves a merged
copy at the run root, as Part B); lora= is only for smoke/FP8 multi-adapter
serving. Granite needs no generation_config patch: eos already 100257.

configs/v1/dev_jobs.txt, one job per line, key=value:
  run, route (research-mom-v1-<run>), served, model, split=dev, domains,
  maxtok=4096, mml=8192, optional lora=<name>=<adapter path>[,...]
configs/v1/test_jobs.txt: same format with split=test, plus optional
  secondary=1 on the secondary all-six-adapter arm lines.

usage: python3 scripts/v1/eval_jobs.py adapters --lora-lr 2e-4 [--out PATH]
       python3 scripts/v1/eval_jobs.py test-jobs [--routes P] [--out configs/v1/test_jobs.txt]
       python3 scripts/v1/eval_jobs.py routes --host HOST.invalid [--port 8694] [--jobs P]
       python3 scripts/v1/eval_jobs.py validate [--jobs P]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "mom-lab:v1"  # Part B station image; NOT the gate/addendum nightly image
ROUTER = "http://127.0.0.1:4001/v1"
ROUTE_TAG = "research-mom-v1"
DOMAINS6 = ["math", "code", "sql", "tools", "translate", "general"]
DEV_DOMAINS = "math,code,sql,tools,translate,general,mixed,para"
STEP = "v1gen"
TEST_STEP = "v1test"
SEEDS = ["", "-s1", "-s2"]
BASE_3B = "/models/hf/ibm-granite__granite-4.1-3b"
BASE_8B = "/models/hf/ibm-granite__granite-4.1-8b"
GRANITE_EOS = 100257
REQUIRED = {"run", "route", "served", "model", "split", "domains", "maxtok", "mml"}


def format_lr(lr) -> str:
    s = f"{float(lr):.10e}"
    mant, exp = s.split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


def read_jobs(path) -> list[dict]:
    jobs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            j = dict(kv.split("=", 1) for kv in line.split())
            missing = REQUIRED - set(j)
            if missing:
                raise ValueError(f"job line lacks {sorted(missing)}: {line}")
            jobs.append(j)
    runs = [j["run"] for j in jobs]
    if len(runs) != len(set(runs)):
        raise ValueError("duplicate run ids in the job list")
    return jobs


def _job(run, model, split="dev"):
    return {"run": run, "route": f"{ROUTE_TAG}-{run}", "served": run, "model": model,
            "split": split, "domains": DEV_DOMAINS, "maxtok": "4096", "mml": "8192"}


def adapter_jobs(lora_lr) -> list[dict]:
    """The six seed-0 adapter dev jobs at the chosen LoRA lr (card change 6)."""
    lr = format_lr(lora_lr)
    return [_job(f"g3-lora16-{d}-lr{lr}", f"/lab/runs/g3-lora16-{d}-lr{lr}") for d in DOMAINS6]


def _lr_of_run(run: str) -> str:
    m = re.search(r"-lr([^/]+)$", run)
    if not m:
        raise ValueError(f"run name has no -lr<lr> suffix: {run}")
    return m.group(1)


def test_jobs(routes_cfg=None) -> list[dict]:
    """Test-split jobs from routes.json (card Arms; primary first, then secondary all6).

    routes_cfg is the parsed configs/v1/routes.json dict (or a path to it);
    with no argument the real configs/v1/routes.json is read.
    Primary: G3/G8 bases, routed-domain library adapters x3 seeds, pooled x3,
    distilled x3 (pooled lr). Secondary (secondary=1): non-routed domains'
    adapters x3 seeds. All split=test, merged checkpoints at /lab/runs/<run>.
    """
    if routes_cfg is None:
        routes_cfg = ROOT / "configs/v1/routes.json"
    if isinstance(routes_cfg, (str, Path)):
        routes_cfg = json.loads(Path(routes_cfg).read_text(encoding="utf-8"))
    lora_lr = str(routes_cfg["lora_lr"])
    # routes.json stores the lr already in run-name form (e.g. "4e-4"); keep verbatim.
    try:
        lora_lr = format_lr(lora_lr)
    except (TypeError, ValueError):
        pass
    routed = list(routes_cfg["routes"])
    pooled_run = str(routes_cfg["pooled"])
    pooled_lr = _lr_of_run(pooled_run)
    jobs = [_job("base-granite41-3b", BASE_3B, split="test"),
            _job("base-granite41-8b", BASE_8B, split="test")]
    for d in routed:
        for s in SEEDS:
            run = f"g3-lora16-{d}-lr{lora_lr}{s}"
            jobs.append(_job(run, f"/lab/runs/{run}", split="test"))
    for s in SEEDS:
        run = f"{pooled_run}{s}"
        jobs.append(_job(run, f"/lab/runs/{run}", split="test"))
    for s in SEEDS:
        run = f"g3-distill-lr{pooled_lr}{s}"
        jobs.append(_job(run, f"/lab/runs/{run}", split="test"))
    for d in DOMAINS6:
        if d in routed:
            continue
        for s in SEEDS:
            run = f"g3-lora16-{d}-lr{lora_lr}{s}"
            j = _job(run, f"/lab/runs/{run}", split="test")
            j["secondary"] = "1"
            jobs.append(j)
    return jobs


def server_key(j: dict) -> tuple:
    return (j["model"], j["served"], j["mml"], j.get("lora", ""))


def server_args(j: dict, gpu_uuid: str, name: str, port: int) -> list[str]:
    """Part B station server argv (evalq.py evaluate_station), GPU pinned by UUID."""
    a = ["docker", "run", "-d", "--name", name, "-e", "VLLM_BATCH_INVARIANT=1",
         "--gpus", f"device={gpu_uuid}", "-e", f"CUDA_VISIBLE_DEVICES={gpu_uuid}",
         "--shm-size", "16g", "-p", f"{port}:8000",
         "-v", "/models/hf:/models/hf", "-v", "$HOME/mom-lab:/lab",
         "--entrypoint", "vllm", IMAGE, "serve", j["model"],
         "--served-model-name", j["served"] + "-base" if j.get("lora") else j["served"],
         "--dtype", "bfloat16", "--max-model-len", j["mml"],
         "--gpu-memory-utilization", "0.85", "--seed", "0"]
    if j.get("lora"):
        a += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", *j["lora"].split(",")]
    return a


def server_cmd(j, gpu_uuid, name, port) -> str:
    import shlex
    return " ".join(x if x.startswith("$HOME/") else shlex.quote(x)
                    for x in server_args(j, gpu_uuid, name, port))


def gen_args(j: dict, *, py: str, wt: Path, router: str = ROUTER, keyfile: str,
             hardware: str = "RTX PRO 6000 batch-invariant") -> list[str]:
    """harness.generate via the router (v1_generate adds only the Bearer key).

    Dev argv is byte-identical to the pre-test-split code; a split=test job
    uses step v1test and `--split test --allow-test` (harness/evalq convention).
    """
    if j.get("split") == "test":
        return [py, "-P", "scripts/v1/v1_generate.py", "--endpoint", router, "--model", j["route"],
                "--api-key-file", keyfile, "--run-id", j["run"], "--step", TEST_STEP,
                "--split", "test", "--allow-test", "--domains", j["domains"], "--concurrency", "128",
                "--max-tokens-override", j["maxtok"], "--hardware", hardware]
    return [py, "-P", "scripts/v1/v1_generate.py", "--endpoint", router, "--model", j["route"],
            "--api-key-file", keyfile, "--run-id", j["run"], "--step", STEP,
            "--split", "dev", "--domains", j["domains"], "--concurrency", "128",
            "--max-tokens-override", j["maxtok"], "--hardware", hardware]


def route_block(jobs: list[dict], host: str, port: int) -> str:
    """LiteLLM route block for the research router; host/port are run-time arguments."""
    lines = [f"# >>> {ROUTE_TAG} (v1 granite, temporary)"]
    for j in jobs:
        lines += [f"- model_name: {j['route']}",
                  f'  litellm_params: {{model: hosted_vllm/{j["served"]}, api_base: "http://{host}:{port}/v1", '
                  f'api_key: none, timeout: 3600, stream_timeout: 600, max_retries: 0, drop_params: false}}',
                  f'  model_info: {{mode: chat, max_input_tokens: 8192, research_temp: true}}']
    lines.append(f"# <<< {ROUTE_TAG}")
    return "\n".join(lines) + "\n"


def stop_token_ok(config: dict) -> bool:
    """True iff the served checkpoint already stops on Granite eos 100257 (no patch needed)."""
    e = config.get("eos_token_id")
    return GRANITE_EOS in e if isinstance(e, list) else e == GRANITE_EOS


def validate(jobs: list[dict]) -> list[str]:
    bad = []
    for j in jobs:
        r = j["run"]
        if j["split"] not in ("dev", "test"):
            bad.append(f"{r}: split must be dev or test (got {j['split']})")
        if "secondary" in j and j["secondary"] != "1":
            bad.append(f"{r}: secondary must be 1 when present (got {j['secondary']})")
        if j["maxtok"] != "4096":
            bad.append(f"{r}: --max-tokens-override must be 4096 (Part B protocol v2)")
        if j["mml"] != "8192":
            bad.append(f"{r}: --max-model-len must be 8192 (Part B)")
        if j["route"] != f"{ROUTE_TAG}-{r}":
            bad.append(f"{r}: route must be {ROUTE_TAG}-{r}")
        if "granite-4.1" not in j["model"] and not j["model"].startswith(("/lab/runs/g3-", "/lab/runs/b3-")):
            bad.append(f"{r}: model is not a Granite 4.1 checkpoint or a g3/b3 run: {j['model']}")
        if j.get("lora") and any("=" not in m for m in j["lora"].split(",")):
            bad.append(f"{r}: lora= entries must be <name>=<adapter path>")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("adapters"); a.add_argument("--lora-lr", required=True)
    a.add_argument("--out", help="write job lines here (default: stdout)")
    t = sub.add_parser("test-jobs")
    t.add_argument("--routes", default=str(ROOT / "configs/v1/routes.json"))
    t.add_argument("--out", default=str(ROOT / "configs/v1/test_jobs.txt"),
                   help="write job lines here (default: configs/v1/test_jobs.txt; '-' for stdout)")
    r = sub.add_parser("routes"); r.add_argument("--host", required=True, help="real host, run-time only")
    r.add_argument("--port", type=int, default=8694)
    r.add_argument("--jobs", default=str(ROOT / "configs/v1/dev_jobs.txt"))
    v = sub.add_parser("validate"); v.add_argument("--jobs", default=str(ROOT / "configs/v1/dev_jobs.txt"))
    args = ap.parse_args(argv)
    if args.cmd == "adapters":
        jobs = adapter_jobs(args.lora_lr)
        text = "".join(" ".join(f"{k}={v}" for k, v in j.items()) + "\n" for j in jobs)
        (Path(args.out).write_text(text, encoding="utf-8") if args.out else sys.stdout.write(text))
    elif args.cmd == "test-jobs":
        jobs = test_jobs(json.loads(Path(args.routes).read_text(encoding="utf-8")))
        text = "".join(" ".join(f"{k}={v}" for k, v in j.items()) + "\n" for j in jobs)
        if args.out == "-":
            sys.stdout.write(text)
        else:
            Path(args.out).write_text(text, encoding="utf-8")
    elif args.cmd == "routes":
        sys.stdout.write(route_block(read_jobs(args.jobs), args.host, args.port))
    else:
        bad = validate(read_jobs(args.jobs))
        print("FAIL " + "; ".join(bad) if bad else "job list OK")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
