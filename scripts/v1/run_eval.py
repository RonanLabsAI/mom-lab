"""V1 dev-eval launcher (stage eval). Run on the Threadripper from the worktree,
only after stage eval is frozen and a mom-v1-* fleet claim is held.

  python3 -P scripts/v1/run_eval.py check   # freeze eval, jobs, routes, GPU free, claim held
  python3 -P scripts/v1/run_eval.py main --split test [RUN ...]  # test split (see below)
  python3 -P scripts/v1/run_eval.py main [RUN ...]  # configs/v1/dev_jobs.txt in file order (or only the
                                                    # named runs), dev split; generation resumes by item id

Serving: one vLLM container mom-v1-8694 on the eval host's RTX PRO 6000, pinned
by UUID (V1_GPU_UUID env, never committed) with Part B's mom-lab:v1 image/flags
(scripts/v1/eval_jobs.py server_args). Requests go only through the research
LiteLLM at 127.0.0.1:4001 (routes from eval_jobs.route_block). Any generation
or aggregate failure stops the queue. Host arrives as V1_EVAL_HOST env.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
sys.path.insert(0, str(HERE))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


J = _load("eval_jobs")
FZ = _load("freeze_v1")
PY = os.environ.get("V1_PY", ".venv/bin/python")  # harness venv (httpx); override at run time
HOST = os.environ.get("V1_EVAL_HOST", "")  # real host is an argument/env, never committed
GPU_UUID = os.environ.get("V1_GPU_UUID", "")  # real UUID likewise
PORT, NAME = 8694, "mom-v1-8694"
ROUTER = "http://127.0.0.1:4001/v1"
KEYFILE = os.path.expanduser("~/.config/litellm/key")
CLAIM_PREFIX = "mom-v1-"
JOBS = WT / "configs/v1/dev_jobs.txt"
JOBS_TEST = WT / "configs/v1/test_jobs.txt"
TEST_JOBS_REL = "configs/v1/test_jobs.txt"
TEST_STEP = getattr(J, "TEST_STEP", "v1test")
EV = WT / "logs/queue/v1gen.events.log"
SSH = ["ssh", "-o", "BatchMode=yes", HOST] if HOST else ["ssh"]


def log(msg):
    EV.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S %Z") + " " + msg
    print(line, flush=True)
    with EV.open("a") as f:
        f.write(line + "\n")


def sh(cmd, check=True, **kw):
    r = subprocess.run(cmd, text=True, capture_output=True, **kw)
    if check and r.returncode:
        raise RuntimeError(f"{cmd!r} -> {r.returncode}: {r.stderr[-500:]}")
    return r


def claim_ok(prefix: str, claims: list) -> bool:
    """Pure claim-prefix rule: an unreleased claim whose id starts with prefix."""
    return any(str(c.get("id", "")).startswith(prefix) and not c.get("released") for c in claims)


def claim_held() -> bool:
    data = json.loads(sh(["fleet-claims", "active"]).stdout)
    if isinstance(data, dict):
        data = data.get("claims", data)
    items = list(data.values()) if isinstance(data, dict) else data
    return claim_ok(CLAIM_PREFIX, items)


def router_models():
    req = urllib.request.Request(ROUTER + "/models",
                                 headers={"Authorization": "Bearer " + Path(KEYFILE).read_text().strip()})
    with urllib.request.urlopen(req, timeout=10) as r:
        return {m["id"] for m in json.load(r)["data"]}


def gpu_used_mib() -> int:
    out = sh(SSH + [f"nvidia-smi -i {GPU_UUID} --query-gpu=uuid,memory.used --format=csv,noheader,nounits"]).stdout
    uuid, used = [x.strip() for x in out.strip().split(",")]
    if uuid != GPU_UUID:
        raise RuntimeError(f"GPU identity mismatch: {uuid}")
    return int(used)


def jobs_path(split: str = "dev") -> Path:
    return JOBS_TEST if split == "test" else JOBS


def step_for(split: str = "dev") -> str:
    return getattr(J, "TEST_STEP", "v1test") if split == "test" else J.STEP


def _latest_frozen_hashes() -> dict:
    wt = WT
    manifest = wt / FZ.OUT_REL
    if not manifest.exists():
        return {}
    secs = list(FZ._sections(manifest.read_text(encoding="utf-8")))
    for q in FZ._fix_paths(wt):
        secs += list(FZ._sections(q.read_text(encoding="utf-8")))
    latest: dict[str, str] = {}
    for _, _, entries in sorted(secs, key=lambda s: s[1]):
        for digest, rel in entries:
            latest[rel] = digest
    return latest


def file_frozen(rel: str = TEST_JOBS_REL) -> bool:
    """True iff `rel` is in the freeze manifest (incl. fix overlays) and unchanged."""
    latest = _latest_frozen_hashes()
    p = WT / rel
    return rel in latest and p.is_file() and FZ.sha(p) == latest[rel]


def test_jobs_frozen() -> bool:
    return file_frozen(TEST_JOBS_REL)


def aggregate_args(j: dict, split: str = None) -> list[str]:
    """harness.aggregate argv; dev form byte-identical, test adds --allow-test."""
    sp = split if split is not None else j.get("split", "dev")
    if sp == "test":
        return [PY, "-P", "-m", "harness.aggregate", "--run-id", j["run"], "--step", step_for("test"),
                "--split", "test", "--allow-test"]
    return [PY, "-P", "-m", "harness.aggregate", "--run-id", j["run"], "--step", J.STEP,
            "--split", "dev"]


def check(split: str = "dev") -> bool:
    if split not in ("dev", "test"):
        print(f"unknown split: {split}")
        return False
    try:
        jobs = J.read_jobs(jobs_path(split))
    except Exception as e:
        print(f"job list FAIL ({jobs_path(split)}): {type(e).__name__}: {e}")
        return False
    ok = FZ.freeze_ok("eval")
    print("freeze eval", "OK" if ok else "FAIL (stage eval not frozen or files changed)")
    if split == "test":
        dev_ok = FZ.freeze_ok("dev")
        print("freeze dev", "OK" if dev_ok else
              "FAIL (stage dev not frozen: freeze_ok('dev') is False; test split requires stage dev frozen)")
        if not dev_ok:
            return False
        frozen = test_jobs_frozen()
        print("test job list frozen", "OK" if frozen else
              f"FAIL ({TEST_JOBS_REL} not in freeze manifest or changed since freeze)")
        if not frozen:
            return False
        ok = ok and dev_ok and frozen
    bad = J.validate(jobs)
    print("job list", "OK" if not bad else "FAIL " + "; ".join(bad))
    ok &= not bad
    print("env", "OK" if HOST and GPU_UUID else "FAIL (set V1_EVAL_HOST and V1_GPU_UUID)")
    ok &= bool(HOST and GPU_UUID)
    if HOST and GPU_UUID:
        used = gpu_used_mib()
        print(f"{HOST} {GPU_UUID} memory.used={used} MiB", "free" if used < 2000 else "BUSY")
        ok &= used < 2000
    try:
        have = router_models()
        need = {j["route"] for j in jobs}
        print("routes:", {n: (n in have) for n in sorted(need)})
        ok &= need <= have
    except Exception as e:
        print("router check failed:", type(e).__name__); ok = False
    held = claim_held() if _claim_cmd() else False
    print("fleet claim", CLAIM_PREFIX + "*", "held" if held else "NOT held")
    return bool(ok and held)


def _claim_cmd() -> bool:
    return sh(["which", "fleet-claims"], check=False).returncode == 0


def stop_server():
    if HOST:
        sh(SSH + [f"docker rm -f {NAME} >/dev/null 2>&1 || true"], check=False)


def start_server(j, timeout_s=1800):
    stop_server()
    log(f"serve {j['served']} model={j['model']} lora={j.get('lora', '')}")
    sh(SSH + [J.server_cmd(j, GPU_UUID, NAME, PORT)])
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = sh(SSH + [f"docker inspect -f '{{{{.State.Status}}}}' {NAME}"], check=False).stdout.strip()
        if st != "running":
            tail = sh(SSH + [f"docker logs --tail 30 {NAME} 2>&1"], check=False).stdout
            raise RuntimeError(f"server exited ({st}): {tail[-1500:]}")
        if sh(SSH + [f"curl -s -o /dev/null -w '%{{http_code}}' -m 3 localhost:{PORT}/health"],
              check=False).stdout.strip() == "200":
            used = gpu_used_mib()
            if used < 2000:
                stop_server()
                raise RuntimeError(f"placement check FAILED (6000 {used} MiB)")
            log(f"server ready after {time.time() - t0:.0f} s; placement OK: 6000 {used} MiB")
            return
        time.sleep(10)
    raise RuntimeError("server not ready in time")


def run_job(j, split: str = None) -> bool:
    sp = split if split is not None else j.get("split", "dev")
    step = step_for(sp)
    log(f"gen {step}/{j['run']}")
    r = sh(J.gen_args(j, py=PY, wt=WT, router=ROUTER, keyfile=KEYFILE), check=False, cwd=WT,
           env=dict(os.environ, PYTHONPATH=str(WT), HARNESS_SANDBOX="docker-batch"))
    if r.returncode:
        log(f"FAIL gen {j['run']}: {r.stderr[-800:]}")
        return False
    r = sh(aggregate_args(j, sp), check=False, cwd=WT,
           env=dict(os.environ, PYTHONPATH=str(WT), HARNESS_SANDBOX="docker-batch"))
    if r.returncode:
        log(f"FAIL aggregate {j['run']}: {r.stderr[-800:]}")
        return False
    log(f"DONE {step}/{j['run']}")
    return True


def select(jobs, only):
    """Jobs to run: all (file order) when only is empty, else the named runs in file order; unknown names fail."""
    if not only:
        return list(jobs)
    unknown = set(only) - {j["run"] for j in jobs}
    if unknown:
        raise SystemExit(f"unknown runs: {sorted(unknown)}")
    return [j for j in jobs if j["run"] in set(only)]


def queue(only=(), split: str = "dev") -> int:
    jobs = select(J.read_jobs(jobs_path(split)), only)
    current = None
    try:
        for j in jobs:
            if J.server_key(j) != current:
                start_server(j)
                current = J.server_key(j)
            if not run_job(j, split):
                log("queue stopped after a failure")
                return 1
        return 0
    finally:
        stop_server()
        log("server removed")


def _extract_split(argv):
    """Split `--split dev|test` / `--split=...` out of argv; returns (split, rest)."""
    split, rest, i = "dev", [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--split" and i + 1 < len(argv):
            split = argv[i + 1]; i += 2
        elif a.startswith("--split="):
            split = a.split("=", 1)[1]; i += 1
        else:
            rest.append(a); i += 1
    return split, rest


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else ""
    if cmd == "check":
        split, rest = _extract_split(args[1:])
        if rest or split not in ("dev", "test"):
            print(__doc__); sys.exit(2)
        sys.exit(0 if check(split) else 1)
    if cmd == "main":
        split, only = _extract_split(args[1:])
        if split not in ("dev", "test"):
            print(f"unknown split: {split}", file=sys.stderr); sys.exit(2)
        if split == "test" and not FZ.freeze_ok("dev"):
            sys.exit("stage dev not frozen: freeze_ok('dev') is False; "
                     "refusing test split (freeze stage dev first)")
        if split == "test" and not test_jobs_frozen():
            sys.exit(f"test job list not frozen: {TEST_JOBS_REL} is not in the freeze "
                     "manifest or has changed since freeze; refusing test split")
        if not check(split):
            sys.exit("check failed: not launching")
        sys.exit(queue(only, split))  # optional run names: run only those (fix1)
    print(__doc__)
    sys.exit(2)


if __name__ == "__main__":
    main()
