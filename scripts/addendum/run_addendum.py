"""Addendum launcher (preregs/2026-11-26-addendum-baselines.md), modelled on scripts/gate/run_gate.py. Run on the
Threadripper from the worktree, only after the card is frozen and the fleet claim is held.

  python3 -P scripts/addendum/run_addendum.py check   # freeze, prompts, grammars, jobs, routes, GPU free, claim held
  python3 -P scripts/addendum/run_addendum.py smoke   # dev split, first 30 items of every job with smoke=...; then
                                                      # scripts/addendum/smoke_check.py
  python3 -P scripts/addendum/run_addendum.py main    # test split, configs/addendum/addendum_jobs.txt in file order
  python3 -P scripts/addendum/run_addendum.py status | stop

Serving: one vLLM container `mom-add-8692` on Station LEFT RTX PRO 6000, pinned by UUID and verified by name after
every start (Part G deviation 1), the gate's image and flags (scripts/addendum/jobs.py server_args). Requests go only
through the research LiteLLM at 127.0.0.1:4001 (routes in docs/addendum/litellm-routes.yaml, drop_params false).
Stop rules in `main`:
  - B1 parity: after gate-qwen3-4b-zs-free, outputs must equal MOM_MAIN results/partdC/base-qwen3-4b on all 1,000
    METAR test items, otherwise the queue stops before any other job (card "B1 parity").
  - B2 VOID gate: before the first B2 grammar job, scripts/addendum/sql_grammar_gold_check.py --split test --void-gate
    runs once; any rejected gold query -> every B2 grammar job is skipped and B2-grammar is VOID (card "B2 gold check").
  - any generation failure stops the queue (resume by item id after the cause is fixed and logged).
B2 greedy parity against Part D-B (base-qwen3-4b/8b, pt4-lora16-sql-lr2e-4*) is reported, not a stop rule.
The fleet claim is taken and released by hand with fleet-claims (card "Claim").

Amendment 1 (block B5): ADDENDUM_LANE=B5 runs configs/addendum/addendum_jobs_b5.txt on the Station RIGHT RTX PRO 6000
(ADDENDUM_HOST/ADDENDUM_GPU_UUID/ADDENDUM_GB300_UUID set to RIGHT's), with its own events log, smoke flag, units
(mom-addb5-*) and claim prefix (mom-add-right6000). Its smoke runs only after the B1-B4 smoke has passed and is checked
by scripts/addendum/smoke_check.py --jobs <b5 list> plus scripts/addendum/b5_smoke_check.py (cross-machine identity,
seed 1 applied). No B1 parity / B2 VOID gate hooks fire in B5 (it has no grammar jobs and no parity-control run ids).

Amendment 2 (block B6): ADDENDUM_LANE=B6L / B6R run the lane=L / lane=R lines of configs/addendum/addendum_jobs_b6.txt
on the Station LEFT / RIGHT RTX PRO 6000 (host and UUIDs set by env as for B5), events logs addendum-b6l / -b6r, units
mom-addb6l / -b6r, claim prefixes mom-add-left6000 / mom-add-right6000, routes research-mom-addT-*. Smoke is checked by
scripts/addendum/smoke_check.py --jobs <b6 list> --lane L|R (request failures stop; thinking token counts reported).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jobs as J  # noqa: E402

WT = HERE.parents[1]
MAIN = Path(os.environ.get("MOM_MAIN", str(WT.parent / "mom-lab")))
PY = str(MAIN / ".venv/bin/python")  # the harness's frozen venv (httpx)
XG_PY = os.environ.get("ADDENDUM_XG_PY", str(WT / ".venv-addendum/bin/python"))  # xgrammar 0.2.7, jsonschema, numpy
HOST = os.environ.get("ADDENDUM_HOST", "station-a")  # public export scrubs host names; set at run time
PORT, NAME = 8692, "mom-add-8692"
GPU_UUID = os.environ.get("ADDENDUM_GPU_UUID", "GPU-00000000-0000-0000-0000-2cd434a6b8f5")   # RTX PRO 6000 Blackwell Max-Q (research-only), as the gate
GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
GB300_UUID = os.environ.get("ADDENDUM_GB300_UUID", "GPU-00000000-0000-0000-0000-42943b2791b3")  # production: never touched
ROUTER = "http://127.0.0.1:4001/v1"
ROUTER_CFG = Path(os.environ.get("ADDENDUM_ROUTER_CFG", "/srv/release-data/services/litellm-research/cfg/config.yaml"))
KEYFILE = os.path.expanduser("~/.config/litellm/key")
LANE = os.environ.get("ADDENDUM_LANE", "B1-B4")
# lane -> (job list, job lane filter, station, unit, events/smoke stem, claim prefix, router tag)
LANES = {
    "B1-B4": ("addendum_jobs.txt", None, "LEFT", "mom-add", "addendum", "mom-add-left6000", "research-mom-add"),
    "B5": ("addendum_jobs_b5.txt", None, "RIGHT", "mom-addb5", "addendum-b5", "mom-add-right6000", "research-mom-addR"),
    "B6L": ("addendum_jobs_b6.txt", "L", "LEFT", "mom-addb6l", "addendum-b6l", "mom-add-left6000", "research-mom-addT"),
    "B6R": ("addendum_jobs_b6.txt", "R", "RIGHT", "mom-addb6r", "addendum-b6r", "mom-add-right6000", "research-mom-addT"),
}
if LANE not in LANES:
    sys.exit(f"ADDENDUM_LANE must be one of {sorted(LANES)}, not {LANE!r}")
B5 = LANE == "B5"
B6 = LANE in ("B6L", "B6R")
_JF, JOB_LANE, STATION, UNIT, _STEM, CLAIM_PREFIX, ROUTE_TAG = LANES[LANE]
JOBS = WT / "configs/addendum" / _JF
HARDWARE = f"RTX PRO 6000 batch-invariant (Station {STATION})"
FREEZE = WT / "artifacts/ADDENDUM_FREEZE.sha256"
PROMPT_HASHES = WT / "configs/addendum/prompts.sha256"
GRAMMAR_HASHES = WT / "configs/addendum/sql_grammar/SHA256SUMS"
EV = WT / f"logs/queue/{_STEM}.events.log"
SMOKE_OK = WT / f"logs/queue/{_STEM}.smoke.ok"
MAIN_SMOKE_OK = WT / "logs/queue/addendum.smoke.ok"
WS_FLAG = WT / "configs/addendum/sql_strict_ws"  # exists only after the B2 smoke truncation rule fires (deviation)
FIX1 = WT / "artifacts/ADDENDUM_FREEZE_fix1.sha256"
VOID_REPORT = WT / "results/addendum/sql_grammar_gold_check_test.json"
SSH = ["ssh", "-o", "BatchMode=yes", HOST]
PARITY_B1 = ("gate-qwen3-4b-zs-free", MAIN / "results/partdC/base-qwen3-4b/gen/aviation/metar.test.jsonl")
PARITY_B2 = {"sql-qwen3-4b-greedy": "base-qwen3-4b", "sql-qwen3-8b-greedy": "base-qwen3-8b",
             "sql-4blib-greedy": "pt4-lora16-sql-lr2e-4", "sql-4blib-greedy-s1": "pt4-lora16-sql-lr2e-4-s1",
             "sql-4blib-greedy-s2": "pt4-lora16-sql-lr2e-4-s2"}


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


def read_jobs():
    jobs = J.read_jobs(JOBS)
    return [j for j in jobs if j.get("lane") == JOB_LANE] if JOB_LANE else jobs


def gpu_used_mib():
    out = sh(SSH + [f"nvidia-smi -i {GPU_UUID} --query-gpu=name,uuid,memory.used --format=csv,noheader,nounits"]).stdout
    name, uuid, used = [x.strip() for x in out.strip().split(",")]
    if name != GPU_NAME or uuid != GPU_UUID:
        raise RuntimeError(f"GPU identity mismatch: {name} {uuid}")
    return int(used)


def gb300_procs() -> set:
    out = sh(SSH + ["nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader"]).stdout
    return {l.split(",")[1].strip() for l in out.splitlines() if l.strip().startswith(GB300_UUID)}


def claim_held():
    data = json.loads(sh(["fleet-claims", "active"]).stdout)
    if isinstance(data, dict):
        data = data.get("claims", data)
    items = list(data.values()) if isinstance(data, dict) else data
    return any(str(c.get("id", "")).startswith(CLAIM_PREFIX) and not c.get("released") for c in items)


def router_models():
    req = urllib.request.Request(ROUTER + "/models",
                                 headers={"Authorization": "Bearer " + Path(KEYFILE).read_text().strip()})
    with urllib.request.urlopen(req, timeout=10) as r:
        return {m["id"] for m in json.load(r)["data"]}


def route_cfg_ok(jobs) -> bool:
    try:
        cfg = ROUTER_CFG.read_text()
    except OSError:
        print("router config unreadable"); return False
    names = {j["route"] for j in jobs if j["kind"] == "gen"}
    tag = ROUTE_TAG
    lines = [l for l in cfg.splitlines() if tag in l]
    have = all(any(f"model_name: {n}" in l for l in lines) for n in names)
    body = cfg.split(f"# >>> {tag} ", 1)[-1].split(f"# <<< {tag}\n", 1)[0]
    nodrop = body.count("drop_params: false") >= len(names)
    print("router config: routes", "present" if have else "ABSENT", "| drop_params false", "yes" if nodrop else "NO")
    return have and nodrop


def sha_ok(manifest: Path) -> bool:
    r = sh(["sha256sum", "-c", "--quiet", str(manifest)], check=False, cwd=WT)
    return r.returncode == 0


def freeze_ok() -> bool:
    if not FREEZE.exists():
        print("freeze manifest missing (not frozen yet)"); return False
    devs = sorted((WT / "artifacts").glob("ADDENDUM_FREEZE_dev*.sha256")) + ([FIX1] if FIX1.exists() else [])
    superseded = {l.split(None, 1)[1].strip() for d in devs for l in d.read_text().splitlines() if l.strip()}
    keep = "".join(l + "\n" for l in FREEZE.read_text().splitlines()
                   if l.strip() and l.split(None, 1)[1].strip() not in superseded)
    r = sh(["sha256sum", "-c", "--quiet", "-"], check=False, cwd=WT, input=keep)
    r2 = sh(["sha256sum", "-c", "--quiet"] + [str(d) for d in devs], check=False, cwd=WT) if devs else r
    ok = r.returncode == 0 and r2.returncode == 0
    print("freeze hashes", "OK" if ok else "FAIL\n" + r.stdout + r2.stdout)
    return ok


def check() -> bool:
    jobs = read_jobs()
    ok = freeze_ok()
    for m, what in ((PROMPT_HASHES, "prompt files"), (GRAMMAR_HASHES, "SQL grammars")):
        good = sha_ok(m)
        print(what, "OK" if good else f"FAIL ({m.relative_to(WT)})")
        ok &= good
    bad = J.validate(jobs)
    print("job list", "OK" if not bad else "FAIL " + "; ".join(bad))
    ok &= not bad
    link = WT / "data_partd"
    good = link.exists() and link.resolve() == (MAIN / "data_partd").resolve()
    print("data_partd ->", "MOM_MAIN/data_partd" if good else "MISSING (ln -s $MOM_MAIN/data_partd data_partd)")
    ok &= good
    good = Path(XG_PY).exists() and sh([XG_PY, "-c", "import xgrammar,jsonschema,numpy"], check=False).returncode == 0
    print("xgrammar venv", XG_PY, "OK" if good else "MISSING (configs/addendum/requirements-addendum.txt)")
    ok &= good
    ok &= route_cfg_ok(jobs)
    used = gpu_used_mib()
    print(f"{HOST} {GPU_NAME} {GPU_UUID} memory.used={used} MiB", "free" if used < 2000 else "BUSY")
    ok &= used < 2000
    try:
        have = router_models()
        need = {j["route"] for j in jobs if j["kind"] == "gen"}
        print("routes:", {n: (n in have) for n in sorted(need)})
        ok &= need <= have
    except Exception as e:
        print("router check failed:", type(e).__name__); ok = False
    held = claim_held()
    print("fleet claim", CLAIM_PREFIX + "*", "held" if held else "NOT held")
    return ok and held


def stop_server():
    sh(SSH + [f"docker rm -f {NAME} >/dev/null 2>&1 || true"], check=False)


def start_server(j, timeout_s=1800):
    stop_server()
    before = gb300_procs()
    log(f"serve {j['served']} model={j['model']} lora={j.get('lora', '')} rparser={j.get('rparser', '')}")
    sh(SSH + [J.server_cmd(j, GPU_UUID, NAME, PORT)])
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = sh(SSH + [f"docker inspect -f '{{{{.State.Status}}}}' {NAME}"], check=False).stdout.strip()
        if st != "running":
            tail = sh(SSH + [f"docker logs --tail 30 {NAME} 2>&1"], check=False).stdout
            raise RuntimeError(f"server exited ({st}): {tail[-1500:]}")
        if sh(SSH + [f"curl -s -o /dev/null -w '%{{http_code}}' -m 3 localhost:{PORT}/health"],
              check=False).stdout.strip() == "200":
            log(f"server ready after {time.time() - t0:.0f} s")
            used, after = gpu_used_mib(), gb300_procs()
            if used < 2000 or after - before:
                stop_server()
                raise RuntimeError(f"placement check FAILED (6000 {used} MiB, new GB300 pids {after - before})")
            log(f"placement OK: 6000 {used} MiB; GB300 process set unchanged")
            return
        time.sleep(10)
    raise RuntimeError("server not ready in time")


def aggregate(j, smoke=False) -> bool:
    if smoke:
        return True
    r = sh([PY, "-P", "-m", "harness_d.aggregate", "--run-id", j["run"], "--step", J.step(j), "--split", "test",
            "--allow-test", "--data-root", str(J.data_root(j, WT, MAIN))]
           + (["--benchmarks", j["benchmarks"]] if j.get("benchmarks") else []) + ["--results-root", str(WT / "results")],
           check=False, cwd=WT, env=dict(os.environ, PYTHONPATH=str(WT), HARNESS_SANDBOX="docker-batch"))
    if r.returncode:
        log(f"FAIL aggregate {j['run']}: {r.stderr[-800:]}")
    return r.returncode == 0


def gen_file(run, step, split):
    return WT / "results" / step / run / "gen/sql" / f"bird_dev.{split}.jsonl"


def run_select(j, smoke) -> bool:
    step, split = J.step(j, smoke), "dev" if smoke else "test"
    g, s = j["from"].split(",")
    data = J.data_root(j, WT, MAIN, smoke) / f"eval/sql/bird_dev/{split}.jsonl"
    out = gen_file(j["run"], step, split)
    r = sh([PY, "-P", "scripts/addendum/execguided.py", "--greedy", str(gen_file(g, step, split)),
            "--samples", str(gen_file(s, step, split)), "--data", str(data), "--out", str(out)], check=False, cwd=WT)
    log(f"select {j['run']}: {r.stdout.strip()[-300:]}")
    if r.returncode and not smoke:
        return False
    return aggregate(j, smoke) if not smoke else True


def run_job(j, smoke=False) -> bool:
    if j["kind"] == "select":
        return run_select(j, smoke)
    suffix = ".strict.ebnf" if WS_FLAG.exists() else ".ebnf"
    log(f"gen {J.step(j, smoke)}/{j['run']}")
    r = sh(J.gen_args(j, py=PY, wt=WT, main=MAIN, router=ROUTER, keyfile=KEYFILE, smoke=smoke,
                      limit=30 if smoke else None, grammar_suffix=suffix, hardware=HARDWARE), check=False, cwd=WT)
    if r.returncode:
        log(f"FAIL gen {j['run']}: {r.stderr[-800:]}")
        return False
    if int(j.get("n", "1")) == 1 and not aggregate(j, smoke):
        return False
    log(f"DONE {J.step(j, smoke)}/{j['run']}")
    return True


def outputs(p: Path) -> dict:
    return {json.loads(l)["id"]: json.loads(l)["output"] for l in p.open() if l.strip()} if p.exists() else {}


def parity_b1() -> dict:
    run, ref = PARITY_B1
    a, b = outputs(ref), outputs(WT / f"results/addB1/{run}/gen/aviation/metar.test.jsonl")
    same = sum(1 for k in a if b.get(k) == a[k])
    res = {"reference": str(ref), "n_ref": len(a), "n_new": len(b), "identical": same,
           "ok": same == len(a) == len(b) == 1000}
    (WT / "results/addB1/parity.json").write_text(json.dumps(res, indent=2))
    return res


def parity_b2(run) -> dict:
    p = WT / "results/addB2/parity.json"
    allp = json.loads(p.read_text()) if p.exists() else {}
    a = outputs(MAIN / f"results/partdB/{PARITY_B2[run]}/gen/sql/bird_dev.test.jsonl")
    b = outputs(gen_file(run, "addB2", "test"))
    allp[run] = {"reference": f"results/partdB/{PARITY_B2[run]}", "n_ref": len(a), "n_new": len(b),
                 "identical": sum(1 for k in a if b.get(k) == a[k])}
    p.write_text(json.dumps(allp, indent=2))
    return allp[run]


def void_gate() -> bool:
    """One-time B2 test gold check (CPU). Returns True iff every gold query is accepted."""
    if not VOID_REPORT.exists():
        r = sh([XG_PY, "-P", "scripts/addendum/sql_grammar_gold_check.py", "--split", "test", "--void-gate",
                "--main", str(MAIN)], check=False, cwd=WT)
        log("B2 VOID gate: " + r.stdout.strip()[-400:])
    rep = json.loads(VOID_REPORT.read_text())
    return rep["accepted_default_ws"] == rep["n"] and rep["accepted_strict_ws"] == rep["n"]


def queue(smoke: bool) -> int:
    current, b2_grammar_ok = None, None
    try:
        for j in read_jobs():
            if smoke and j.get("smoke", "none") == "none":
                continue
            if j["kind"] == "gen" and J.is_on(j, "grammar") and not smoke:
                if b2_grammar_ok is None:
                    b2_grammar_ok = void_gate()
                if not b2_grammar_ok:
                    log(f"SKIP {j['run']}: B2 VOID gate failed (grammar rejects test gold)")
                    continue
            if j["kind"] == "gen" and J.server_key(j, WS_FLAG.exists()) != current:
                start_server(j)
                current = J.server_key(j, WS_FLAG.exists())
            if not run_job(j, smoke):
                log("queue stopped after a failure")
                return 1
            if not smoke and j["run"] == PARITY_B1[0]:
                p = parity_b1()
                log(f"B1 parity identical {p['identical']}/{p['n_ref']} ok={p['ok']}")
                if not p["ok"]:
                    log("B1 PARITY FAILED: queue stopped (card stop rule)")
                    return 2
            if not smoke and j["run"] in PARITY_B2:
                p = parity_b2(j["run"])
                log(f"B2 greedy parity (reported) {j['run']}: {p['identical']}/{p['n_ref']}")
        return 0
    finally:
        stop_server()
        log("server removed")


def launch(unit, sub):
    if sh(["systemctl", "--user", "is-active", "--quiet", unit], check=False).returncode == 0:
        sys.exit(f"{unit} already running")
    out = WT / f"logs/queue/{unit}.out"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = [f"-E{k}={v}" for k, v in os.environ.items() if k.startswith("ADDENDUM_") or k == "MOM_MAIN"]
    sh(["systemd-run", "--user", f"--unit={unit}", "--collect", f"--working-directory={WT}", *env,
        "-p", f"StandardOutput=append:{out}", "-p", f"StandardError=append:{out}",
        "python3", "-P", str(WT / "scripts/addendum/run_addendum.py"), sub])
    print(f"started {unit}; events: {EV}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        sys.exit(0 if check() else 1)
    if cmd in ("smoke", "main"):
        if not check():
            sys.exit("check failed: not launching")
        if WS_FLAG.exists() and not FIX1.exists():
            sys.exit("sql_strict_ws is set but artifacts/ADDENDUM_FREEZE_fix1.sha256 is missing (deviation first)")
        if cmd == "main" and not SMOKE_OK.exists():
            sys.exit(f"smoke has not passed ({SMOKE_OK.relative_to(WT)} missing)")
        if B5 and not MAIN_SMOKE_OK.exists():
            sys.exit("B5 needs the B1-B4 smoke to have passed first (its outputs are the comparison)")
        launch(f"{UNIT}-{cmd}", f"_{cmd}")
    elif cmd == "_smoke":
        SMOKE_OK.unlink(missing_ok=True)
        rc = queue(smoke=True)
        if rc:
            sys.exit(rc)
        r = sh([XG_PY, "-P", "scripts/addendum/smoke_check.py", "--jobs", str(JOBS)]
               + (["--lane", JOB_LANE] if JOB_LANE else []), check=False, cwd=WT)
        log("smoke_check exit " + str(r.returncode) + "\n" + r.stdout)
        if B5 and r.returncode == 0:
            r = sh([XG_PY, "-P", "scripts/addendum/b5_smoke_check.py"], check=False, cwd=WT)
            log("b5_smoke_check exit " + str(r.returncode) + "\n" + r.stdout)
        if r.returncode == 0:
            SMOKE_OK.write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n" + r.stdout)
        elif r.returncode == 3 and not WS_FLAG.exists() and not (B5 or B6):
            WS_FLAG.write_text("B2 smoke truncation rule fired; deviation entry and ADDENDUM_FREEZE_fix1 required\n")
            log("B2 SMOKE RULE FIRED: strict-whitespace grammars set; write the deviation + fix1, rerun smoke")
        sys.exit(r.returncode)
    elif cmd == "_main":
        sys.exit(queue(smoke=False))
    elif cmd == "status":
        for u in (f"{UNIT}-smoke", f"{UNIT}-main"):
            print(u, sh(["systemctl", "--user", "is-active", u], check=False).stdout.strip())
        if EV.exists():
            print("".join(EV.read_text().splitlines(True)[-15:]))
    elif cmd == "stop":
        for u in (f"{UNIT}-smoke", f"{UNIT}-main"):
            sh(["systemctl", "--user", "stop", u], check=False)
        stop_server()
        print("stopped; container removed")
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
