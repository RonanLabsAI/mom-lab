import os
"""V1 adapter + FP8 serving smokes (card Serving smoke; Deviation 2 rule). Run from mom-lab-v1."""
import json, shlex, subprocess, sys, time
sys.path.insert(0, "scripts/v1")
import eval_jobs as J, serving_smoke as SS
UUID = os.environ["V1_GPU_UUID"]; HOST = os.environ["V1_EVAL_HOST"]; NAME, PORT = "mom-v1-8694", 8694
def sh(c): return subprocess.run(["ssh", HOST, c], capture_output=True, text=True)
# 4e-4 adapters served under the 2e-4 module names: those routes point at RIGHT:8694 (the 4e-4 routes point at LEFT,
# busy with P5; no router restart mid-P5). Module name is only a routing label.
SQL, TOOLS = "g3-lora16-sql-lr2e-4", "g3-lora16-tools-lr2e-4"
PATH = {SQL: "g3-lora16-sql-lr4e-4", TOOLS: "g3-lora16-tools-lr4e-4"}
cases = [
  ("ad", "/models/hf/ibm-granite__granite-4.1-3b", [SQL, TOOLS], ["sql=research-mom-v1-" + SQL, "tools=research-mom-v1-" + TOOLS], "stop"),
  ("fp8", "/models/hf/ibm-granite__granite-4.1-3b-fp8", [SQL], ["sqlfp8=research-mom-v1-" + SQL], "drop-fp8"),
]
for tag, model, loras, routes, cons in cases:
    j = {"run": tag, "served": "smoke-" + tag, "model": model, "mml": "8192",
         "lora": ",".join(f"{n}=/lab/runs/{PATH[n]}/adapter" for n in loras)}
    argv = J.server_args(j, UUID, NAME, PORT)
    if "fp8" in tag:  # quantised checkpoint: dtype bf16 for activations is fine; vLLM reads compressed-tensors config
        pass
    argv += ["--max-loras", str(len(loras))]
    sh(f"docker rm -f {NAME} >/dev/null 2>&1")
    print(tag, "start", sh(" ".join(x if x.startswith("$HOME/") else shlex.quote(x) for x in argv)).stdout.strip()[:12], flush=True)
    t0 = time.time()
    while sh(f"curl -s -o /dev/null -w '%{{http_code}}' -m 3 localhost:{PORT}/health").stdout.strip() != "200":
        if sh(f"docker inspect -f '{{{{.State.Status}}}}' {NAME}").stdout.strip() != "running":
            print(sh(f"docker logs --tail 40 {NAME} 2>&1").stdout); break
        time.sleep(10)
    else:
        print(tag, "ready", round(time.time() - t0), "s", flush=True)
        args = [sys.executable, "scripts/v1/serving_smoke.py", "compare", "--reference", f"results/v1smoke/ref-{tag}.json",
                "--prompts", "results/v1smoke/prompts.jsonl", "--consequence", cons, "--out", f"results/v1smoke/verdict-{tag}.json"]
        for r in routes: args += ["--route", r]
        r = subprocess.run(args, capture_output=True, text=True)
        print(r.stdout[-2500:], r.stderr[-800:], flush=True)
    sh(f"docker rm -f {NAME} >/dev/null 2>&1")
print("server removed")
