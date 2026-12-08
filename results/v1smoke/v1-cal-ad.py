import os
import shlex, subprocess, sys, time
sys.path.insert(0, "scripts/v1")
import eval_jobs as J
UUID = os.environ["V1_GPU_UUID"]; HOST = os.environ["V1_EVAL_HOST"]; NAME, PORT = "mom-v1-8694", 8694
def sh(c): return subprocess.run(["ssh", HOST, c], capture_output=True, text=True)
# Qwen3-4B + paper 3's sql/tools adapters, served under the RIGHT-pointing V1 2e-4 module names (routing labels only)
j = {"run": "q4ad", "served": "q4ad", "model": "/models/hf/Qwen__Qwen3-4B", "mml": "8192",
     "lora": "g3-lora16-sql-lr2e-4=/lab/adapters/pt4-lora16-sql-lr2e-4,g3-lora16-tools-lr2e-4=/lab/adapters/pt4-lora16-tools-lr2e-4"}
argv = J.server_args(j, UUID, NAME, PORT) + ["--max-loras", "2"]
sh(f"docker rm -f {NAME} >/dev/null 2>&1"); sh(" ".join(x if x.startswith("$HOME/") else shlex.quote(x) for x in argv))
while sh(f"curl -s -o /dev/null -w '%{{http_code}}' -m 3 localhost:{PORT}/health").stdout.strip() != "200":
    if sh(f"docker inspect -f '{{{{.State.Status}}}}' {NAME}").stdout.strip() != "running":
        print(sh(f"docker logs --tail 30 {NAME} 2>&1").stdout); sys.exit(1)
    time.sleep(10)
r = subprocess.run([sys.executable, sys.argv[1], "compare", "--reference", "results/v1smoke/ref-q4ad.json",
                    "--prompts", "results/v1smoke/prompts.jsonl", "--route", "sql=research-mom-v1-g3-lora16-sql-lr2e-4",
                    "--route", "tools=research-mom-v1-g3-lora16-tools-lr2e-4",
                    "--out", "results/v1smoke/verdict-q4ad-calibration.json"], capture_output=True, text=True)
print(r.stdout[-400:], r.stderr[-400:])
sh(f"docker rm -f {NAME} >/dev/null 2>&1"); print("removed")
