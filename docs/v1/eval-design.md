# V1 eval design: Part B serving/scoring on Granite, via the research router

Status: stage-eval design (card: preregs/2026-11-27-v1-granite.md). No generation yet.

## How Part B served and scored (evidence)
- Scored runs: `scripts/evalq.py:evaluate_station` on RTX PRO 6000s (Sparks were the unscored path):
  image `mom-lab:v1` (docker/Dockerfile: `FROM vllm/vllm-openai:nightly-af7f9488...`), flags
  `-e VLLM_BATCH_INVARIANT=1 --gpus device=<gpu> --shm-size 16g -v /models/hf:/models/hf -v $HOME/mom-lab:/lab`,
  `serve <path> --served-model-name <run> --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --seed 0`.
  AWQ only: `--dtype float16`. Direct station port (`http://<station>:867x/v1`), no router.
- Generation: `.venv/bin/python -m harness.generate --endpoint <direct> --model <run> --run-id <run> --step <step>
  --split dev|test --domains math,code,sql,tools,translate,general,mixed,para --concurrency 128
  --max-tokens-override 4096`, then `-m harness.aggregate`. Payload (harness/generate.py:build_payload):
  greedy (T 0, top_p 1, seed 0), `chat_template_kwargs={enable_thinking: false}`.
- Stop-token patch: evalq.py:108 patches the checkpoint `generation_config.json` to prepend Qwen `<|im_end|>`
  151645 (Base-init checkpoints only stop on `<|endoftext|>`). It writes on the station copy, not the repo.
- LoRA: scored `pt*-lora16-*` runs were served as **merged checkpoints**. train/train.py:save() writes
  `adapter/` plus a merged model at the run root; evalq copies/serves the run root under the run name.
  `--enable-lora --max-lora-rank 16 --lora-modules <run>=<adapter>` was used only for AWQ+LoRA extras
  (base served as `<run>-base`) and the make_distill teacher server. Keep both, same roles.
- Layout: `results/<step>/<run>/gen/<domain>/<bench>.<split>.jsonl`, `metadata.json`, `scores.json`
  (`benchmarks[b]={domain,score,n,ids,correct}`). partb_analysis.load() reads `results/{partb,step6,step4,step3}/<run>/scores.json`
  (dev) / `results/partbtest/<run>/scores.json` (test) and checks `split` + benchmark sets;
  cv_routes.find() globs `results/*/<run>/scores.json`. ARMS/ROUTES in partb_analysis are Qwen names:
  V1 analysis (stage dev, not here) must map V1 names; the layout needs no change.

## Minimal V1 design (what changes, what does not)
- Serving stack unchanged from Part B station path: same `mom-lab:v1` image and flags above. Not the
  gate/addendum nightly image (`vllm/vllm-openai:nightly-...` used directly by scripts/addendum/jobs.py).
- Only the client path changes: `harness.generate` talks to the research LiteLLM router
  `http://127.0.0.1:4001/v1` (key `~/.config/litellm/key`), never a vLLM port. `scripts/v1/v1_generate.py`
  wraps harness.generate adding only the Bearer header (precedent: scripts/gate/schema_generate.py);
  payload, records, aggregate are harness-identical. Routes: one LiteLLM route per run,
  `research-mom-v1-<run>` -> `hosted_vllm/<served>` at `http://<host>:<port>/v1`, `drop_params: false`.
  Real host/port are generator arguments; committed files hold placeholders only.
- Granite: models `/models/hf/ibm-granite__granite-4.1-{3b,8b}` (configs/v1/models.json), served/run names
  `base-granite41-{3b,8b}`, `g3-*` (card Arms). Stop: `<|end_of_text|>` id 100257 is the checkpoint eos
  (train template end `<|end_of_text|>\n`), so **no generation_config patch**; eval_jobs.stop_token_ok()
  asserts 100257 in the served config's eos list instead of patching. FP8: `/models/hf/ibm-granite__granite-4.1-3b-fp8`
  (argument-overridable; not pinned in models.json yet) served bf16 + `--lora-modules`, as AWQ+LoRA was.
- `chat_template_kwargs`: card "Code changes" says not sent for Granite, but the Granite template ignores
  `enable_thinking` (tests/test_v1_train.py). Decision: **keep sending it** via unmodified harness.generate —
  smallest change, byte-identical requests to Part B; recorded here as the deviation from that card line.
- Adapters scored as merged checkpoints (run root), exactly as Part B. `--lora-modules` only for the
  serving-smoke multi-adapter case and FP8 arms, using each run's `adapter/` subdir.
- Steps: dev generation `results/v1gen/<run>/...`, test (later, stage dev) `results/v1test/<run>/...`;
  these names match freeze_v1 stage guards (`v1gen*` blocks eval freeze, `v1test*` blocks dev freeze).
  cv_routes works unchanged: `cv_routes.py g3 <lr> --base base-granite41-3b --pooled g3-pooled-lr<lr>
  --spec {pre}-lora16-{d}-lr{lr}` finds `results/v1gen/<run>/scores.json`.

## Files (stage eval)
- `configs/v1/dev_jobs.txt`: dev list — `base-granite41-3b` (G8 is serving-smoke only), pooled lr check
  `g3-pooled-lr{1e-5,2e-5,5e-5}`, LoRA lr check `g3-lora16-{sql,tools}-lr{1e-4,2e-4,4e-4}`; all dev split,
  domains `math,code,sql,tools,translate,general,mixed,para`, 4096 tokens. `scripts/v1/eval_jobs.py adapters
  --lora-lr <chosen>` generates the six seed-0 adapter jobs `g3-lora16-<d>-lr<lr>` (all domains) for routing.
- `scripts/v1/eval_jobs.py` (pure: read/validate jobs, Part B server_args, v1_generate gen_args, route-block
  generator), `scripts/v1/run_eval.py` (launcher: freeze_ok("eval"), fleet claim `mom-v1-*`, GPU UUID from
  `V1_GPU_UUID` env, host from `V1_EVAL_HOST` env, router route check, serve -> generate -> aggregate,
  stop on first failure), `scripts/v1/serving_smoke.py`, `scripts/v1/routes.py`.
- Guards copied from run_addendum.py: freeze check, `fleet-claims active` prefix check, UUID-pinned docker
  (`--gpus device=<uuid>`, `CUDA_VISIBLE_DEVICES=<uuid>`), placement check after start. No host/UUID literal
  is committed; both arrive by env/argument at run time.

## Serving smoke (scripts/v1/serving_smoke.py; card "Serving smoke")
Split: `reference` (inside mom-lab:v1 on an RTX PRO 6000: transformers bf16 greedy, writes per-target
token texts/ids + reference top-2 log-prob gap per step) and `compare` (Threadripper: same prompts via the
router with `logprobs`, pure verdict function, unit-tested). Pass per target: >=18/20 token-identical and
every mismatch near-tie (gap < 0.1 at first diverging token). Cases: G3 base; G8 base; G3 + sql/tools
adapters in one server with base+adapter requests interleaved in one concurrent batch; G3-FP8 + 1 adapter
as a separate verdict whose failure only drops FP8 arms.

## Routes (scripts/v1/routes.py; card change 6)
Runs cv_routes.py (200 half-splits, rng 0) for the six seed-0 adapters at the chosen lr, parses shares,
applies share >= 0.50 (also reports >= 0.75, k=1 flag, none-routed VOID), adds dev base score per domain,
writes `configs/v1/routes.json`. Only the rule/parsing is unit-tested now; no routes.json is written
until real dev scores exist.
