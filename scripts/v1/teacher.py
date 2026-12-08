"""V1 teacher server argv and router entries for the g3 distill teacher (pure; no I/O).

The teacher is the seed-0 LoRA library served like the make_distill teacher in
paper 3: the Granite base under served name "base" plus one LoRA module per
routed domain, named by domain. Each module points at the adapter/ subdir that
train/train.py save() writes inside the seed-0 run dir /lab/runs/<run>/adapter,
with <run> = g3-lora16-<domain>-lr<lora_lr>. Serving flags copy the Part B
station server built by scripts/v1/eval_jobs.py server_args (as used by
scripts/v1/run_eval.py): image mom-lab:v1, VLLM_BATCH_INVARIANT=1, bf16,
max-model-len 8192, gpu-memory-utilization 0.85, seed 0.

usage: import only (argv / routes_yaml); no CLI, no server is started here.
"""
from __future__ import annotations

IMAGE = "mom-lab:v1"  # Part B station image (eval_jobs.IMAGE)
TEACHER_NAME = "mom-v1-teacher-8695"
TEACHER_PORT = 8695
DEFAULT_API_BASE = "http://host-teacher.invalid:8695/v1"


def _format_lr(lr) -> str:
    """2e-4 style run-name suffix (eval_jobs.format_lr); strings already in that form pass through."""
    try:
        s = f"{float(lr):.10e}"
    except (TypeError, ValueError):
        return str(lr)
    mant, exp = s.split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


def run_name(domain: str, lora_lr) -> str:
    """Seed-0 LoRA run name for a routed domain."""
    return f"g3-lora16-{domain}-lr{_format_lr(lora_lr)}"


def adapter_path(domain: str, lora_lr) -> str:
    """Adapter dir written by train.py save(): /lab/runs/<run>/adapter."""
    return f"/lab/runs/{run_name(domain, lora_lr)}/adapter"


def argv(base_model, routed: list, lora_lr: str, gpu_uuid=None,
         name: str = TEACHER_NAME, port: int = TEACHER_PORT) -> list[str]:
    """Teacher server argv (Part B flags); base served as "base", LoRA modules named by domain."""
    a = ["docker", "run", "-d", "--name", name, "-e", "VLLM_BATCH_INVARIANT=1",
         "--gpus", f"device={gpu_uuid}", "-e", f"CUDA_VISIBLE_DEVICES={gpu_uuid}",
         "--shm-size", "16g", "-p", f"{port}:8000",
         "-v", "/models/hf:/models/hf", "-v", "$HOME/mom-lab:/lab",
         "--entrypoint", "vllm", IMAGE, "serve", base_model,
         "--served-model-name", "base",
         "--dtype", "bfloat16", "--max-model-len", "8192",
         "--gpu-memory-utilization", "0.85", "--seed", "0"]
    if routed:
        a += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", str(len(routed)),
              "--lora-modules"] + [f"{d}={adapter_path(d, lora_lr)}" for d in routed]
    return a


def routes_yaml(prefix, routed, api_base: str = DEFAULT_API_BASE) -> str:
    """LiteLLM route block (same format as eval_jobs.route_block) for the teacher routes.

    One entry per model: prefix+"base" -> hosted_vllm/base and prefix+<d> ->
    hosted_vllm/<d> for each routed domain d, all at api_base.
    """
    lines = [f"# >>> {prefix} (v1 granite teacher, temporary)"]
    for served in ["base", *routed]:
        lines += [f"- model_name: {prefix}{served}",
                  f'  litellm_params: {{model: hosted_vllm/{served}, api_base: "{api_base}", '
                  f'api_key: none, timeout: 3600, stream_timeout: 600, max_retries: 0, drop_params: false}}',
                  f'  model_info: {{mode: chat, max_input_tokens: 8192, research_temp: true}}']
    lines.append(f"# <<< {prefix}")
    return "\n".join(lines) + "\n"


# ---------- Deviation 3: merged-checkpoint teacher (no multi-LoRA serving) ----------
def merged_model(domain: str, lora_lr) -> str:
    """The routed domain's seed-0 run root, a merged checkpoint (train.py save())."""
    return f"/lab/runs/{run_name(domain, lora_lr)}"


def argv_merged(model_path: str, served: str, gpu_uuid=None,
                name: str = TEACHER_NAME, port: int = TEACHER_PORT) -> list[str]:
    """Teacher server argv for one merged checkpoint (or the base) served as `served` (a domain name or "base")."""
    return ["docker", "run", "-d", "--name", name, "-e", "VLLM_BATCH_INVARIANT=1",
            "--gpus", f"device={gpu_uuid}", "-e", f"CUDA_VISIBLE_DEVICES={gpu_uuid}",
            "--shm-size", "16g", "-p", f"{port}:8000",
            "-v", "/models/hf:/models/hf", "-v", "$HOME/mom-lab:/lab",
            "--entrypoint", "vllm", IMAGE, "serve", model_path,
            "--served-model-name", served,
            "--dtype", "bfloat16", "--max-model-len", "8192",
            "--gpu-memory-utilization", "0.85", "--seed", "0"]
