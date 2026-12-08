"""V1 trainer smoke (preregs/2026-11-27-v1-granite.md, "Smoke and stop rules").

Meant to run INSIDE the mom-lab:v1 container on a GPU (cwd /lab, repo mounted
at /lab and models at /models/hf, as scripts/train_run.sh lays it out):

  python3 scripts/v1/trainer_smoke.py --model /models/hf/ibm-granite__granite-4.1-3b

Steps, per arm (LoRA r16 lr 2e-4 with the sql tokens-per-update, and full
fine-tune lr 2e-5 --grad-ckpt with the pooled tokens-per-update):
held-out = the last 64 rows of spec/sql.jsonl (never in the training subset)
plus 10 held-out prompts; the untouched model's held-out loss by
train.chunked_loss must equal the model's own forward loss to 1e-3 under
bf16 autocast with gradient checkpointing on; train.py runs as a subprocess
on a prefix of spec/sql.jsonl with --limit chosen so >= 30 updates happen;
one backward on the held-out batch for the trained model must give finite,
non-zero gradients on every trainable parameter; the reloaded checkpoint's
held-out loss must fall vs the untouched model and equal the in-memory
trained loss to 1e-3; greedy generation on the 10 prompts must end with
<|end_of_text|> on >= 9/10. Prints one JSON line; exit 0 = pass.

The pure parts (held-out selection, update planning, pass/fail logic,
gradient and generation checks, loss agreement) are unit-tested on CPU.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
EOS_TEXT = "<|end_of_text|>"


def load_train(root=ROOT):
    spec = importlib.util.spec_from_file_location("v1_train_for_smoke", Path(root) / "train" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TRAIN = load_train()


# ---------- pure helpers (unit-tested) ----------
def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_heldout(rows, n=64, prompt_n=10):
    """Held-out rows are the LAST n rows; prompts are the first prompt_n of them (user turn only)."""
    if len(rows) <= n:
        raise ValueError(f"need more than {n} rows, got {len(rows)}")
    held = rows[-n:]
    prompts = [{"id": r.get("id"), "messages": [dict(m) for m in r["messages"][:-1]]} for r in held[:prompt_n]]
    return held, prompts


def count_updates(lengths, tokens_per_update, epochs=2, micro_tokens=32768, seed=0) -> int:
    args = SimpleNamespace(micro_tokens=micro_tokens, tokens_per_update=int(tokens_per_update))
    rng = random.Random(seed)
    total = 0
    whole = int(math.floor(epochs))
    for _ in range(whole):
        total += len(TRAIN.make_updates(list(lengths), args, rng))
    frac = epochs - whole
    if frac > 0:
        ups = TRAIN.make_updates(list(lengths), args, rng)
        total += max(1, int(len(ups) * frac))
    return total


def min_limit_for_updates(lengths, tokens_per_update, min_updates=30, epochs=2, micro_tokens=32768, seed=0) -> int:
    """Smallest prefix length whose planned updates >= min_updates (len(lengths) if unreachable)."""
    if count_updates(lengths, tokens_per_update, epochs, micro_tokens, seed) < min_updates:
        return len(lengths)
    lo, hi = 1, len(lengths)
    while lo < hi:
        mid = (lo + hi) // 2
        if count_updates(lengths[:mid], tokens_per_update, epochs, micro_tokens, seed) >= min_updates:
            hi = mid
        else:
            lo = mid + 1
    return lo


def arm_pass(m: dict, tol=1e-3) -> tuple[bool, list]:
    fails = []
    if abs(m["loss_chunked"] - m["loss_forward"]) > tol:
        fails.append("loss_agreement")
    if not m["loss_after"] < m["loss_before"]:
        fails.append("loss_not_fallen")
    if abs(m["loss_reloaded"] - m["loss_in_memory"]) > tol:
        fails.append("reload_mismatch")
    if not m["grad_ok"]:
        fails.append("gradients")
    if m["gen_total"] <= 0 or m["gen_ended"] / m["gen_total"] < 0.9:
        fails.append("generation")
    return (not fails, fails)


def check_gradients(model):
    """(ok, {name: ok}) over trainable parameters: grad present, finite, non-zero norm."""
    import torch
    status = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = p.grad
        status[name] = bool(g is not None and torch.isfinite(g).all().item() and float(g.norm()) > 0.0)
    return (bool(status) and all(status.values()), status)


def ends_with_eos(ids, eos_id) -> bool:
    return bool(ids) and int(ids[-1]) == int(eos_id)


def generation_count(sequences, eos_id) -> int:
    return sum(1 for s in sequences if ends_with_eos(s, eos_id))


def pad_batch(rendered, pad_id):
    import torch
    maxlen = max(len(ids) for ids, _ in rendered)
    ids = torch.full((len(rendered), maxlen), int(pad_id), dtype=torch.long)
    lab = torch.full((len(rendered), maxlen), -100, dtype=torch.long)
    att = torch.zeros((len(rendered), maxlen), dtype=torch.long)
    for r, (i, l) in enumerate(rendered):
        ids[r, :len(i)] = torch.tensor(i, dtype=torch.long)
        lab[r, :len(l)] = torch.tensor(l, dtype=torch.long)
        att[r, :len(i)] = 1
    return ids, att, lab


def heldout_losses(model, batch):
    """(chunked_loss, model-forward loss) on a padded (ids, att, lab) batch, no grad."""
    import torch
    ids, att, lab = batch
    n_sup = int((lab[:, 1:] != -100).sum())
    with torch.no_grad():
        chunked = TRAIN.chunked_loss(model, ids, att, lab, n_sup)
        forward = model(input_ids=ids, attention_mask=att, labels=lab).loss
    return float(chunked), float(forward)


def tpu_for(tpu: dict, label: str) -> int:
    src = tpu.get("mixtures") or tpu.get("files") or tpu
    entry = src[label]
    if isinstance(entry, dict):
        v = entry.get("tokens_per_update_granite")
        if v is None:
            v = entry["granite"]["tokens_per_update"]
        return int(v)
    return int(entry)


# ---------- GPU/container parts ----------
def _autocast(device):
    import contextlib
    import torch
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _load_model(path, device, grad_ckpt=False):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return model


def _loss(model, batch, device, grad=False):
    ids, att, lab = (t.to(device) for t in batch)
    n_sup = int((lab[:, 1:] != -100).sum())
    ctx = _autocast(device) if not grad else _autocast(device)
    if grad:
        with ctx:
            loss = TRAIN.chunked_loss(model, ids, att, lab, n_sup)
        loss.backward()
        return float(loss.detach())
    with ctx:
        return heldout_losses(model, (ids, att, lab))[0]


def _train_subprocess(args, arm, tpu_value, raw_limit, work):
    out = work / arm
    cmd = [sys.executable, "train/train.py", "--model", args.model, "--data", args.data,
           "--out", str(out), "--lr", str(arm_lr(args, arm)), "--epochs", "2",
           "--micro-tokens", "32768", "--seed", "0", "--tokens-per-update", str(tpu_value),
           "--limit", str(raw_limit)]
    if arm == "lora":
        cmd += ["--lora-rank", "16"]
    else:
        cmd += ["--grad-ckpt"]
    log = work / f"{arm}.log"
    with log.open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=str(args.root), stdout=lf, stderr=subprocess.STDOUT).returncode
    steps = 0
    log_file = out / "train_log.jsonl"
    if log_file.is_file():
        steps = sum(1 for _ in log_file.open(encoding="utf-8"))
    return rc, steps, out


def arm_lr(args, arm):
    return args.lora_lr if arm == "lora" else args.full_lr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/models/hf/ibm-granite__granite-4.1-3b")
    ap.add_argument("--data", default="data/mixtures/N14M/spec/sql.jsonl")
    ap.add_argument("--tpu", default="configs/v1/tpu.json")
    ap.add_argument("--work-dir", default="runs/v1-trainer-smoke")
    ap.add_argument("--root", default=".")
    ap.add_argument("--lora-lr", default="2e-4")
    ap.add_argument("--full-lr", default="2e-5")
    ap.add_argument("--min-updates", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    a.root = Path(a.root)

    import torch
    from transformers import AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpu = json.loads((a.root / a.tpu).read_text(encoding="utf-8")) if not Path(a.tpu).is_absolute() \
        else json.loads(Path(a.tpu).read_text(encoding="utf-8"))
    rows = read_rows(a.root / a.data if not Path(a.data).is_absolute() else a.data)
    held, prompts = split_heldout(rows, 64, 10)
    tok = AutoTokenizer.from_pretrained(a.model)
    eos_id = tok.convert_tokens_to_ids(EOS_TEXT)
    rendered_held = [TRAIN.render(tok, r, False) for r in held]
    rendered_held = [(i, l) for i, l in rendered_held if len(i) <= 8192 and any(x != -100 for x in l)]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    batch = pad_batch(rendered_held, pad)

    # untouched model: chunked vs forward loss, bf16 autocast + gradient checkpointing
    model = _load_model(a.model, device, grad_ckpt=True)
    model.eval()
    with _autocast(device):
        chunked, forward = heldout_losses(model, tuple(t.to(device) for t in batch))
    loss_before = chunked
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if abs(chunked - forward) > 1e-3:  # stop rule: do not train on a mismatched loss
        print(json.dumps({"pass": False, "fails": ["loss_agreement"],
                          "loss_chunked": chunked, "loss_forward": forward}))
        return 1

    # kept lengths over the training prefix (expanding until both arms can reach the update floor)
    train_rows = rows[:-64]
    kept_lengths, kept_raw = [], []
    need = {"lora": tpu_for(tpu, "sql"), "full": tpu_for(tpu, "pooled")}
    limits = {}
    for start in range(0, len(train_rows), 1024):
        for j, r in enumerate(train_rows[start:start + 1024], start=start):
            ids, lab = TRAIN.render(tok, r, False)
            if len(ids) <= 8192 and any(x != -100 for x in lab):
                kept_lengths.append(len(ids)); kept_raw.append(j)
        for arm, tpu_v in need.items():
            if arm not in limits and count_updates(kept_lengths, tpu_v) >= a.min_updates:
                k = min_limit_for_updates(kept_lengths, tpu_v, min_updates=a.min_updates)
                limits[arm] = kept_raw[k - 1] + 1
        if len(limits) == len(need):
            break
    if len(limits) < len(need):
        print(json.dumps({"pass": False, "fails": ["insufficient_rows_for_updates"], "limits": limits}))
        return 1
    work = (a.root / a.work_dir) if not Path(a.work_dir).is_absolute() else Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    report = {"pass": False, "model": a.model, "heldout_rows": len(rendered_held),
              "loss_before": loss_before, "loss_chunked": chunked, "loss_forward": forward,
              "limits": limits, "arms": {}}
    all_ok = abs(chunked - forward) <= 1e-3
    for arm in ("lora", "full"):
        rc, steps, out = _train_subprocess(a, arm, need[arm], limits[arm], work)
        entry = {"returncode": rc, "steps": steps, "checkpoint": str(out)}
        report["arms"][arm] = entry
        if rc != 0 or steps < a.min_updates:
            entry["fails"] = ["train_subprocess"]
            all_ok = False
            continue
        trained = _load_model(str(out), device, grad_ckpt=True)
        trained.train()
        _loss(trained, batch, device, grad=True)
        grad_ok, _ = check_gradients(trained)
        trained.eval()
        loss_in_memory = _loss(trained, batch, device)
        # generation on the trained (in-memory) model
        trained.gradient_checkpointing_disable()
        trained.config.use_cache = True
        gen = []
        for p in prompts:
            text = tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ins = tok(text, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.no_grad(), _autocast(device):
                made = trained.generate(**ins, max_new_tokens=a.max_new_tokens, do_sample=False,
                                        pad_token_id=pad, eos_token_id=eos_id)
            gen.append(made[0][ins["input_ids"].shape[1]:].tolist())
        del trained
        if device.type == "cuda":
            torch.cuda.empty_cache()
        reloaded = _load_model(str(out), device, grad_ckpt=True)
        reloaded.eval()
        loss_reloaded = _loss(reloaded, batch, device)
        del reloaded
        if device.type == "cuda":
            torch.cuda.empty_cache()
        metrics = {"loss_chunked": chunked, "loss_forward": forward, "loss_before": loss_before,
                   "loss_after": loss_in_memory, "loss_in_memory": loss_in_memory,
                   "loss_reloaded": loss_reloaded, "grad_ok": bool(grad_ok),
                   "gen_ended": generation_count(gen, eos_id), "gen_total": len(gen)}
        ok, fails = arm_pass(metrics)
        entry.update(metrics, fails=fails, passed=ok)
        all_ok = all_ok and ok
    report["pass"] = bool(all_ok)
    print(json.dumps(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
