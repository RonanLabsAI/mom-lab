"""V1 tokens-per-update matching (preregs/2026-11-27-v1-granite.md, change 3).

For each V1 training mixture, render every row with train.py's own
render() under the Qwen3 tokenizer (paper 3) and the Granite tokenizer,
apply the trainer's drop rule (len(ids) > 8192 or no supervised label),
and report kept/dropped rows and total tokens for each. Granite's
tokens-per-update = the smallest value whose planned update count equals
paper 3's (Qwen3 tokenizer, 65,536) for that mixture, so each arm keeps
paper 3's optimizer-step count exactly; update counts come from train.py's
own make_updates planning (seed 0, micro-tokens 32768, epochs 2). The
token ratio is only the search's starting point.

usage: HF_HUB_OFFLINE=1 python scripts/v1/match_tpu.py [--files F ...] [--out configs/v1/tpu.json]
       [--workers N] [--qwen-model Qwen/Qwen3-1.7B] [--granite-model ibm-granite/granite-4.1-3b]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILES = [
    "data/mixtures/N14M/spec/math.jsonl",
    "data/mixtures/N14M/spec/code.jsonl",
    "data/mixtures/N14M/spec/sql.jsonl",
    "data/mixtures/N14M/spec/tools.jsonl",
    "data/mixtures/N14M/spec/translate.jsonl",
    "data/mixtures/N14M/spec/general.jsonl",
    "data/mixtures/N14M/pooled.jsonl",
]
BASE_TPU = 65536
MAX_LEN = 8192


def load_train(root=ROOT):
    spec = importlib.util.spec_from_file_location("v1_train_for_match", Path(root) / "train" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TRAIN = load_train()


def is_kept(ids, labels) -> bool:
    return len(ids) <= MAX_LEN and any(l != -100 for l in labels)


def expected_updates(lengths, tokens_per_update, micro_tokens=32768, epochs=2, seed=0) -> int:
    """Optimizer updates train.py would plan: make_updates per full epoch, rng carried across epochs."""
    args = SimpleNamespace(micro_tokens=micro_tokens, tokens_per_update=int(tokens_per_update))
    rng = random.Random(seed)
    total = 0
    for _ in range(int(epochs)):
        total += len(TRAIN.make_updates(list(lengths), args, rng))
    return total


def _lengths_for(tok, rows):
    lengths = []
    for ex in rows:
        ids, lab = TRAIN.render(tok, ex, False)
        lengths.append(len(ids) if is_kept(ids, lab) else None)
    return lengths


# --- multiprocessing workers (tokenizers/train module are per-process globals) ---
_QTOK = _GTOK = None


def _init(qwen_name, granite_name, root):
    global _QTOK, _GTOK, TRAIN
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    TRAIN = load_train(root)
    _QTOK = AutoTokenizer.from_pretrained(qwen_name)
    _GTOK = AutoTokenizer.from_pretrained(granite_name)


def _work(lines):
    out = []
    for line in lines:
        ex = json.loads(line)
        q_ids, q_lab = TRAIN.render(_QTOK, ex, False)
        g_ids, g_lab = TRAIN.render(_GTOK, ex, False)
        out.append((len(q_ids) if is_kept(q_ids, q_lab) else None,
                    len(g_ids) if is_kept(g_ids, g_lab) else None))
    return out


def _read_lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [line for line in f if line.strip()]


def compute_lengths(path, qwen_tok=None, granite_tok=None, workers=1, qwen_name="Qwen/Qwen3-1.7B",
                    granite_name="ibm-granite/granite-4.1-3b", chunk=256, root=ROOT):
    lines = _read_lines(path)
    if workers and workers > 1:
        chunks = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
        with mp.Pool(workers, initializer=_init, initargs=(qwen_name, granite_name, str(root))) as pool:
            pairs = [p for part in pool.imap(_work, chunks) for p in part]
    else:
        qt, gt = qwen_tok, granite_tok
        if qt is None or gt is None:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoTokenizer
            qt = qt or AutoTokenizer.from_pretrained(qwen_name)
            gt = gt or AutoTokenizer.from_pretrained(granite_name)
        pairs = []
        for line in lines:
            ex = json.loads(line)
            q_ids, q_lab = TRAIN.render(qt, ex, False)
            g_ids, g_lab = TRAIN.render(gt, ex, False)
            pairs.append((len(q_ids) if is_kept(q_ids, q_lab) else None,
                          len(g_ids) if is_kept(g_ids, g_lab) else None))
    q_lengths = [q for q, _ in pairs if q is not None]
    g_lengths = [g for _, g in pairs if g is not None]
    return q_lengths, g_lengths, len(lines)


def match_steps(g_lengths, target: int, start: int) -> int | None:
    """Smallest tokens-per-update whose planned update count equals target (updates are whole micro-batches,
    so the count is not proportional to tokens; same approach as paper 4's Deviation 7). Bisection on the
    (non-increasing) count; None if no value gives exactly target."""
    lo, hi = max(1024, start // 4), start * 4
    while expected_updates(g_lengths, lo) < target:
        lo //= 2
    while expected_updates(g_lengths, hi) > target:
        hi *= 2
    while hi - lo > 1:  # invariant: count(lo) >= target >= count(hi)
        mid = (lo + hi) // 2
        if expected_updates(g_lengths, mid) > target:
            lo = mid
        else:
            hi = mid
    # hi = smallest value with count <= target; by monotonicity it is the only candidate for an exact hit
    return hi if expected_updates(g_lengths, hi) == target else None


def _rel(path) -> str:
    """Repo-relative path (data/ is a symlink: not resolved); no home paths in committed output."""
    import os
    return os.path.relpath(Path(path).absolute(), ROOT) if Path(path).is_absolute() else str(path)


def summarize(path, q_lengths, g_lengths, rows) -> dict:
    q_tokens, g_tokens = sum(q_lengths), sum(g_lengths)
    est = round(BASE_TPU * g_tokens / q_tokens) if q_tokens else BASE_TPU
    target = expected_updates(q_lengths, BASE_TPU)
    tpu = match_steps(g_lengths, target, est) if q_tokens else BASE_TPU
    if tpu is None:
        raise SystemExit(f"{path}: no tokens-per-update gives exactly {target} Granite updates")
    return {
        "file": _rel(path), "rows": rows,
        "qwen": {"kept_rows": len(q_lengths), "dropped_rows": rows - len(q_lengths), "tokens": q_tokens,
                 "tokens_per_update": BASE_TPU,
                 "expected_updates": expected_updates(q_lengths, BASE_TPU)},
        "granite": {"kept_rows": len(g_lengths), "dropped_rows": rows - len(g_lengths), "tokens": g_tokens,
                    "tokens_per_update": tpu,
                    "expected_updates": expected_updates(g_lengths, tpu)},
        "tokens_per_update_granite": tpu,
    }


def compute_file(path, qwen_tok=None, granite_tok=None, workers=1, **kw) -> dict:
    q_lengths, g_lengths, rows = compute_lengths(path, qwen_tok, granite_tok, workers=workers, **kw)
    return summarize(path, q_lengths, g_lengths, rows)


def label_for(path) -> str:
    return Path(path).stem


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="+", default=None)
    ap.add_argument("--out", default=str(ROOT / "configs" / "v1" / "tpu.json"))
    ap.add_argument("--workers", type=int, default=min(32, mp.cpu_count()))
    ap.add_argument("--qwen-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--granite-model", default="ibm-granite/granite-4.1-3b")
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args(argv)
    paths = [Path(p) for p in a.files] if a.files else [ROOT / p for p in DEFAULT_FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"missing files: {', '.join(missing)}", file=sys.stderr)
        return 2
    mixtures = {}
    for p in paths:
        r = compute_file(p, workers=a.workers, qwen_name=a.qwen_model, granite_name=a.granite_model,
                         chunk=a.chunk)
        mixtures[label_for(p)] = r
        print(json.dumps({label_for(p): r}), flush=True)
    report = {"seed": 0, "micro_tokens": 32768, "epochs": 2, "base_tokens_per_update": BASE_TPU,
              "max_len": MAX_LEN, "qwen_model": a.qwen_model, "granite_model": a.granite_model,
              "mixtures": mixtures}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
