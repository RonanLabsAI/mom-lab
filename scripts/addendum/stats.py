"""Locked statistics for the addendum (preregs/2026-11-26-addendum-baselines.md, "Statistics").

As content/PART_D_PREREG.md and the gate: per-item 0/100 (translate: sentence chrF++), per-item mean over the runs
of a system, paired bootstrap with 2,000 resamples drawn once per test family from numpy.random.default_rng(0),
95% percentile CI. Item bootstrap: resample items. Cluster bootstrap (gate section 4.6 scheme, scripts/gate/
gate_analysis.py boot_indices): resample clusters with replacement, then items with replacement within each drawn
cluster. Multi-benchmark composites (B3 core, para2): resample within each benchmark, then the equal-domain composite
(scripts/partb_analysis.py comp), exactly as the locked Part B/C analyses.

Decision wording (fixed; d = comparator minus arm, comparator = library or adapter, margin 2.0):
  "arm ahead"                 CI high < 0
  "matched, <x> ahead"        CI low > 0 and CI high < 2.0    (both conditions hold)
  "matched"                   CI high < 2.0 otherwise
  "<x> ahead"                 CI low > 0 otherwise
  "no direction"              anything else; reported as d [lo, hi] with no direction word
"matched" requires the CI high of (comparator minus arm) below 2.0 and nothing else: the comparator is at most
2 points ahead. Ties in "best arm" go to the arm listed first.
"""
from __future__ import annotations

import numpy as np

NB, MARGIN = 2000, 2.0


def item_indices(n: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(NB)]


def cluster_indices(keys: list, seed: int = 0) -> list:
    """Two-stage cluster bootstrap, identical to scripts/gate/gate_analysis.py boot_indices (cluster part)."""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    ks = sorted(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(NB):
        pick = rng.integers(0, len(ks), len(ks))
        idx = []
        for k in pick:
            m = groups[ks[k]]
            idx.extend(np.asarray(m)[rng.integers(0, len(m), len(m))])
        out.append(np.asarray(idx))
    return out


def bench_indices(sizes: dict, seed: int = 0) -> list:
    """Within-benchmark resampling, the draw order of scripts/partb_analysis.py: per resample, benches in order."""
    rng = np.random.default_rng(seed)
    return [{b: rng.integers(0, n, n) for b, n in sizes.items()} for _ in range(NB)]


def comp(arr: dict, bset: dict, idx: dict | None = None) -> float:
    """Equal-domain composite (scripts/partb_analysis.py comp)."""
    ds = {}
    for b, d in bset.items():
        x = arr[b] if idx is None else arr[b][idx[b]]
        ds.setdefault(d, []).append(x.mean())
    return float(np.mean([np.mean(v) for v in ds.values()]))


def diff_ci(A, B, idx):
    """A, B: per-item arrays (same order); idx: list of index arrays. -> (diff, lo, hi)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    bs = np.array([A[i].mean() - B[i].mean() for i in idx])
    return float(A.mean() - B.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def comp_diff_ci(A: dict, B: dict, bset: dict, idx: list):
    bs = np.array([comp(A, bset, i) - comp(B, bset, i) for i in idx])
    return comp(A, bset) - comp(B, bset), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def wording(lo: float, hi: float, x: str = "library", margin: float = MARGIN) -> str:
    if hi < 0:
        return "arm ahead"
    if lo > 0 and hi < margin:
        return f"matched, {x} ahead"
    if hi < margin:
        return "matched"
    if lo > 0:
        return f"{x} ahead"
    return "no direction"


def best(scores: dict, order: list):
    """Highest mean among order (all must be present); ties go to the arm listed first."""
    if not all(c in scores for c in order):
        return None
    return max(order, key=lambda c: (float(np.mean(scores[c])), -order.index(c)))
