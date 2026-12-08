# mom-lab: Mixture of Models on desk hardware

Stephen J. Ronan, MD - RonanLabs

> **Preregistered locally; timestamps not externally verifiable.**
> The preregistrations, addenda and freeze manifests in this repository were written and hashed before the runs
> they govern, but only on our own machines. Nobody outside the lab can check those timestamps. Read them as
> locked plans with a local paper trail, not as externally timestamped preregistrations. From 2026-11-14,
> new work is preregistered in a public repository before it runs.

mom-lab asks one question: can a small frozen base model plus a few routed specialists do the job of the next
model size up? It runs on the RonanLabs fleet (two DGX Station GB300s with RTX PRO 6000s, DGX Spark GB10s). The
main study uses Qwen3 (1.7B, 4B, 8B, plus 14B and 32B as references), and a locked second-family replication repeats
the six-domain comparison on IBM Granite 4.1 (3B vs 8B). Every comparison is paired by item and
bootstrapped (2,000 resamples, 95% percentile CI). Outputs are deterministic on the scored evaluators: vLLM
batch-invariant mode gave byte-identical greedy outputs across the two RTX PRO 6000s (9,262/9,262 dev items) and
in an initial 1,179-prompt Qwen3-1.7B check across Spark and GB300; a subsequent four-device audit on Qwen3-4B
([arXiv:2612.01085](https://arxiv.org/abs/2612.01085)) found compile-cache sensitivity under batch-invariant mode
on GB300 while RTX PRO 6000, GB10 and RTX 5080 stayed byte-identical, and all scored runs here ran on RTX PRO 6000s.

Short version: size buys knowledge, and specialists buy skills. Where a task needs a strict output format, a
small adapter beats much bigger prompted models. Where the task is arithmetic over a note, one worked example in
the prompt beats the adapter.

## Results

All numbers are test split unless marked. Sources: `results/analysis/*.json` and `notebook/`.

### Niche skills (Part D-C and D-F)

| Task (n) | 4B + LoRA adapter | Best prompted 8B | Qwen3-32B thinking | Output tokens per item, adapter vs best 8B |
|---|---|---|---|---|
| METAR to 14-field JSON, all fields exact (1,000) | **99.8** | 83.2 (few-shot + thinking) | 88.9 (one seed) | 143 vs 1,664 (11.6x fewer); 32B thinking 937 |
| MedCalc-Bench v1.2 accuracy (1,100) | 58.7 | **79.8** (few-shot + thinking) | 60.0 | 508 vs 2,209 |

- METAR: the adapter beats the best 8B condition by +16.7 [+15.0, +18.5] and 32B thinking by +10.9 [+9.1,
  +13.0]. A 1.7B adapter also beats the best 8B (+15.9 [+14.2, +17.7]). Caveat disclosed before the F runs: the
  untouched 8B often wrote times as "0355" instead of "03:55". Accepting that format moves zero-shot 8B from 2.1
  to 18.5, and the rest of its errors are field content (flight category, temperature and dewpoint, wind).
- MedCalc reverses. 8B few-shot + thinking beats the adapter by 21.2 [18.6, 23.9]. 4B with one worked example and
  no training (65.2) also beats the 4B adapter. On this task one worked example in the prompt did better than
  training on 9,827 notes.
- Constrained-decoding gate (Part G, locked in `preregs/2026-11-14-metar-schema-gate.md`, run 2026-11-13/14 PT):
  with a JSON schema under XGrammar, no untouched 8B or 32B arm came within 2 points of the adapter. The best,
  32B with thinking under the schema, scored 89.6 at 935 tokens per item; the adapter leads it by +10.2 [+8.4, +12.2]
  (n = 1,000). Constrained arms without thinking write about as many tokens as the adapter (139-159) but score
  20.4-66.2. The schema helped only where the error was format (zero-shot 8B 2.1 -> 20.4). The 11.6x figure above is
  against a thinking trace; against the best constrained arm the ratio is 6.5x. Deviations:
  `content/PART_G_DEVIATIONS.md` (three, none changing an arm or test). Result file:
  `results/analysis/gate_metar_schema.json`.

### Fresh SQL and tools (Part D-B; Spider n=2,000, BFCL live n=1,292)

- 4B + adapter library vs untouched 8B on SQL: +6.65 [+4.75, +8.52]. On tools it is non-inferior (+2.09 [+0.18,
  +3.97]).
- Caveat 1: Spider train is in our SQL training data, so this is a held-out-items test, not a held-out-dataset
  test. Spider dev items inside sql-create-context were removed (1,055 dropped).
- Caveat 2: a single pooled 4B fine-tune (75.1) and a distilled 4B (74.5) match or beat the library (74.1) on SQL.
  The library's advantage is that it does not lose other subjects (Part B), not that it gains more SQL.

### Six-domain study (Parts A-C, Qwen3-1.7B and 4B)

- Part A (dev only): keep the untouched base always on and switch in specialists only where they beat it (SQL and
  tools). Pooled retraining and merged specialists lose skills the base already had. Routing is not the hard part:
  a rule router and a small embedding router keep nearly all of the perfect-routing gain.
- Part B (test, frozen manifest `5b61273f...`): every primary hypothesis came back INCONCLUSIVE except H2-4bit,
  which FAILED (4B + LoRA vs 4-bit 8B on paraphrases: -5.34 [-8.41, -2.42]). Most of the open components are
  on the paraphrase set. H2 (4B + LoRA vs 8B, non-inferiority margin -2) also misses on core: -1.40 [-2.48,
  -0.27].
- Part C (fresh 1,562-item paraphrase set): the 1.7B replay library passes every component (fresh paraphrase vs
  base +4.02 [+2.34, +5.67], non-inferior to pooled +0.56 [-0.83, +2.02]).
- Nulls kept at full weight: merging (all merges below pooled), rank 64/128 over rank 16 (all 8 tests
  inconclusive), self-distilled replay in a routed library (FAIL, -0.50 [-0.82, -0.21]).

### Addendum baselines and thinking (B1-B6, exploratory) and sensitivity analyses

- Locked in `preregs/2026-11-26-addendum-baselines.md` (`artifacts/ADDENDUM_FREEZE.sha256`, deviations in
  `content/PART_ADDENDUM_DEVIATIONS.md`; results in `results/analysis/addendum_*.json` and
  `results/analysis/{seed_cluster,margin_sensitivity,prefill_tokens,appendix_tables}.json`).
- **METAR (B1, B4):** untouched 4B under the gate schema reaches 62.3% (five-shot + thinking); adding a one-page
  statement of the decoding rules lifts zero-shot 32B with thinking and schema to 95.0% at 918 output tokens,
  still 4.83 points [3.53, 6.27] behind the 4B adapter (99.8%, 143 tokens).
- **SQL (B2):** per-database XGrammar SQL grammars and execution-guided selection move untouched 8B on Spider to
  67.55 and 67.95, leaving the 4B library (74.10) ahead by 6.15 [3.13, 9.13].
- **Routed few-shot and thinking (B3, B6):** untouched 4B thinking comes within a point of the library on Spider
  (73.15 vs 74.10) and beats it on BIRD SQL and BFCL tool calling at 10 to 25 times the output tokens (474-1,032 vs
  42-70); two-stage reasoning (base thinks, adapter answers) matches or slightly beats thinking alone on SQL/tools
  (Spider 75.28, BFCL 82.71) but collapses on METAR to 38.2% when misled by base reasoning.

### Second model family: IBM Granite 4.1 (V1, locked follow-up)

- Locked in `preregs/2026-11-27-v1-granite.md` (`artifacts/V1_FREEZE*.sha256`; results in
  `results/analysis/v1_test_embed-lr.json`, diffs to Part B frozen scripts in `scripts/v1/partb_v1_updates.patch`).
- Repeats the six-domain Part B suite (core, para, mixed) on `ibm-granite/granite-4.1-3b` vs `granite-4.1-8b`
  (serving-memory ratio 0.427, 8.07 vs 18.93 GB; same two routed domains SQL and tools chosen on dev).
- Across 12 replication components, 10 Granite-minus-Qwen3-4B diff-in-diff 95% CIs include 0. H1-G is INCONCLUSIVE
  (misses only para vs base +1.27 [-0.46, 2.93]); H3-G PASSES (core +2.37 [1.57, 3.19] over distilled, diff-in-diff
  +1.57 [0.34, 2.75]); H2-G FAILS on para (-5.88 [-8.79, -3.06]) and trails 8B more on mixed (diff-in-diff -4.78
  [-7.64, -1.75]).

## Data and adapters on Hugging Face

- Dataset: [RonanLabs/mom-lab-metar-medcalc](https://huggingface.co/datasets/RonanLabs/mom-lab-metar-medcalc).
  METAR (train 8,000, dev 300, test 1,000, plus the 5-shot prompt variants), MedCalc-Bench v1.2 derived (train
  9,827, dev 300, test 1,100; CC BY-SA 4.0) and Pre-Flight (dev 60, test 240; MIT, Airside Labs), byte-identical
  to `data_partd_c/SHA256SUMS`, plus the test generations of the six 4B adapters. Licences per part are on the
  dataset card.
- Adapters: [RonanLabs/mom-lab-qwen3-4b-adapters](https://huggingface.co/RonanLabs/mom-lab-qwen3-4b-adapters).
  Rank-16 LoRA adapters for `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`: METAR
  (seeds 0-2, Apache-2.0) and MedCalc (seeds 0-2, CC BY-SA 4.0). The base weights are not included or relicensed.
- Not uploaded: the 20% replay mixtures (they include OPUS-100 samples, licence unresolved), the MedCalc few-shot
  prompt files (their exemplars come from a repository without a licence file), raw downloads and NOTAM probes.

## Layout

| Path | What it holds |
|---|---|
| `GOAL.md`, `CONTRACT.md` | Study goal, eval protocol v2, data and harness contract |
| `content/PART_*_PREREG.md`, `content/PART_D_*_ADDENDUM.md`, `content/PART_D_DEVIATIONS.md` | Locked plans and every deviation |
| `artifacts/*.sha256` | Freeze manifests: code, configs, test files, weight and adapter hashes |
| `notebook/` | Dated lab notebook (PT) |
| `harness/`, `harness_d/` | Generation, scoring and aggregation (`harness_d` adds METAR, MedCalc, Pre-Flight) |
| `scripts/data/`, `scripts/partd_c/`, `scripts/partd_f/` | Deterministic data builders |
| `scripts/*_analysis.py` | Frozen analysis scripts, one per part |
| `results/<step>/<run>/scores.json`, `results/analysis/*.json` | Per-item correctness and test verdicts |
| `train/` | The training loop (full fine-tune and LoRA) |
| `paper/` | Paper 3 manuscript (`main.tex`, `main.bbl`, `refs.bib`, `figures/`, `abstract-arxiv-form.txt`) |
| `preregs/` | Locked preregistrations and follow-up cards (gate, addendum B1-B6, Granite 4.1 V1) |
| `scripts/addendum/`, `scripts/paper/`, `scripts/v1/` | Addendum, sensitivity/paper-table, and Granite V1 scripts |
| `RELEASE.md`, `LICENSES.md` | What ships, what does not, and under which licence |

Not in git: raw downloads, built training mixtures, model generations (`results/**/gen/`), weights and adapters.
See `RELEASE.md`. The Part D-C/D-F data, the 4B adapter generations and the 4B adapters are on Hugging Face (above).

## Rerun

1. Environment: Python 3.12, `python3 -m venv .venv && .venv/bin/pip install -r harness/requirements.txt`. Do not
   change pins without checking that file. Serving image: `docker/Dockerfile` (vLLM nightly `af7f9488`).
2. Data: `scripts/data/fetch_raw.sh` and `scripts/data/*.py` (Parts A-B), `scripts/partd_c/build_all.sh` (METAR,
   MedCalc, Pre-Flight; network needed, no GPU). The METAR, MedCalc and Pre-Flight eval files rebuild
   byte-identical (`sha256sum -c data_partd_c/SHA256SUMS`, checked again 2026-11-13).
3. Serve with batch-invariant vLLM: `VLLM_BATCH_INVARIANT=1 vllm serve <model> --max-model-len 8192 --seed 0`.
4. Generate and score:
   `.venv/bin/python -m harness_d.generate --endpoint <url>/v1 --model <name> --run-id <run> --step <step> --split test --allow-test --data-root data_partd_c --domains aviation,medcalc,avknow`
   then `.venv/bin/python -m harness_d.aggregate --data-root data_partd_c --run-id <run> --step <step> --split test`.
5. Analysis: `.venv/bin/python -P scripts/partd_f_analysis.py` (and the other `scripts/*_analysis.py`). Check the
   locks first with `scripts/release/verify_freezes.sh`.

## Licences

Code: Apache-2.0 (see `LICENSE`). Release preparation and remaining publication steps are in `RELEASE-CHECKLIST.md`. Data keeps its source licences (`LICENSES.md`, `DATA-LICENSE.md`). Anything derived
from MedCalc-Bench is CC BY-SA 4.0, and we treat MedCalc adapters the same way. METAR reports are US government
observations from the Iowa Environmental Mesonet archive. Pre-Flight is MIT (Airside Labs). Qwen3 and IBM Granite
4.1 weights are Apache-2.0. The NOTAM datasets we looked at have no licence, so we did not use or redistribute them.

## AI assistance

Agents designed, ran, and drafted this work under PI supervision; the PI verified every number and is responsible
for every claim.
