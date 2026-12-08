---
id: mom-addendum-baselines
title: "Addendum baselines B1-B4: 4B + schema on METAR, constrained and execution-guided SQL, routed few-shot and thinking, METAR rules in the prompt"
hardwareClass: rtx6000
valueType: bench
units: gate6000:1
budgetCap: 14
fingerprint: qwen3-4b+qwen3-8b+qwen3-32b+pt4-lora16-sql;vllm-0.30.1rc1.dev245+gaf7f9488c;xgrammar-0.2.7;batch-invariant;metar-test-v1;schema-v1;spider-partdB-2000;sql-grammar-v1;b3-exemplars-v1;router-e5lr;metar-rules-v1
lane: L2
template: none
preregUrl: pending
productType: standard
priority: 1
---

# Locked follow-up: addendum baselines B1-B4 (exploratory)

Drafted 2026-11-26 PT from `docs/superpowers/plans/2026-11-26-mom-arxiv.md` (Tasks B0-B4) and the Gemini plan review
(`docs/reviews/2026-11-26-gemini-plan.md`), before any addendum output exists.
**Written after all prior results.** Every Part A-F result, the Part G gate result ("Stands", d = +10.2 [+8.4, +12.2]),
every per-item score those analyses used, and the Part D-B scores of the untouched 4B (63.5), 8B (67.45) and the 4B
library (74.1) on the same 2,000 Spider items were known when this card was written. It is a locked follow-up, not a
preregistration in the strict sense. **Preregistered locally; timestamps not externally verifiable.** Its only
timestamp is the local git commit that freezes `artifacts/ADDENDUM_FREEZE.sha256` (commit and manifest hash go in the
notebook of the PT date of the freeze).

Every result below is **exploratory**. No locked verdict (Parts A-F PASS/FAIL/INCONCLUSIVE, the gate's G1-G3 and
"Stands") changes because of it, in either direction. The paper labels these rows exploratory.

What was looked at while writing this card and its code, and what was not: test-split prompts (to route items with the
frozen router and to build prompt files); the Spider train and dev gold queries (grammar development); the gate and
Part D-B/C/F analysis JSONs. Not looked at: any model output on the Part D-B test items, and the 2,000 Part D-B test
gold queries were never run through the grammar (that is the one-time VOID gate below).

## Why

The paper's title asks "adapter, example, or bigger model?". Reviewers (Grok 2026-11-14, Gemini 2026-11-25) asked for
four baselines the locked parts did not run: (B1) the 4B METAR base with the gate's schema, so training is compared
with format on the same base; (B2) constrained and execution-guided decoding for SQL, the standard alternatives to
training for text-to-SQL; (B3) routed few-shot and thinking on the main suite, which never tested examples; (B4)
METAR with the gold decoder's rules written in the prompt.

## Serving (every arm; identical to the gate)

vLLM `0.30.1rc1.dev245+gaf7f9488c` (image `vllm/vllm-openai:nightly-af7f9488c2210d67e1033ecdc845b087ee7fe92b`),
`VLLM_BATCH_INVARIANT=1`, bf16, `--seed 0`, `--gpu-memory-utilization 0.85`, `--max-model-len 32768`, structured outputs
`{"backend": "xgrammar", "enable_in_reasoning": false}`, xgrammar 0.2.7; thinking servers add `--reasoning-parser qwen3`.
One RTX PRO 6000 Max-Q on Station LEFT, selected by UUID and verified by name after every server start, the GB300 process
set checked unchanged (Part G deviation 1 practice). The B2 library server adds
`--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules pt4-lora16-sql-lr2e-4{,-s1,-s2}=/lab/adapters/...` (the
Part D-B adapters, read-only mount); each request names one adapter. Requests go only through the research LiteLLM
(127.0.0.1:4001, the router the gate used), routes in `docs/addendum/litellm-routes.yaml` with route-scoped
`drop_params: false`; the production router is not touched. Launcher `scripts/addendum/run_addendum.py`
(`check`, `smoke`, `main`), job list `configs/addendum/addendum_jobs.txt` (47 jobs, checked by
`scripts/addendum/jobs.py validate` and `tests/test_addendum_jobs.py`), generation `scripts/addendum/addendum_generate.py`
(`harness_d.generate` plus only the request fields stated below; every record also keeps `usage.prompt_tokens`).
Scorers unchanged: `harness_d/score/metar.py`, `sql.py` (Part D-B execution accuracy), `tools.py`, and the core/para2
scorers.

Max new tokens: 4,096 for every non-thinking request (as Part D-B, the core suite and the gate); 16,384 for thinking
(as Part F and the gate). Thinking sampling: T 0.6, top_p 0.95, top_k 20, seed 0 (the gate's). Truncations count as
wrong (harness rule) and are reported per arm. `n_out_tokens` is `usage.completion_tokens` (includes reasoning tokens in
this vLLM; checked on the gate's smoke outputs); a thinking arm averaging under 300 is marked "token counts unreliable".

## Statistics (all blocks; `scripts/addendum/stats.py`)

As `content/PART_D_PREREG.md` and the gate: per-item 0/100 (translate: sentence chrF++), per-item mean over the runs of
a system, paired bootstrap, 2,000 resamples drawn once per test family from `numpy.random.default_rng(0)`, 95%
percentile CI. Item bootstrap resamples items; the cluster bootstrap is the gate's (section 4.6) scheme: resample
clusters, then items within each drawn cluster. B3 composites resample within each benchmark and recompute the locked
equal-domain composite (`scripts/partb_analysis.py comp`). "Best arm" = highest test mean; ties go to the arm listed
first in the block's table. Picking the best arm after the fact makes "adapter/library ahead" harder and "matched"
easier; this is stated with each result.

**Decision wording (fixed now, every block).** d = comparator (adapter or library) minus arm, margin 2.0:
"arm ahead" if CI high < 0; "matched, <comparator> ahead" if CI low > 0 and CI high < 2.0; "matched" if CI high < 2.0
otherwise; "<comparator> ahead" if CI low > 0 otherwise; anything else is reported as "d = D [lo, hi]" with no direction
word. "matched" needs the CI high of (comparator minus arm) below 2.0 and nothing else. ("arm ahead" is not in the plan;
it is added so an arm that is significantly better is not called "matched".)

## B1: untouched Qwen3-4B + schema v1 on METAR (gate path)

Seven arms on the 1,000 METAR test items, exactly the gate's prompts, schema v1 (`configs/gate/metar_schema.json`)
and request field (`response_format` json_schema, strict).

| run id (step `addB1`) | prompt (root) | thinking | decoding | schema | role |
|---|---|---|---|---|---|
| `gate-qwen3-4b-zs-free` | zero-shot, fenced (`data_partd_c`) | off | greedy | no | parity control |
| `gate-qwen3-4b-fs-free` | 5-shot, fenced (`data_partd_f`) | off | greedy | no | same-server control |
| `gate-qwen3-4b-zs-schema` | zero-shot, raw (`data_gate_zs`) | off | greedy | yes | primary |
| `gate-qwen3-4b-fs-schema` | 5-shot, raw (`data_gate_fs`) | off | greedy | yes | primary |
| `gate-qwen3-4b-fsthink-schema-s0` | 5-shot, raw | on | T 0.6, seed 0 | yes, after `</think>` | primary |
| `gate-qwen3-4b-think-schema-s0` | zero-shot, raw | on | T 0.6, seed 0 | yes, after `</think>` | primary (32B's best arm shape) |
| `gate-qwen3-4b-fsthink-free-s0` | 5-shot, fenced | on | T 0.6, seed 0 | no | same-server thinking control |

Comparator x = `4B+metar` (Part D-C `pt4-lora16-metar-lr2e-4{,-s1,-s2}`, per-item mean over 3 training seeds), not rerun.

**Parity (stop rule).** `gate-qwen3-4b-zs-free` is the first job of the queue and must reproduce Part D-C
`base-qwen3-4b` METAR outputs 1,000/1,000 byte-identical; otherwise the queue stops before any other job, the cause is
investigated and logged as a deviation, and parity is rerun after a fix that touches no frozen file. B1 is VOID unless
parity is 1,000/1,000.

**Canary (schema arms).** As the gate: every non-truncated output parses, validates under schema v1 and holds no ```
fence, and the "HHMM accepted" score does not exceed the strict score. Any violation: the arm and B1 are VOID.

**Smoke (dev, first 30 items of each schema arm; `scripts/addendum/smoke_check.py`).** Rules are taken from the job
list, not from run names. Canary violation, or more than 2 of 30 truncated: stop, no automatic change. Lost null branch
(a nullable field null in at least 3 of the 30 gold items but never null in the output): stop for the 5-shot arms; for
the **zero-shot arms** (`zs-schema`, `think-schema`) the finding is recorded and those outputs are **scored as errors,
not a stop**. Precedent: Part G deviation 2 showed the grammar keeps the null branch (xgrammar accepts all 1,300 gold
nulls) and that untouched zero-shot models write 0 for calm wind; the 4B zero-shot arm will trip the rule the same way.

**Test (exploratory).** B1: d = x minus the best 4B schema arm (order: zero-shot, 5-shot, 5-shot+thinking, thinking),
item bootstrap; station-cluster bootstrap (73 stations) as sensitivity. Reported as "same base, training vs format
only". Descriptive: each schema arm minus its same-server control (zs, fs, fsthink); thinking + schema minus Part F
`base-qwen3-4b-think-s0` (different serving path, no reasoning parser). Reported per arm: score, per-field accuracy,
truncation, lenient-time score, output tokens, token ratio to x (143.2), calm items written as 0.

**Predictions (written before any output).** Parity 1,000/1,000 (score 0.4). zero-shot + schema 3-12 (the schema fixes
the "HHMM" time; 4B zero-shot with HHMM accepted is 4.1, and 4B writes 0 for calm wind); 5-shot + schema 34-42 (4B
5-shot 36.2); 5-shot + thinking + schema 57-66 (Part F 61.3, 3 seeds); thinking + schema 30-42 (Part F 32.4, 36.6
lenient); same-server 5-shot+thinking control 56-65. Best 4B schema arm: 5-shot + thinking. B1 d = +34 to +43,
"adapter ahead" with CI low far above 2, in both bootstraps. The zero-shot null-branch rule fires on `zs-schema`.
Thinking arms 1,000-2,000 output tokens per item.

## B2: grammar-constrained and execution-guided SQL on Spider (Part D-B)

The 2,000 Part D-B Spider items (`data_partd/eval/sql/bird_dev/test.jsonl`, 55 db_ids: 40 Spider-test and 15
Spider-dev databases; the plan's "40 db_ids" counted only the Spider-test databases), the frozen Part D-B prompts,
scorer unchanged (execution accuracy, set comparison).

| run id (step `addB2`) | model | decoding | role |
|---|---|---|---|
| `sql-qwen3-4b-greedy`, `sql-qwen3-8b-greedy` | untouched 4B / 8B | greedy | exec-guided candidate 0; Part D-B parity (reported) |
| `sql-qwen3-4b-grammar`, `sql-qwen3-8b-grammar` | untouched 4B / 8B | greedy + grammar | arm |
| `sql-qwen3-4b-samples`, `sql-qwen3-8b-samples` | untouched 4B / 8B | n = 5, T 0.6, top_p 0.95, top_k 20, seed 0 | exec-guided candidates 1-5 |
| `sql-qwen3-4b-execguided`, `sql-qwen3-8b-execguided` | (CPU selection) | greedy first, else majority vote | arm |
| `sql-4blib-{greedy,grammar,samples}{,-s1,-s2}` | 4B + SQL adapter seed 0/1/2 | as above | library candidates and arms |
| `sql-4blib-execguided{,-s1,-s2}` | (CPU selection) | as above | library arm |

The 4B library + X is built exactly as the locked library: the frozen router (`artifacts/router_e5lr.pkl`) sends an
item to the SQL adapter (seed k for library seed k) or else to the untouched 4B + X; per-item mean over the 3 seeds.
On Spider the router sends all 2,000 items to sql (locked router accuracy 1.0), stored in `configs/addendum/b3_routes.json`.
Giving the library the same X separates test-time database access from training (Gemini review).

**Grammar.** `scripts/addendum/sql_grammar.py` writes one EBNF per database (`configs/addendum/sql_grammar/<db>.ebnf`,
60 databases incl. the smoke split's; hashes in `configs/addendum/sql_grammar/SHA256SUMS`), built only from the sqlite
file. Request field: `structured_outputs = {"grammar": <EBNF of the item's db_id>}`. It is the PICARD idea in
context-free form: a SQLite SELECT subset (SELECT / DISTINCT / FROM with joins, ON, USING / WHERE / GROUP BY / HAVING /
ORDER BY / LIMIT OFFSET / UNION, INTERSECT, EXCEPT / subqueries / IN, EXISTS, BETWEEN, LIKE, GLOB, IS [NOT] NULL /
CASE, CAST / a fixed list of SQLite functions) in which every table reference must be a table or view of the item's
database and every column reference a column of that database (any table) or rowid; quoted forms are restricted the
same way, and names that are not plain identifiers are allowed only quoted. Output: the bare query or the query in a
```sql / ```sqlite / ``` fence, optional ";", no prose. Not in the grammar: WITH, window functions, statements other
than SELECT.
**Alias handling** (a context-free grammar cannot scope `T1.col`): table aliases, qualifiers and output aliases are
free identifiers; a qualified reference `q.col` checks only that col is a column of the database (not of q's table); a
bare output alias (`ORDER BY cnt`) is allowed only as an ORDER BY or GROUP BY term, elsewhere a bare name must be a
database column; a bare alias must follow whitespace so a name cannot be extended by a glued alias (`FROM singers` is
rejected when only `singer` exists); double-quoted text is always a string literal (SQLite falls back to a literal when
no column matches, and Spider gold writes string values in double quotes). Whitespace between a name and a following
keyword is not enforced.
**Development (train and dev only).** `scripts/addendum/sql_grammar_gold_check.py` (xgrammar 0.2.7, CPU): Spider train
(8,659 gold queries, 146 databases) 8,656 accepted (99.97%); the 3 rejections are gold queries that do not execute in
SQLite (100.0% of executing gold); Spider dev minus the 38 dev items in the Part D-B test set (996 queries, 20 databases)
996/996 (100.0%). Both whitespace variants, gold bare and fenced. Specificity check: 0/996 dev gold queries are accepted
by another database's grammar. Reports: `results/addendum/sql_grammar_gold_check_{train,dev}.json`.
**VOID gate (one time, at run time).** Before the first B2 grammar job, the same check runs once over the 2,000 Part
D-B test gold queries (`--split test --void-gate`; the script refuses a second run). Any rejection: every B2 grammar
job is skipped and the grammar arms are VOID; the rejection rate is reported; no grammar change after this run.
Exec-guided arms are unaffected.
**Canary (grammar arms).** Every non-truncated output must be accepted by its database's grammar (xgrammar, CPU);
otherwise the grammar was not applied (e.g. the router dropped the field) and the arm is VOID.

**Exec-guided selector (`scripts/addendum/execguided.py`, unit-tested).** Candidates: c0 = greedy, c1-c5 = the five
samples. SQL extracted with the scorer's `extract_sql`, executed read-only with the scorer's `execute` (30 s). A
candidate executes if it runs without error or timeout (an empty result counts). If c0 executes, keep c0; otherwise
majority vote over the result sets of the executing samples, compared as the scorer compares (set of rows); the largest
group wins, ties go to the group whose earliest member has the lowest index, and the output is that earliest member;
if nothing executes, c0. The gold query is never executed by the selector. One sampling seed (cost), stated. Output
cost = tokens of all six candidates.

**Smoke (dev).** `data_addendum/b2_dev` (Spider dev minus the Part D-B items, ordered round-robin over the 20 dev
databases), first 30 items, every B2 job. Grammar canary violation: stop. More than 2 of 30 truncated in a grammar arm
(grammar-constrained greedy decoding can loop on whitespace): the pre-registered fallback, strict-whitespace grammars
(`<db>.strict.ebnf`, at most one space between tokens, fixed fence; gold-checked above after whitespace normalisation),
logged as a deviation, `artifacts/ADDENDUM_FREEZE_fix1.sha256`, smoke rerun. Samples: every record has 5 outputs, and
not all 5 samples equal the greedy output on all 30 items (else temperature/seed were not applied: stop).

**Tests (exploratory; 4B and 8B reported separately).** Primary: db_id-cluster bootstrap (55 clusters); item bootstrap
reported. For m in {4B, 8B} and X in {grammar, exec-guided}: (i) 4B library (locked, 74.1) minus untouched m + X;
(ii) library + X minus untouched m + X. Descriptive: each X minus its plain greedy (locked Part D-B runs). The library
rebuilt from the stored routes must equal the locked 74.1 to 2 decimals, else B2 is VOID. Greedy reruns are compared
with the Part D-B outputs (reported, not a stop rule).

**Predictions.** Grammar: 4B 63-67, 8B 67-70 (Qwen3 rarely writes invalid SQL, so PICARD-style gains are small).
Exec-guided: 4B 65-70, 8B 68-72. Library + grammar 74-76; library + exec-guided 74-77. (i): library ahead of every
untouched arm (d +4 to +10); against 8B exec-guided d +2 to +6, wording "library ahead" or no direction.
(ii): library ahead for 4B and 8B. Test gold check: 2,000/2,000 accepted. Smoke: no rule fires.

## B3: routed few-shot and thinking baselines (core, para2, Spider, BFCL)

Untouched 4B and 8B. The frozen router's predictions are unchanged (`configs/addendum/b3_routes.json`, written by
`scripts/addendum/route_items.py`, CPU; router accuracy equals the locked analyses on every benchmark). An item routed
to sql or tools (the 4B library's adapter domains) gets the arm's output instead of an adapter; every other item keeps
the untouched base's locked output, exactly as the library falls back to the base. Routed items: core 1,267 (bird_dev
767, bfcl 500), para2 567 (bird_pp 289, bfcl_pp 278; one bfcl_pp item routed to sql), Spider 2,000, BFCL 1,292; 5,126
per model and arm.

| run id (step `addB3`) | model | prompt for routed items | decoding |
|---|---|---|---|
| `b3-qwen3-{4b,8b}-fs5-{core,para2,spider,bfcl}` | 4B / 8B | 5 exemplars of the predicted domain + the item | greedy |
| `b3-qwen3-{4b,8b}-think-s0-{core,para2,spider,bfcl}` | 4B / 8B | the item, zero-shot | thinking, T 0.6, seed 0 |

**Exemplars (fixed, hashed).** `configs/addendum/b3_exemplars.json`: 5 for sql and 5 for tools, drawn once with
`random.Random(20261126)` from the adapters' own training data (`data/mixtures/N14M/spec/{sql,tools}.jsonl`; line
numbers and per-line sha256 stored). Eligible: one user and one assistant turn, answer in a ```sql / ```json fence, user
turn at most 3,000 (sql) / 2,500 (tools) characters, for sql at least two CREATE TABLE statements (every SQL eval
database has several tables, while 81% of the pool is single-table sql-create-context items), and user text not equal to
any B3 evaluation prompt. Layout: user/assistant exemplar turns before the item's own user turn (Part F layout).
Prompt files `data_addendum/b3/<set>/{fs,zs}/...`; hashes in `configs/addendum/prompts.sha256`.
Thinking applies to the routed items only (the arm replaces the adapter, not the whole system).

**Smoke (dev).** First 30 core dev items of bird_dev and bfcl, each arm; any request failure stops; thinking token-count
check as above. No scores.

**Tests (exploratory).** For each set and each arm: library (locked) minus arm, item bootstrap (within benchmark for
core and para2, equal-domain composite), decision wording above. The library rebuilt from the stored routes must equal
the locked value to 2 decimals (core 66.55, para2 63.50, Spider 74.10, BFCL 78.87; checked now in
`tests/test_addendum_analysis.py`), else B3 is VOID.

**Predictions.** Spider: 4B 5-shot 63-69, 8B 5-shot 67-72, 4B thinking 60-70, 8B thinking 65-73; library ahead of every
4B arm, library ahead or no direction against 8B arms. BFCL: 5-shot 73-79, thinking 72-79; d against the library -1 to
+5 (no direction or matched). Core and para2 (only 2 of 6 domains change): every d within [-2, +2]; against 4B arms
"matched" or "matched, library ahead"; against 8B arms "arm ahead" or "matched" because the untouched 8B is already
ahead on the other four domains (core 67.94 vs 66.55). Thinking arms 800-2,500 output tokens per routed item.

## B4: METAR with the decoding rules in the prompt + schema v1

`configs/addendum/metar_rules.txt`: a one-page plain-text statement of the rules `scripts/partd_c/metar_decode.py`
applies (group order, day/time, AUTO/COR, wind incl. calm and VRB, variable-direction group, visibility fractions and
M/P, RVR groups, weather groups, clouds and CB/TCU, ceiling, temperature/dewpoint with M and a missing dewpoint,
altimeter, flight-category thresholds with exact boundaries). Every worked example in it is checked against the decoder
(`tests/test_addendum_prompts.py`). Prompt: the gate's raw-JSON zero-shot prompt with one edit, "\n\n" + the rules text
appended to the user turn (`data_addendum/b4_rules`, `scripts/addendum/build_addendum_prompts.py`). Schema v1 and
request field as the gate.

| run id (step `addB4`) | model | thinking | decoding |
|---|---|---|---|
| `rules-qwen3-4b-zs-schema` | 4B | off | greedy |
| `rules-qwen3-8b-zs-schema` | 8B | off | greedy |
| `rules-qwen3-32b-zs-schema` | 32B | off | greedy |
| `rules-qwen3-32b-think-schema-s0` | 32B | on | T 0.6, seed 0 |

Canary and smoke as B1; all four arms are zero-shot, so a lost null branch is recorded and scored as errors (same
reason as B1). **Test (exploratory).** B4: x minus the best rules arm (order as the table), item bootstrap; station-
cluster sensitivity. Descriptive: each rules arm minus the same model's no-rules schema arm (B1 `zs-schema`; gate
`8b-zs-schema`, `32b-zs-schema`, `32b-think-schema-s0`). VOID: a canary failure or a missing arm.

**Predictions.** 4B 3-20; 8B 20-40; 32B 40-62; 32B thinking 88-94 (best arm). B4 d = +5 to +12, "adapter ahead".
Rules help the non-thinking arms on clouds, ceiling and flight category more than on the format fields.

## Order, GPU-hours and budget

One queue (`configs/addendum/addendum_jobs.txt`), grouped by server: 4B (B1 non-thinking, B4 4B, B2 4B, B3 4B 5-shot),
4B thinking (B1, B3), 4B + SQL adapters (B2 library), 8B (B4, B2, B3), 8B thinking (B3), 32B (B4), 32B thinking (B4).
Seven server loads.

Estimate from the gate run (notebook 2026-11-13: 2.51 GPU-hours for 10 arms on 1,000 METAR items incl. smoke and six
loads; per-arm wall time 1.5 min for 8B non-thinking zero-shot, 2.4 min 8B 5-shot, 6.4/9.2 min for 32B, 17.6 min for
8B 5-shot + thinking at 1,639 tokens/item, 63.8 min for 32B thinking at 935 tokens/item; loads 1.9 min 8B and 3.5 min
32B). 4B is costed at 8B speed (an upper bound). Spider/BFCL greedy passes scale by items; grammar arms x3 (CPU mask
cost measured at 4-22 ms per token per sequence on this host); n=5 samples x4 a greedy pass; LoRA x1.3; thinking at
the gate's 8B rate (1,550 tokens/s aggregate) with 1,500 tokens per routed item assumed.

| block | arms / items | estimate (GPU-h) | range |
|---|---|---|---|
| B1 | 7 arms x 1,000 METAR (3 thinking) + smoke | 1.4 | 1.0-1.8 |
| B2 | 2 x 3 untouched + 3 x 3 library jobs on 2,000 Spider + smoke | 2.0 | 1.5-3.0 |
| B3 | 4 arms x 5,126 routed items (2 thinking) + smoke | 2.9 | 2.0-5.0 |
| B4 | 4 arms x 1,000 METAR (32B thinking 1.1 h) + smoke | 1.6 | 1.2-2.2 |
| total | 47 jobs, 7 loads | 7.9 | 5.7-12.0 |

Budget cap 14 GPU-hours. Exec-guided selection, scoring and analysis are CPU-only.

## Claim and preemption

Fleet claim `mom-add-left6000-<YYYYMMDD>` on Station LEFT RTX PRO 6000 only, taken after the freeze and only when the
Station is free of other sessions' jobs; no other GPU, Station or Spark is touched and no other session's model is
evicted. Preemptible: if Stephen or a production route needs the 6000, the run stops (generation resumes by item id) and
the claim is released. The container is removed and the claim released when the run ends.

## Freeze and run order

1. `python3 -P scripts/addendum/freeze_addendum.py` writes `artifacts/ADDENDUM_FREEZE.sha256` over this card, every
   addendum config, prompt, grammar, script and test, and the frozen files they use; it refuses if any addendum output
   exists. The manifest is committed locally (no push).
2. Apply the route block (approval item, research router only), take the claim, `ln -s $MOM_MAIN/data_partd data_partd`
   in the worktree (the scorer resolves Part D-B database paths from the repo root), create the CPU venv from
   `configs/addendum/requirements-addendum.txt`.
3. `run_addendum.py check`, `smoke`, `main` (main runs the B2 VOID gate once), then
   `scripts/addendum/addendum_analysis.py` -> `results/analysis/addendum_b{1,2,3,4}.json`; release the claim.

## What this does not show

One schema, one grammar, one backend (xgrammar), one sampling seed for exec-guided and thinking arms in the reported
results (Amendment 1 adds seed 1 as a sensitivity check only), one exemplar set,
one rules text, one model family. B2's grammar does not scope aliases. B3 changes only routed items, so on core and para2
it tests examples for SQL and tools, not for all six domains. No locked verdict changes.

## Amendment 1 (2026-11-25 ~21:00 PT): block B5, Station RIGHT repeat and sampling seed 1

Written and frozen before any B1-B4 test output exists. The only addendum outputs at this point are the 30-item dev
smoke files of the preempted first smoke (notebook 2026-11-25, "smoke preempted"); no score was computed from them. They
are moved unread to `results/_preempted/2026-11-25-smoke/` so the freeze check holds, and the smoke is rerun in full.
Stephen approved B5 on 2026-11-25 PT ("Yes") after the Station RIGHT RTX PRO 6000 was offered while the B1-B4 queue
runs on LEFT. B5 is exploratory, like B1-B4, and changes no B1-B4 result: **the seed-0 Station LEFT results stay the
reported B1-B4 results**; B5 is reported beside them as a sensitivity check.

**Why.** "What this does not show" names one sampling seed for the thinking and exec-guided arms, so a reviewer can
say a sampled number is one draw. A second seed shows how much those numbers move. The repeat arms extend the
2026-10-31 cross-Station parity (1.7B, dev, non-thinking, 9,262/9,262 byte-identical) to schema, LoRA and thinking
requests on the test split.

**Arms** (`configs/addendum/addendum_jobs_b5.txt`, 29 jobs, 24 model calls; every line copies a B1-B4 job, `src=`, and
`tests/test_addendum_b5.py` checks that only block, run id, route, smoke, `gseed`, `greedy` and `from` change):
- *Repeat (seed 0 / greedy, settings identical):* `r-gate-qwen3-4b-zs-schema` (schema), `r-sql-qwen3-4b-greedy`,
  `r-sql-qwen3-8b-greedy`, `r-sql-4blib-greedy{,-s1,-s2}` (LoRA), `r-b3-qwen3-4b-think-s0-bfcl` (thinking, sampled at
  seed 0).
- *Seed 1 (`gseed=1`, all else identical):* every sampled B1-B4 arm, 17 model calls: the three B1 thinking arms, the
  eight B3 thinking arms (4B and 8B x core, para2, Spider, BFCL), the five B2 n=5 sample sets (untouched 4B, 8B, and the
  three library seeds) and `rules-qwen3-32b-think-schema`; plus the five exec-guided selections at seed 1, whose
  candidate 0 is the Station RIGHT greedy repeat.

**Serving.** As B1-B4 (same image, flags, `--seed 0` server, batch-invariant), on the Station RIGHT RTX PRO 6000 Max-Q,
selected by UUID and verified by name after every start, the RIGHT GB300 process set checked unchanged. Base weights and
the three SQL adapters are byte-identical on both Stations (`configs/addendum/b5_weights.sha256`, 55 files, checked
2026-11-25 PT). Routes `research-mom-addR-*` on the research router (`docs/addendum/litellm-routes.yaml`), launcher
`run_addendum.py` with `ADDENDUM_LANE=B5`, fleet claim `mom-add-right6000-<YYYYMMDD>` on that GPU only.

**Smoke and stop rules.** B5 smoke (dev, first 30 items, 4B jobs only) runs after the B1-B4 smoke has passed. It applies
the B1-B4 canaries (`smoke_check.py --jobs`), then `scripts/addendum/b5_smoke_check.py`: each repeat must be
byte-identical to the LEFT smoke output of its src on all 30 items (else stop: the machines differ and the repeat
design is void), and each seed-1 job must differ from seed 0 on at least one item (else stop: seed not applied). In the
main run any generation failure stops the B5 queue; the test-split repeat comparison is reported, not a stop rule.

**Analysis** (`scripts/addendum/b5_analysis.py` -> `results/analysis/addendum_b5.json`, CPU, after both queues):
(1) repeats: byte-identical items per benchmark file and the score difference; (2) seed 1 vs seed 0 per sampled arm and
benchmark: both means and the paired item-bootstrap difference (2,000 resamples, rng 0); (3) robustness: the B1-B4
analysis rerun with every sampled run replaced by its seed-1 run; per test, seed-0 and seed-1 wording and whether it
changes. A wording change is reported in the paper next to that test as "seed-sensitive"; it is not a new verdict.

**Predictions.** Repeats byte-identical on every item of every file (as 2026-10-31). Seed 1 minus seed 0 within +/-2
points on most arm x benchmark cells, the CI including 0; larger moves most likely on the small thinking cells (BFCL,
para2). No B1-B4 direction word changes, except possibly tests whose seed-0 CI ends within 1 point of 0 or of the
margin.

**GPU-hours** (rates of "Order, GPU-hours and budget"): B1 thinking x3 1.0; B3 thinking x8 2.3; B2 samples x5 1.0; 32B
thinking 1.2; repeats 0.4; six loads and smoke 0.4. Estimate 6.3 GPU-h (4.5-9.5), Station RIGHT, run in parallel with
B1-B4 on LEFT. B5 budget cap 12 GPU-hours (B1-B4 cap unchanged at 14).

**If a repeat file is not byte-identical** on the test split: report the count; the seed-1 comparisons are then labelled
"seed and machine both differ" for that model and server type.

## Amendment 2 (2026-11-26 ~07:10 PT): block B6, the library's adapters with thinking on

**Written after B1-B5 results are known**, unlike B1-B5. The question comes from them: B3 found routed thinking on the
untouched 4B ahead of the 4B library on core (-1.04), para2 (-2.46) and BFCL (-3.02; library minus arm, after
Deviation 1), so the next question is whether thinking and adapters add up. No B6 output exists when this is frozen
(`freeze_addendum.py --amendment 2` refuses if `results/addB6*` exists). B6 is exploratory and changes no B1-B5 result.
Stephen approved running it now on 2026-11-26 PT ("Go ahead and do the thinking on run now").

**Arms** (`configs/addendum/addendum_jobs_b6.txt`, 21 model calls, `tests/test_addendum_b6.py`): Qwen3-4B with each
library adapter, all three training seeds, thinking on with B3's settings exactly (T 0.6, top_p 0.95, top_k 20, seed 0,
16,384 new tokens, reasoning parser qwen3, no schema, no grammar), on the library's own prompts:
- `b6-sql{,-s1,-s2}-think-{core,para2,spider}`: SQL adapters on the B3 zero-shot routed-item files (core bird_dev 767;
  para2 both files, 567; Spider 2,000). Station LEFT.
- `b6-tools{,-s1,-s2}-think-{core,para2,bfcl}`: tools adapters (core bfcl 500; para2 bfcl_pp 278; BFCL 1,292). RIGHT.
- `b6-metar{,-s1,-s2}-think-metar`: METAR adapters on the Part D-C prompts (`data_partd_c`, 1,000 test reports, the
  adapter's own prompt, no schema). RIGHT.
The adapters were trained on answers without a reasoning block, so thinking is outside their training distribution;
that is the point of the test, not a defect of it.

**Serving.** As B1-B5 (image, flags, `--seed 0`, batch-invariant, UUID-pinned and name-verified 6000, GB300 process set
checked unchanged); LoRA server as B2 (`--max-loras 1`, the three seeds of one domain per server) plus
`--reasoning-parser qwen3`. Lanes `ADDENDUM_LANE=B6L` (LEFT) and `B6R` (RIGHT) run in parallel; B5 showed LEFT and RIGHT
byte-identical on every test item of seven repeat runs including LoRA and thinking. Routes `research-mom-addT-*` on
the research router; claims `mom-add-left6000-<date>-b6` and `mom-add-right6000-<date>-b6`. The METAR adapters exist
only on RIGHT. GB300s untouched.

**Smoke and stop rules.** Dev, first 30 items: `b6-sql-think-core`, `b6-tools-think-core`, `b6-metar-think-metar`.
Any request failure stops that lane. Mean thinking output under 300 tokens is reported ("adapter suppresses thinking"),
not a stop: it is a possible result. Main: any generation failure stops the lane.

**Analysis** (`scripts/addendum/b6_analysis.py` -> `results/analysis/addendum_b6.json`, CPU). System "4B lib+think":
the B3 routed system with routed items answered by their domain's adapter with thinking (seed mean over the three
adapters, as the locked library), all other items the untouched 4B's locked output. Equal-domain composite, items
resampled within benchmark, 2,000 resamples, rng 0, the card's wording rules and 2-point margin.
- T1 per set: 4B lib+think minus 4B lib (thinking off, locked). Does thinking help the library?
- T2 per set: 4B lib+think minus 4B routed think-s0 (B3). Do the adapters add anything to thinking?
- T3: 4B+metar+think minus 4B+metar (locked Part D-C, seed mean). T4: minus 4B 5-shot+thinking+schema (B1 primary).
- Cost (descriptive): mean output tokens per routed item, reasoning included: 4B lib, 4B lib+think, 4B and 8B routed
  thinking; METAR adapter with and without thinking. Locked values already computed from existing outputs before any B6
  output: routed items 4B lib 63 / 70 / 42 / 46 tokens (core / para2 / Spider / BFCL) vs 4B thinking 983 / 899 / 1,032
  / 474; METAR adapter 143 vs 4B 5-shot+thinking+schema 1,042.

**Predictions** (wide; no prior result on reasoning with non-reasoning adapters in this lab). Thinking tokens with
the adapter 100-1,000 per routed item, below the untouched 4B's. T1: Spider -3 to +3, BFCL -3 to +4, core and para2
within [-2, +2]; most likely "matched" or no direction. T2: -3 to +3, "matched" or no direction. T3: -10 to 0 (the
adapter is at 99.8; thinking can only cost, by breaking its output format). T4: adapter+think ahead by +25 to +38.

**GPU-hours.** B3 4B thinking took 26 min for 5,126 routed items; LoRA x1.3. LEFT 3 x 3,334 items ~1.3 h; RIGHT 3 x
2,070 + 3 x 1,000 METAR ~1.6 h; loads and smoke 0.3. Estimate 3.2 GPU-h (2.5-5), cap 7.

**If it fails** (thinking breaks the adapters' outputs): reported as the result. A fix (for example the base model
thinks and the adapter writes the answer) would be a new amendment written and frozen before its output, or the next
paper.

### Amendment 2a (2026-11-26 ~07:30 PT): after the first B6 smoke, before any B6 test output

**What the first smoke showed** (dev, 30 items; kept unscored in `results/_preempted/2026-11-26-b6-smoke/`):
- `b6-sql-think-core`: with thinking switched on, the SQL adapter writes no reasoning. It writes the SQL at once and
  never emits `</think>` (mean 64 output tokens, the library's 63), so the qwen3 reasoning parser files the whole
  completion as reasoning and the content field is empty on 30/30 items. Scored as recorded, every item would be
  wrong for a parsing reason, not a model reason. A manual request on the same server confirmed it (content null,
  reasoning field = a complete ```sql answer). The smoke check passed it because it had no empty-output rule.
- `b6-tools-think-core` ran; `b6-metar-think-metar` did not start: the METAR adapters were not in the Station RIGHT
  adapter folder (only their training-run folders hold them). Copied on 2026-11-26 from `runs/<name>/adapter`
  (seed 0 from `evalcache/`, identical to the Station LEFT training copy): adapter_model.safetensors sha256 `c8cae208`,
  `85e3aa3e`, `2cabfbae` (seeds 0, 1, 2).
- The B3 thinking outputs are not affected: 0 empty answers in the 4B and 8B core, Spider and BFCL thinking runs.

**Changes** (all B6; B1-B5 records and code paths unchanged, `tests/test_addendum_b6.py`):
1. *Output rule for the switch arm (B6a, `b6-`)*: `--reasoning-fallback`: when content is empty and the reasoning field
   holds the completion (no `</think>` written), that completion is the output; `think_block: false` marks it and the
   count is reported. This is the model's whole answer, not a rescue of a partial one.
2. *New arm B6b, two-stage (`b6t-`, 21 more calls)*, the fix the original text named: stage 1, the untouched 4B on the
   same server answers the item with B3's thinking request exactly (cached per lane and set, shared by the three
   adapter seeds); stage 2, the adapter continues the assistant turn `<think>\n<stage-1 reasoning>\n</think>\n\n`
   (`continue_final_message`) greedily (T 0, seed 0, 4,096 new tokens, the library's own decoding of its answer). The
   output is stage 2's answer; output tokens = stage 1 + stage 2. A truncated stage 1 is a truncation (scored wrong),
   as in B3. Base routes `research-mom-addT-base-{L,R}`.
3. *Smoke rules added*: more than 2 of 30 empty outputs stops the lane; for B6b, every stage-2 prompt must be at least
   the item prompt plus the stage-1 completion (the reasoning reached the adapter), else stop. Smoke now covers
   `b6-` and `b6t-` for sql, tools and metar (seed 0).
4. *Analysis*: T1b/T2b/T3b/T4b = T1-T4 with "4B lib+2stage" / "4B+metar+2stage"; reported check: stage-1 base answers vs
   the B3 4B thinking outputs (same request; identical unless the LoRA-enabled server changes base numerics).

**Predictions (B6b)**: stage 2 writes a short answer (40-80 tokens) after ~500-1,000 tokens of stage-1 reasoning.
T1b: Spider and BFCL -2 to +4, core and para2 within [-2, +2]. T2b: -2 to +3 ("matched" or no direction); a positive
T2b means the adapter adds to the base model's own thinking. T3b -5 to 0; T4b +25 to +38. **B6a revised**: thinking
is ignored, so B6a reproduces the library within about 1 point on every set (T1 "matched") at the library's tokens;
T3 matched at 99-100. Stage-1 answers identical to B3 on at least 99% of items.

**GPU-hours (revised)**: B6a is short-output (about the library's cost, ~0.3 h both lanes); B6b stage 1 is one B3-size
thinking pass per lane (LEFT 3,334 items ~0.4 h, RIGHT 2,070 + 1,000 METAR ~0.5 h with LoRA overhead), stage 2 short
x3. Estimate 2.0 GPU-h (1.5-3.5); cap 7 unchanged.

**Smoke-rule correction (~07:45 PT, second smoke, before any B6 test output).** The B6b canary as written ("stage-2
prompt at least item prompt + stage-1 completion") failed 90/90 items because the stage-1 completion also contains stage
1's own final answer, which is not passed to the adapter. Measured stage-2 prompt growth was 75-99% of the stage-1
completion on every item (min 114 tokens), so the reasoning does reach the adapter. Rule corrected to: growth at least
max(20, half the stage-1 completion). Second-smoke facts (dev, 30 items each): stage-1 answers byte-identical to the B3
smoke outputs 60/60 (sql, tools); B6a switch: the SQL adapter writes no reasoning on 30/30 (64 tokens), while the tools
adapter (203 tokens) and the METAR adapter (620 tokens) do think. No empty outputs.

## Deviations log

`content/PART_ADDENDUM_DEVIATIONS.md` (created at the first deviation).
