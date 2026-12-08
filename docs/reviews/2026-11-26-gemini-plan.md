# Gemini review of the arXiv plan and paper draft v0, with dispositions

- Run: 2026-11-25 ~16:45 PT, Antigravity CLI `agy --model gemini-4-carbon-high --output-format text -p=...`
  (subscription). Prompt: paper/main.tex (after Task A1 housekeeping), the 2026-11-14 Grok review with dispositions,
  and `docs/superpowers/plans/2026-11-26-mom-arxiv.md` v1. Review only; it was given text, not file access.
- Raw output: `docs/reviews/2026-11-26-gemini-plan-raw.md` (12,255 bytes).
- Verdict: "Not as planned." Fix B2's decision rule and grammar-on-test loop, fix A2-A4, clean text contradictions,
  add a routed few-shot/thinking baseline, ideally a second family. Category cs.CL primary, cs.LG cross-list.
- Each point was checked against the paper or the plan before acceptance.

## Plan bugs (all accepted; my errors)

| Point | Check | Disposition |
|---|---|---|
| B2 decision rule inverted: "CI low of library minus arm < 2.0" is not equivalence | Correct | Fixed: "matched" needs CI high of (library - arm) < 2.0; "library ahead" needs CI low > 0; else no direction word. 4B and 8B arms reported separately. |
| B0 grammar debugged on the 2,000 test gold queries = tuning on test labels | Correct | Fixed: grammar developed on Spider train + Part D-B dev; the test gold check runs once as a VOID gate, no fixes after. |
| Exec-guided arm gives untouched models DB access and 5 samples, library 1 greedy pass | Correct | Fixed: add `4B library + execguided`; selector = greedy first, else majority vote over executed results; one sampling seed (cost), stated. |
| A4 sign bug (`lo > -margin` at margin -2 means lo > 2) and uninformative range | Correct | Fixed: delta in {0.5, 1.0, 2.0 (locked), 3.0}, threshold -delta, three-state verdicts, propagated to composite hypotheses. |
| A2 pooled items lose the locked equal-domain weighting; more cluster keys; K=3 seed bootstrap bias | Correct | Fixed: resample within benchmark, apply locked weights; clusters: Spider db_id, METAR station, MedCalc calculator, FLORES/mixed source sentence; seed variance reported with K/(K-1) inflation as a second row. |
| A3 ignores prefix caching and model size | Correct | Fixed: report static (cacheable) prefix tokens, per-item input, output, and approximate FLOPs (2 x params x tokens). |
| B1 smoke null-branch rule will trip on 4B zero-shot | Correct per Appendix B (Part G deviation 2) | Fixed: the card states the zero-shot null-branch trip is scored as errors, not a stop, for B1. |
| B1 lacks zero-shot thinking + schema and a same-server unconstrained thinking control | Correct | Accepted: add both arms. |
| C1 puts B1 in Table 4; it belongs in Table 5 (gate table) | Correct | Fixed. |
| A1 "Three caveats" then C1 deletes the third | Correct | Fixed in C1: rewrite the caveat paragraph when B2 lands. |

## Paper text (checked against main.tex, sha256 8f14b01f...)

| Point | Check | Disposition |
|---|---|---|
| Intro bullet: "the knowledge control favours size" contradicts 4.5 | Line 79 confirmed | Accepted. |
| Title "five-way" vs abstract "five alternatives" (six systems); examples/thinking never run on the core suite | Lines 20, 31-32 confirmed; Table 1 has no few-shot arm | Accepted: wording fixed; the routed few-shot/thinking baseline (new B3) closes the substance. |
| Distilled is mostly the base's own outputs at 4B (only SQL/tools route to adapters) | Line 165: trained on "the library's own greedy answers"; at 4B the library is two adapters | Accepted: say so where distilled is defined and in 4.1. |
| 32B zero-shot 38.5 (Table 4) vs 38.6 (gate no-schema) | Lines 386, 504 | Accepted: one sentence that the gate controls ran on a different server path (parity was tested on 8B only). Add 32B five-shot 67.6 to Table 4. |
| 1.7B block lacks its next size up (untouched 4B) | Table 1 | Accepted: one sentence, untouched 4B beats the 1.7B library on every split (numbers from partb_test). |
| "mixed-skill" misnomer still in intro and 4.1 | Lines 74, 240 | Partly accepted (as Grok 4): the preregistered set name stays; add "(single-skill items, translated)" at first use in the intro. |
| Rounding clashes (66.5 - 65.8 vs +0.80; 10.2 vs 10.23) | Correct, pre-rounding | Accepted: Table 1 caption says differences are computed before rounding. |
| Per-domain tables; router false-positive table | Not in paper | Accepted as appendix tables (no GPU). |

## New GPU work Gemini proposes

| Rank | Proposal | Disposition |
|---|---|---|
| 2 | Routed few-shot ("ICL library") and thinking on core, para2, Spider, BFCL for untouched 4B/8B; no training, ~12-20 GPU-h | **Recommend: add as B3.** The title asks "adapter, example, or bigger model?" and the core suite never tested examples. |
| 3 | METAR with the FAA decoding rules in the prompt; MedCalc with retrieved (non-oracle) examples; ~5 GPU-h | **Recommend: add the METAR half as B4.** MedCalc retrieval is a separate system design; disclose instead. |
| 1 | Second-family replication (Llama 3.x 3B/8B or Gemma 3 4B/12B), 4 domains, 3 seeds; ~55-85 GPU-h by Gemini's estimate | **Stephen's call.** Estimate is plausible for training+eval but ignores Station sharing and adds new data plumbing per family; realistically 1.5-2 extra weeks. Option: post v1 without it, add as arXiv v2. |

Gemini's "336 GPU-hours idle" assumes both Stations are free all week; they are shared (BlackhawkHair round 11 holds both now).

## Category

Gemini: cs.CL primary, cs.LG cross-list; do not use cs.AI as an endorsement workaround. Agrees with the plan.
