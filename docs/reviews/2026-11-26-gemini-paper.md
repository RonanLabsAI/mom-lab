# Gemini review of the full paper after the C1 fold-in, with dispositions

- Run: 2026-11-26 ~12:00 PT, `agy --model gemini-4-carbon-high --output-format text -p=...` (subscription; first
  attempt at 10:34 PT hit the quota). Prompt: numbered paper/main.tex at fc82d7b (sha256 8fc6d678...), B1-B6 analysis
  JSON excerpts, notebook 2026-11-26. Review only, text in, no file access; main.tex hash unchanged after.
- Raw: `docs/reviews/2026-11-26-gemini-paper-raw.md`. Verdict: "Ready after listed fixes (no new GPU runs required)".
- Every point checked against the paper or the JSON before acceptance.

## Must

| Point | Check | Disposition |
|---|---|---|
| "Thinking matches or beats the library" contradicts Spider "no direction" | Correct (73.15 vs 74.1, d +0.95 [-0.87, 2.75]) | Fixed in abstract, intro, 4.3, discussion: "within a point on Spider, beats it on tool calling". |
| B4 "took a model eight times larger": rules+thinking never run at 4B/8B | Correct | Reworded to "the closest untouched arm we ran used..."; states rules+thinking only at 32B zero-shot. |
| Two-stage overclaimed | Partly correct (margins small, post-hoc, one seed) | Softened in abstract, 4.7, discussion; "exploratory post-hoc", "matches or slightly beats thinking alone". |
| 5,404 routed items double-counts para2 bfcl_pp | Correct: stage1_vs_b3 lists bfcl_pp under sql (all 278 generated, 1 routed) and tools; unique 5,126 | Fixed: "every one of the 5,126 routed items". The 5,404 generated stage-1 outputs were all identical. Notebook corrected below. |
| B6 d sign reversed vs 4.7 definition | Correct: b6_analysis computes B6 system minus reference | 4.7 now states B6 reverses roles (B6 system as comparator). Verdicts unchanged; Gemini's "matched" re-derivation for T1b Spider uses the other convention. |
| "two amendments" vs three | Correct (1, 2, 2a) | Fixed in 3.5 and Appendix B. |
| "locally" + "exploratory" in abstract | Accepted | Added "preregistered locally", "In exploratory runs". |
| METAR/MedCalc adapter training sizes and recipe missing | Correct | Added to 4.5: 8,000 reports / 265 stations; 9,827 notes, explanation+answer target; Part B LoRA recipe. |
| Tools adapter below base on BFCL core/para/para2 not mentioned | Correct (93.9/94.2, 89.6/92.7, 85.4/89.2) | Added to 4.1. (1.7B code point not added: 1.7B library core composite is above base; per-benchmark in appendix.) |
| Pooled (full FT, 6 domains) vs library (LoRA, 2 domains) confound | Correct | Limitations bullet added. |

## Should / Could

| Point | Disposition |
|---|---|
| B6 switch: template + sampling confound for the SQL adapter | Accepted; sentence added in 4.7. |
| "cost" -> output tokens; Fig 1 "at any token budget" | Accepted: "output length"; caption "under any prompting or thinking condition". Thinking-budget caps, latency, B3 prompt tokens: not run; deferred. |
| Gate stop rule fired, buried in appendix | Accepted; one clause in 4.6. |
| Intro "survives constrained decoding" -> format-only | Accepted. |
| Wrong cross-ref for 4-bit result | Accepted (Sections size and nulls). |
| Table 3 rounding (67.5 vs 6.65) | Accepted: caption note. |
| Two-stage token caption | Accepted. |
| Router external validity; SQL self-correction loop | Accepted as Limitations bullets. |
| FLOPs formula ambiguity; "Station"; "Part F"; replay undefined in Table 7; "passes" on BFCL | Accepted. |
| Per-domain BIRD/BFCL split of B3/B6 core/para2 composites | Deferred (CPU, small): Spider/BFCL full sets already in Table 6. |
| Test-split isolation from agents sentence | Accepted after Stephen confirmed (2026-11-26): procedural guard (--allow-test) + instructions, files readable; added to 3.5. |
| 4B zero-shot thinking METAR row (31.3) in Table 4 | Deferred (Could). |
| 50/50 splits; "locked card"/"notebook"/Part labels jargon; Part B/C defined before use | Deferred (Could/Should, wording pass at C3). |
