# Addendum deviations (preregs/2026-11-26-addendum-baselines.md)

## Deviation 1 (2026-11-26 ~04:40 PT): BIRD databases missing from the worktree at scoring time; 12 runs rescored

- **What happened.** The worktree had the `data_partd` link the card names (Spider databases for B2) but no `data`
  link, so `harness_d/score/sql.py` could not resolve the BIRD SQLite paths (`data/eval/sql/bird_dev/databases/...`)
  of the core and para2 BIRD items. Every BIRD item in B3 core (`bird_dev`, 767 routed items) and para2 (`bird_pp`,
  289) scored 0 for every arm, including the 5-shot arms. Found when the first B5 analysis showed 0.0 at both seeds.
- **Fix.** `ln -s $MOM_MAIN/data data` (gitignored), then `harness_d.aggregate` rerun, unchanged, for the 12 affected
  runs: `addB3/b3-qwen3-{4b,8b}-{fs5,think-s0}-{core,para2}` and `addB5/r-b3-qwen3-{4b,8b}-think-g1-{core,para2}`. The
  old files are kept as `scores.pre-rescore.json`. No generation was rerun, no GPU used, no frozen file changed.
  Scoring is deterministic given outputs and databases; the rescored 4B 5-shot BIRD value (38.2) is in line with the
  locked untouched 4B (39.5, Part B test).
- **Effect.** B3 core and para2 move substantially (the zero BIRD scores had penalised every routed arm); Spider, BFCL,
  B1, B2, B4 are unaffected (no BIRD items). `addendum_analysis.py --blocks B3` and `b5_analysis.py` rerun.
- **Card.** Freeze-and-run step 2 should have listed the `data` link beside `data_partd`.
