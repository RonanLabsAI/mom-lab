# Gemini review of the V1 card: dispositions

Reviewer: Gemini 4 Carbon high (agy), 2026-11-27 ~09:10 PT, on the draft card (commit 092a949) with paper 3's Part B
card. Raw output: `2026-11-27-gemini-v1-card.raw.md`. Facts checked against the pinned configs and the code before
disposition. Card changes are in the commit that freezes stage card.

| # | Sev. | Point | Disposition |
|---|---|---|---|
| 1.1 | blocker | Granite uses muP-style multipliers; pooled lr 2e-5 untested; library lr also untested | **Accepted.** Dev lr check, seed 0: pooled {1e-5, 2e-5, 5e-5}; LoRA {1e-4, 2e-4, 4e-4} on sql and tools. Winner by dev core composite (pooled) / mean of the two domains' dev scores (LoRA), frozen in stage dev; distilled uses the pooled winner. Paper 3 also chose lr on dev (Part A). |
| 1.2 | major | User-inlined tool schemas handicap untouched bases | **Rejected as a design change**: paper 3 inlined schemas for every model including Qwen3, which also has a native tools format; keeping the protocol is the replication. Stated as a limitation. N14M audit for system turns / Qwen tags **accepted** (stage card check). |
| 1.3 | major | Granite size gap 2.59x vs 2.04x; H2-G is a stricter test | **Accepted.** Memory ratio fixed in stage card; H2-G labelled as a stricter memory regime in the replication table; points-per-GB co-reported (descriptive). |
| 1.4 | major | Tokenizer changes step counts; distilled token confound may flip | **Accepted.** tokens-per-update per arm = 65,536 x (Granite tokens / Qwen3 tokens of that mixture), so optimizer steps match paper 3's arm; max length 8,192 and 4,096 new tokens kept, per-domain drop and truncation rates reported; distilled vs pooled supervised tokens reported with paper 3's figures. No extra matched arm. |
| 1.5 | major | Verdict-equality "replication" is the significance fallacy; k=1 route degeneracy; seed variance | **Accepted.** Cross-family difference-in-differences with bootstrap CI (paper 3 per-item scores exist) and routed vs unrouted decomposition, descriptive; seed SDs reported; verdict side-by-side kept but not called replication on its own. |
| 2.1 | major | Candidate list too narrow (OLMo, Llama) | **Accepted (documented).** OLMo 3: 7B and 32B only, no ~3-4B pair. Llama 3.2 3B / 3.1 8B: different releases, community licence, gated. Listed in the card. |
| 2.2 | major | Enterprise post-training may saturate sql/tools; no 1.7B tier | **Accepted.** Dev base scores per domain reported before routing (headroom); one size stated. |
| 2.3 | minor | "Same object" overstated | **Accepted.** Claim narrowed to dense GQA + SwiGLU, same LoRA targets. |
| 3.2 | major | All-six-adapter library | **Accepted as secondary**, droppable by budget (rank 1 to drop). |
| 3.3 | major | Base-init pooled (b3-pooled) | **Accepted as secondary**, 1 seed, droppable (rank 2). |
| 3.4 | major | FP8+LoRA and multi-LoRA serving checks | **Accepted** in the serving smoke. |
| 4.1 | major | Smoke loss on random batches; EOS label test unfalsifiable | **Accepted**: fixed held-out batch loss; unit test that the end-of-turn token is supervised; non-zero gradients on trained parameters. Stripping the "\n" after `<|end_of_text|>` **rejected**: paper 3 supervises "\n" after `<|im_end|>` the same way (the template writes it); generation stops at the eos before it. |
| 4.2 | major | Serving smoke "inspected" loophole | **Accepted**: >= 18/20 identical AND every mismatch must be a near-tie (HF top-2 log-prob gap < 0.1 at the first diverging token), else FAIL; G3, G8, base + 2 adapters in one batch, FP8 + adapter (FP8 arms dropped if FP8 + LoRA fails). |
| 4.3 | major | No distill gate; budget overflow rule | **Accepted**: 500-prompt teacher pilot (stop if drop rate > 5% overall or > 10% in a domain); budget re-projected at stage dev, secondaries dropped in rank order. |
| 4.4 | major | Route rule share >= 0.50 is permissive | **Partly accepted.** Kept as paper 3's rule (replication); RNG already pinned (cv_routes seed 0); share >= 0.75 reported as sensitivity; k = 1 flagged. |
| 5.1 | blocker | Trailing "\n", bos == eos, pad masking | **Checked, not a defect.** Render uses add_special_tokens=False; Granite pad is `<|pad|>` 100256 (not eos), and labels come from the data, so no eos label is masked. Unit test added that the last supervised non-newline token is 100257. |
| 5.2 | blocker | Embedding / attention multipliers bypassed in packed kernels | **Not applicable**: the trainer does not pack and calls the model's own `core.model` forward (multipliers applied inside; sdpa uses the model's attention scaling). GPU loss-parity check with --grad-ckpt added to the smoke anyway. |
| 5.3 | major | logits_scaling differs (10 vs 16), fp32 division, tied weights | **Partly correct** (8B is also tied; Gemini said not). Scaling read from the config, divided after the fp32 cast (already so). Save/reload loss check added to the smoke. |
| 5.4 | major | memory_report head_dim | **Checked, not a defect**: Granite configs have no head_dim key; memory_report already falls back to hidden/heads (64 for G3). Test added. |
| 5.5 | major | FP8 compressed-tensors + LoRA + batch-invariant; Qwen stop strings in harness | **Accepted** in the serving smoke; harness has no `<|im_end|>` stop strings (grep); think-strippers are no-ops without think tags. |

Budget consequence: ~70 GPU-h with the lr checks; ~81 with both secondaries; cap 85 unchanged.
