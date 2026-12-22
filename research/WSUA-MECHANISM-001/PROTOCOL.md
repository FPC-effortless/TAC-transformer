# WSUA-MECHANISM-001 — causal synaptic relational mixer

**Status:** implementation candidate; engineering qualification only.  
**Host repository:** FPC-effortless/TAC-transformer.  
**Branch:** research/wsua-mechanism-001.

## Research question

Can a bounded per-head associative state make useful, causal, two-hop relational reads while using separate erase and write controls and a learned multi-timescale retention spectrum?

This is a falsification test of the central WSUA mechanism. It is not evidence that the full WSUA proposal has been built or that its language-model quality is competitive.

## Source and provenance boundary

The indexed source/evidence repositories did not expose an authenticated WUA implementation or WD-1 synaptic source file. The recovered WD-1 observations are therefore treated as reported diagnostics, not imported code or a reproducible frozen checkpoint. The operator below is an explicit implementation derived from the proposed update rule.

The host is the actual trainable PyTorch TAC Transformer. Its existing IdentityState is extended to carry the WSUA synaptic tensor between calls. However, the new tensor is **not** the missing WUA associative matrix, because the exact WUA state schema was not available. This branch must not be described as a verified WUA/WD-1 source merge.

## Implemented operator

For each layer, head and timescale, the carried state is a bounded matrix:

S ∈ R[batch, heads, timescales, head_dim, head_dim].

For each token, the mixer reads the previous state first. It performs one direct read and one bounded relational re-read:

- r1 = q S
- q2 = normalize(q + γ W_r r1)
- r2 = q2 S
- r = r1 + g2 r2

The two-hop cap is fixed in this version. The query/write address projection is shared; the erase address projection is separate. The erase and write gates are independent.

The update is applied separately to each retention bank:

Sbar = λ S  
S' = Sbar − e_gate · e (eᵀ Sbar) + w_gate · k vᵀ.

Four initial half-lives are used: 13.35, 128, 2,048 and 32,768 token ticks. These are initialization priors for a learnable decay spectrum, not imported WD-1 learned parameters. The 13.35-token baseline is motivated by the reported frozen WD-1 decay diagnostic.

## Memory and compute contract

The state is fixed-size with respect to sequence length. There is no token KV cache and no explicit graph traversal. This implementation uses dense feature-association matrices per head and timescale; it does **not** implement the proposed factorized low-rank form or the adaptive-resolution record allocator.

For d_model=128, n_heads=4, four timescales and FP32 state, the extra carried tensor is 64 KiB per layer per batch element (4 × 4 × 32 × 32 × 4 bytes). Across 12 layers this is 768 KiB per batch element, before other state and activations. This is an implementation accounting formula, not a runtime measurement.

## Tests in this campaign

1. Future-token perturbation must not alter earlier operator outputs.
2. Full-sequence and split-stream execution must agree when the returned synaptic state is restored.
3. Erase, write and retention parameters must all receive gradients.
4. Disabling state updates must preserve carried synapses exactly.
5. A fixed-weight key/value tape must support direct associative recall.
6. A fixed-weight two-edge tape must show that the second bounded hop retrieves the linked value.
7. The host Transformer must instantiate the operator, return its state and backpropagate through its learned projections.
8. The host model's prefix logits must remain causal.

## What is not yet tested

No pretraining, 450-million-token run, real-data perplexity comparison, task-specific relational-recall benchmark, parameter/FLOP-matched attention comparison, T4/Blackwell speed profile, compression/record-consolidation ablation, CMT/SET preservation control, independent-source recall, or full WUA checkpoint parity is claimed here.

Promotion requires the missing original WUA state/source pin, a source-authenticated WD-1 implementation or checkpoint, protected held-out task tapes, matched attention and recurrent baselines, multiple seeds, and a measured training/serving cost comparison.
