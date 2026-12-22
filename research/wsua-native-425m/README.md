# WSUA native 425M campaign — engineering replay and matched control
This campaign executes the actual 8-layer TACTransformerLM from PR #26, not a stand-in or generated answer model. WSUA has 21,818,592 trainable parameters; the native TAC MHA control has 21,526,400 (1.36% difference), same embedding, model width384, heads12, depth8, vocab6400 and default TAC identity machinery, seed9301. It is a comparison of the genuine PR operator (dense four-timescale associative state, independent erase/write, read-before-write and bounded two-hop read) versus native attention. Missing authenticated WUA/WD-1 source merge, adaptive CMT/SET record resolution and low-rank storage are explicitly outside PR #26 and this campaign. No claim of complete proposed fusion.

The real-data CPU engineering gate uses a pinned MiniMind tokenizer and WikiText training parquet, 32 scored tokens in each of two updates, exact replay of update2 starting from an on-disk checkpoint. Veritas capture-only output is exactly equal to native prediction. This does not qualify language or recall capability.

## Blackwell gate, matched 5M milestone and 425M continuation
With the actual pinned FineWeb-Edu directory (425M train targets, 1M separate validation targets), use native FP32 first:
```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python research/wsua-native-425m/runner.py --arm wsua --device cuda:0 --tape /path/to/tape --out runs/wsua-gate --context 256 --batch 16 --micro-batch 1
python research/wsua-native-425m/runner.py --arm attention --device cuda:0 --tape /path/to/tape --out runs/attention-gate --context 256 --batch 16 --micro-batch 1
```
Microbatching accumulates gradients using the full batch's scored target count before a single clipped Adam update, avoiding retention of every per-token autograd graph at effective B16. The fixed logical batch is16; microbatch=1 is conservative for the dense unfused WSUA. Timing includes actual model training and clipping, not only a kernel. Try larger microbatch only as a separately verified GPU gate and compare end-to-end throughput, peak allocation and numerical replay; do not assume speed parity. Both arms use the same microbatch regime. If a B16 effective gate is impractically slow or out of memory, stop and report; do not silently substitute a tiny model.

After each exact GPU gate passes:
```sh
python research/wsua-native-425m/runner.py --arm wsua --device cuda:0 --tape /path/to/tape --out runs/wsua-train --context 256 --batch 16 --micro-batch 1 --gate runs/wsua-gate/gate.json --until-targets 5000000 --seconds 3300
python research/wsua-native-425m/runner.py --arm attention --device cuda:0 --tape /path/to/tape --out runs/attention-train --context 256 --batch 16 --micro-batch 1 --gate runs/attention-gate/gate.json --until-targets 5000000 --seconds 3300
```
Run sequentially on one GPU unless distinct resources are independently approved. Every million scored targets creates an atomic checkpoint and receipt. Copy and verify checkpoint bytes/SHA outside the transient GPU session (private user Drive); do not publish weights. Resume with the same exact flags and `--resume`, setting the next milestone via `--until-targets`; 425M is the absolute cap. A milestone is rounded to an optimizer step. No raw data or private identifiers in source.

## Held-out evaluation
```sh
python research/wsua-native-425m/runner.py --arm wsua --device cuda:0 --tape /path/to/tape --out runs/wsua-eval --batch 1 --checkpoint runs/wsua-train/training.pt
```
Run for each arm on identical 1M target tape: NLL, perplexity, top1; 32 disjoint recipient/donor first192-token swaps with identical recent64 and Veritas capture-level sham. No claim of archive recall beyond 256, calibrated geometry, or multi-seed superiority. State resets at independent training windows are a matched protocol, not a model constraint; long-context state-carry learning needs a separately matched stream schedule. Checkpoints carry exact source, tape, GPU, gate hash, optimizer, RNG/cursor. GPU result remains unmeasured until gate actually runs.
