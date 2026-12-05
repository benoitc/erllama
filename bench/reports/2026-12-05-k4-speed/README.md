# Full K4 gate/up against Q4_K on two GB10s

With four-bit packs on the routed gate and up weights of all 42 expert layers, GLM-5.3-Flash served four users at a median 53.6 tokens/s against 48.1 for Q4_K in the same window, a ratio of 1.115. The verify forward dropped from 120.5 ms to 106.7 ms per round. That is 88% of TensorFold's published 60.8 tokens/s with MTP. First visible text was 100 to 220 ms slower with K4. This window measured speed only: no state, cache or quality gate ran on the full arm. [Per-leg results](matched-http.json) · [Phase times](phases.txt)

| Four users, 250 tokens each | Q4_K control | K4 gate/up | K4, busy-wait | K4, two guesses |
|---|---:|---:|---:|---:|
| Tokens/s, median of 5 | 48.11 | 53.64 | 53.17 | 48.44 |
| Tokens/s, range | 47.41 to 48.86 | 52.11 to 54.02 | 52.21 to 54.15 | 47.18 to 49.66 |
| Verify per round, mean | 120.5 ms | 106.7 ms | 108.4 ms | 135.6 ms |
| Rounds per leg | 146 to 149 | 143 to 150 | 145 to 148 | 120 to 130 |
| Accepted / drafted guesses | 72% to 76% | 71% to 76% | 72% to 74% | 53% to 57% |
| First visible text, median | 885 ms | 1,108 ms | 1,001 ms | 989 ms |
| Pack load, once per model load | none | 39.9 s | 39.9 s | 39.9 s |
| First HTTP request after load | 1.52 s | 1.42 s | 1.40 s | 1.46 s |

## Reading the result

- **The gain matches the offline replay.** The replay projected 13.0 to 15.7 ms saved per round and about 54 to 55 tokens/s. The window measured 13.8 ms and 53.6.
- **Parity with TensorFold MTP needs about 9.5 ms more per round.** The standing gap was 23.3 ms. The remaining candidates are the down projection, the small GPU operations and the rank start skew.
- **First text got slower.** Control legs show first text near 880 ms, with one leg at 1,084 ms. K4 legs sit near 985 ms or 1,110 ms. The prompts prefill in separate forwards of 23 to 30 rows, where the K4 kernel appears slower than Q4_K. This window did not time the prefill forwards on their own.
- **Two guesses do not help.** Rounds drop by about 16%, but each verify forward takes 29 ms longer and acceptance falls to 55%.
- **Busy-wait showed no effect.** The archive does not prove the scheduler flags reached the rank nodes, so this arm is inconclusive.
- **Pack load is 40 s, not three minutes.** All 42 layers loaded in 39.9 s on each rank with hardware SHA-256, paid inside the first forward.

## Protocol

Prompts of 27, 23, 30 and 24 tokens, streaming HTTP, greedy, thinking off, one MTP guess (two in the last arm), 250 visible tokens per request, cache off, TP=2 over NCCL/RoCE, unified KV, four slots, CPUs 0 to 3. Each arm loads a fresh rank group, runs a one-token direct completion that carries the pack load, one HTTP request alone, one warm-up leg and five measured legs. Both arms use the pilot runtime built from `7b4822c` (llama.cpp pin `111f4297`), the same Q4_K checkpoint, Q4_K down projections and the Q8_0 MTP head.

Gates that ran before the timed arms: linked K4 oracles on both ranks, shape checks at 1, 4 and 8 rows on both arms (90 layer reductions per forward, three executions and thirteen rows on each of the 42 layers and both ranks), and a four-user HTTP smoke on the full arm. In every K4 timed arm the device counters equal the forwards counted by layer reductions: 940, 930 and 808 forwards on each of the 42 layers, equal on both ranks.

## Identities

- K4 packs: 42 layers, 3 to 44, `full.identity` `22f7bc14a4321c6cb7c4990ed6cf722cb72234b962d3e5694a8779d8868aa45e` on both hosts, every pack file re-hashed before the window.
- Plugin with hardware SHA-256: `0a71c44d1a588dd0d3992a9ffc1d8352cdebfc453d3b11e4a32970a3e612b23b`.
- Archive: `~/erllama-tp/results/k4-serving-dec05-speed-a/results.tgz` on both hosts, SHA-256 `7f3744cd2ac591bad89dc204242f8978f9d963891f8e8336e7016e4338fa8b73`.
- Window: 00:06:52 to 00:25:43 UTC on 5 December 2026. TensorFold restarted with its original command (DFlash2, four streams, 12 GiB prompt cache) and answered a completion. Both hosts ended with no benchmark rank and a free reservation lock.

## Before K4 can be adopted

1. Run the `full` scope of the [window harness](../2026-12-04-k3-serving/window/README.md): cache, fixed-history, forced accept and reject, cancellation, checkpoint resume, and the paired quality set.
2. Run the downstream task suite against frozen thresholds.
3. Load packs when the model loads, and read the configuration at load instead of from environment variables at call time.
4. Find why first text is slower and fix or bound it.
