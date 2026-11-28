# GLM expert dispatch on two GB10s

On two GB10s serving GLM-5.3-Flash Q4_K, using MMQ from five rows raised **three-user HTTP throughput from 39.07 to 41.15 tokens/s (+5.3%)**. All three candidate repeats exceeded the best stock repeat. One- and four-user throughput moved by less than 0.5%.

## HTTP serving with the five-row cutoff

Stock uses MMVQ through seven rows for routed Q4_K experts on DGX Spark. The candidate uses it through four. Three users with one MTP guess each give the target six-row batch. The normal one-user and four-user rounds have two and eight rows respectively and exercise the same dispatch on both builds.

| Concurrent users | Stock tokens/s (three repeats) | Candidate tokens/s (three repeats) | Change in mean | Stock → candidate first text, ms | Stock → candidate verify, ms/round |
|---:|---|---|---:|---:|---:|
| 1 | 25.25, 24.83, 24.84 | 25.17, 24.67, 24.94 | −0.2% | 319 → 319 | 58.2 → 58.3 |
| 3 | 39.67, 38.75, 38.80 | 41.31, 40.77, 41.36 | +5.3% | 818 → 801 | 113.1 → 105.4 |
| 4 | 45.83, 45.80, 45.70 | 46.21, 45.48, 45.02 | −0.4% | 948 → 971 | 126.3 → 126.9 |

Each build ran a warm-up and three timed legs per concurrency level through the normal streaming chat endpoint. Stock ran first. The client requested 250 tokens of visible text per prompt, with greedy sampling, thinking off and one MTP guess. The three-user cohort used the first three prompts. The controls used all four. Each leg measures aggregate output tokens over client wall time. First text is the median across requests, and verification time is rank 0's accumulated verify time divided by its drafted rounds. Every timed request streamed 250 tokens, drafted and had no cache hit. The four solo replies had the same text hashes on both builds in every repeat.

A separate three-user trace saw six rows in 143 of 144 batched calls on stock and 141 of 144 on the candidate. Across the timed three-user legs, stock accepted 945 of 1,300 guesses (72.7%) and the candidate accepted 953 of 1,293 (73.7%). The live verify saved 7.7 ms per drafted round. Drafting took 7.34 ms per round on both. The client timings include the effect of the small difference in acceptance.

Both builds passed the HTTP case and the batched MTP correctness case. In the same round, one request accepted a forced guess and another rejected its guess and continued with token 328, matching ordinary decode. Cancellation left the other three requests able to finish. Single- and four-request checkpoint resume and drafter alignment also passed on both builds.

## Initial screening run with MMQ from two rows

Each value is the median of 20 warmed decodes on the slower rank. Both builds decoded the same nested continuation from the same 100-token prefix, with one sequence, both ranks over RoCE, and all output rows requested. Stock ran first, then the candidate. Stock uses MMVQ through seven rows and MMQ from eight. The candidate keeps MMVQ for one row and uses MMQ from two.

| Rows | Stock, ms | Candidate, ms | Time saved, ms |
|---:|---:|---:|---:|
| 1 | 48.3 | 49.3 | −1.0 |
| 2 | 60.2 | 62.5 | −2.3 |
| 3 | 70.9 | 70.7 | +0.2 |
| 4 | 81.5 | 79.3 | +2.2 |
| 5 | 92.4 | 85.1 | +7.3 |
| 6 | 104.5 | 94.0 | +10.5 |
| 7 | 118.2 | 100.3 | +17.9 |
| 8 | 107.6 | 108.3 | −0.7 |
| 9 | 116.9 | 117.7 | −0.8 |
| 10 | 122.0 | 122.5 | −0.5 |
| 11 | 125.3 | 126.2 | −0.9 |
| 12 | 128.9 | 129.0 | −0.1 |

At unchanged widths the candidate took 0.1–1.0 ms longer. This gives a sense of variation in this run. The small three-row difference is within that range. The six-row saving was 10.0% and the seven-row saving was 15.1%.

Both initial hardware cases passed on both builds. All 12 verify inputs matched. The four ordinary greedy replies matched token for token, 250 tokens per prompt. That checks the single-row decoding control.

## Serving decision

Carry the five-row cutoff for routed Q4_K experts on GB10. A full three-user round benefits from the change, and the ranges of the one- and four-user controls overlap between builds.

The common full four-request verify already uses MMQ at eight rows. Speeding up five to seven rows could help rounds with fewer active requests or fewer guesses. It gives no evidence of a speedup for a full eight-row round. The timing sweep measured one sequence per width. The previous [serving baseline](../2026-11-28-glm-parity-baseline/README.md) measured four real requests.

## Reproduction

Baseline commit `f2dab40`, reusing the isolated native build from the parity benchmark. Both candidate rank processes mapped the separately linked candidate NIF. The CUDA code change is confined to the DGX Spark routed Q4_K dispatch threshold. Both rank logs selected NCCL IB on the RoCE interface.

Run the `expert_dispatch` and `expert_dispatch_tokens` Common Test cases for each build and compare the outputs with `scripts/glm_serving/compare_dispatch.py`. The raw results, CT logs and restoration probe are archived on gx10-fa8e.local under `~/erllama-tp/results/2026-11-28-expert-dispatch-q2fMzh/`.

The service window ran from 20:23:38 to 20:34:52 UTC (11 min 14 s). Both ranks returned to DFlash2 with four streams and a 12 GiB prompt cache. The final HTTP completion returned “Mars”.

For the five-row serving comparison, run `expert_dispatch_http,mtp_batch` on both builds, as described in the [hardware procedure](../../../internals/hardware-suites.md). The HTTP JSON, width traces, correctness logs, candidate patch, runner and restoration probe are archived on gx10-fa8e.local under `~/erllama-tp/results/2026-11-28-dispatch-http-UIAFvk/`. Both ranks mapped the intended NIF in each arm. The window ran from 21:58:15 to 22:23:13 UTC (24 min 58 s). TensorFold returned “Mars” on DFlash2 with four streams and a 12 GiB prompt cache.
