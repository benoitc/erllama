# GLM-5.3-Flash on two GB10s, 28 November 2026

With one MTP guess, erllama served 24.9 tokens/s to one user and 45.9 tokens/s total to four users. At four users that is 12.4% above ordinary batching. The largest measured costs are the target verification during generation and the shared prefill before the first visible text.

## HTTP serving

Both engines used the same four short prompts, greedy sampling, thinking off and a cold prompt path. Each timed leg returned four successful completions of 250 tokens of visible content, with zero reasoning bytes. The erllama cache policy was off. Rates are the arithmetic means of three uninstrumented legs for erllama and four for TensorFold, including prefill and streaming. First text is the median across 12 or 16 requests per configuration. Each TensorFold mode had a four-user warm-up and alternated one- and four-user timed legs. All reported zero cached tokens. The two engines ran in separate windows on the same day.

| Engine | Mode | One user, tok/s (range) | First text | Four users, aggregate tok/s (range) | First text |
|---|---|---:|---:|---:|---:|
| erllama | ordinary | 20.1 (20.0–20.1) | 317 ms | 40.8 (40.8–40.9) | 956 ms |
| erllama | MTP, one guess | 24.9 (24.7–25.2) | 321 ms | 45.9 (45.6–46.2) | 953 ms |
| TensorFold | ordinary | 28.0 (28.0–28.1) | 128 ms | 27.9 (27.8–28.0) | 328 ms |
| TensorFold | MTP | 39.8 (39.6–40.0) | 136 ms | 61.0 (60.3–61.4) | 361 ms |
| TensorFold | DFlash2 | 41.0 (40.2–41.4) | 135 ms | 74.9 (74.2–75.5) | 341 ms |

With MTP, erllama reached 63% of TensorFold MTP throughput for one user and 75% for four. Against deployed DFlash2, erllama reached 61% at both concurrency levels. The client and prompts match. The engine-specific weights are erllama Q4_K and TensorFold EXL3 with 4-bit experts and Q8 dense/head. The TensorFold deployment uses engine f350cd3e with 121 recipe patches.

## Where the time goes

- With one user, the server averaged 58.3 ms verifying a round, 5.2 ms drafting and 0.46 ms rolling back. At four users those times were 125.1, 8.5 and 1.77 ms. Acceptance per guess was 70.6% and 72.8% respectively.
- At the rank API, four requests averaged 47.9 tokens/s with MTP and 41.8 ordinary. A drafted round committed 6.73 tokens. The single-request library check with **two** guesses measured 25.6 tokens/s after first token against 21.0 ordinary. Comparing these numbers with HTTP requires accounting for the depth and timing boundary.
- A separate four-user trace showed one co-batched prefill taking 790 ms ordinary and 828 ms with MTP. The following decode or batched MTP step took another 110 or 149 ms before first text. For single-user MTP the prefill took 223–259 ms and the following ordinary decode 79–82 ms. The first speculative round began around the time the first text arrived. The trace captured tokenization and cache lookup, but missed the HTTP path's primary template renderer. Template time has no separate measurement in this run.
- For a 4,096-token prefill, logical batch sizes of 512, 2,048 and 4,096 reached 784, 797 and 800 tokens/s respectively. These are medians of three warmed runs per size. The pinned source defaults to a physical microbatch of 512 and the case does not override it. The case log did not expose the effective runtime value. This long-prompt sweep alone cannot predict first text for four short prompts.

The warmed row sweep used one sequence with a 100-token prefix. Every size used a prefix of the same greedy continuation and returned all logits rows. Each wall time is the median of 20 decodes, timed inside the ranks. Both ranks selected the same experts.

| Rows | Slowest-rank wall, ms | Mean distinct experts per MoE layer |
|---:|---:|---:|
| 1 | 48.4 | 8.0 |
| 2 | 59.7 | 14.3 |
| 3 | 70.2 | 18.9 |
| 4 | 82.2 | 23.4 |
| 8 | 107.0 | 39.4 |
| 11 | 124.8 | 46.2 |

The six-point least-squares fit is **53.54 + 7.44 × (rows − 1) ms**. The measured increase from one to four rows is 11.3 ms per extra row. Eight rows of one sequence took 107.0 ms, while the four-user live verify averaged 125.1 ms across rounds. Use the live four-request case when deciding whether an optimization pays.

The one- and three-row GPU captures each contain ten decodes per rank. On three rows the Q4_K MoE matrix-vector kernels took 32.1–32.2 ms per rank. Across ranks the NCCL kernels took 3.5–3.9 ms for one row and 4.2–4.3 ms for three, including peer wait (91 NCCL kernels per decode). The CUDA event record and stream-wait calls together took 0.26–0.28 ms of host API time. These measurements cannot separate peer arrival skew, GPU stream waiting and wire time.

## Next experiments

1. For decode throughput, prioritize step 4. Test one change to expert dispatch or row handling on the same weights. Compare the 2- and 3-row verifies for one user and the live four-user verify against stock. At the observed 6.73 committed tokens per four-user round, matching TensorFold MTP at 61.0 tokens/s would allow about 110 ms for the whole round. With 8.5 ms drafting and 1.8 ms rolling back, roughly 100 ms remains for verification before other serving costs. The measured HTTP verify alone is 125.1 ms. Require a repeatable improvement in HTTP tokens/s and the existing correctness checks before carrying a patch.
2. For first text, measure early emission after prefill and the prefill itself separately (step 9). Removing the observed post-prefill step alone cannot reach the plan's 150/400 ms targets. Include template rendering in the next trace.
3. The Q4 draft head (step 1A) is a small independent trial with a measured total draft budget of 5.2 ms per one-user round. For step 6 the small floating-point matrix products are another measurable candidate (6.4–6.6 ms per traced decode). Keep steps 2 and 3 behind the row experiment until logits, per-rank shard ownership and exchange costs are isolated. Reassess the DFlash2 verify cost before implementing step 5.

## Reproduction and evidence

Build parents were main at 3111694 and the diagnostic branch at 79b4866, plus the benchmark changes archived as review.patch. Both GB10s used driver 580.178.04 and NCCL IB on rocep1s0f0. erllama used the original two-shard Q4_K GGUF, the Q8_0 MTP head, unified KV and two recurrent snapshots. The archive contains the model hashes, per-leg JSON, first-text spans, kernel summaries and Common Test logs.

All five hardware cases passed between 17:39 and 18:08 UTC. The approved window ended at 18:50 UTC. The TensorFold handoff started at 19:09 UTC and was stopped before the first timed leg. The default deployment was restored with DFlash2, four streams and a 12 GiB prompt cache. A separate request returned 24 visible tokens. Both hosts were clear of benchmark rank nodes. The three TensorFold modes then ran in a separately approved window beginning at 19:17 UTC. They share a client and prompts with the earlier erllama run. At 19:34:57 UTC the final request returned “Mars” on the deployed settings, before the 19:47 UTC cutoff. Its raw legs, startup commands, UTC timestamps and final probe are in tf-second-window/ in the archive.

The local checks passed with 777 EUnit tests, 14 properties and 186 Common Test cases. Another 133 optional cases skipped on the Mac. The template trace now also targets erllama:chat_apply/3. That follow-up passed the local trace smoke test and was added after the GPU measurements.

Archive on gx10-fa8e.local under `~/erllama-tp/results/2026-11-28-parity-step0-9ldRwb/`. Original Nsight captures use stamp 1795888478008542 in each host's /tmp.
