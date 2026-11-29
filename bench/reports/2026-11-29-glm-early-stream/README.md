# First visible text with split GLM and MTP

Enabling `early_stream_token` delivered the first visible text 80 ms sooner for one user and 146 ms sooner for four concurrent users. Each of the three timed repeats showed an improvement at both concurrency levels. The option is off by default.

| Concurrent users | Median first visible text, off | Median first visible text, on | Reduction | Mean output tokens/s, off | Mean output tokens/s, on |
|---:|---:|---:|---:|---:|---:|
| 1 | 318.4 ms | 238.8 ms | 25.0% | 25.08 | 25.08 |
| 4 | 968.7 ms | 822.6 ms | 15.1% | 46.35 | 45.79 |

Both settings used the same build and original GLM-5.3-Flash Q4_K on two GB10s over RoCE, with the five-row MMQ dispatch from #127. The HTTP client sent four chat prompts sequentially or concurrently, with thinking off, greedy sampling, one live MTP guess per request and a cold cache. Every timed request returned 250 tokens with visible content, zero reasoning bytes and no cache hit. Loading was outside the measurement.

The disabled setting ran first. Each setting had a warm-up and three timed legs per concurrency. First text is the median across the 12 timed requests. Full-reply throughput is the mean of the three aggregate rates, including prefill. At four users it was 1.2% lower with early streaming. The runs used a fixed setting order and the concurrent replies varied across repeats.

| Users | Median first text per repeat, off (ms) | Median first text per repeat, on (ms) |
|---:|---|---|
| 1 | 314, 318, 318 | 238, 239, 239 |
| 4 | 969, 981, 932 | 788, 835, 823 |

## Where the time went

In a separate trace, solo requests spent 223–260 ms in prefill with the option off, then 80–82 ms in the first decode. With it on, sampling during prefill took 225–259 ms including the prefill itself. First text followed within a few milliseconds.

The four-user control trace spent 817 ms in the shared prefill and about 151 ms waiting for the first batched MTP round. With early streaming, text arrived at the end of prefill. That traced prefill took 976 ms, so this particular instrumented run saw no wall-clock improvement. The latency table uses the uninstrumented HTTP repeats. The shared prefill alone exceeded the 400 ms four-user target in both traces. The solo prefill also exceeded the 150 ms target. The next latency investigation is the GPU work in the prefill of these same short prompts.

## Correctness and recovery

- All 1,000 solo greedy token IDs agreed across settings. All 12 timed solo response hashes also matched.
- With four concurrent HTTP requests, none of the 12 paired response hashes matched. The three repeats within each setting also produced different hashes for each prompt. These runs establish latency and completion under concurrency. Exact output equivalence was checked separately with a fixed batch.
- With identical guesses and verify rows, zero, one or four sequences sampled during prefill gave identical committed IDs, acceptance and next tokens. The mixed batch exercised both acceptance and rejection. The split resume tests passed for one and four sequences.
- Cancellation between prefill and the next tick left one committed prompt token, no finish key and a reusable sequence. With early streaming on, one generated token was already visible. Both settings passed.

An earlier control measured 315 ms and 962 ms. Its first rank test compared live guesses across repeated prefills. Two consecutive control rounds differed on whether sequence 1 emitted token 8751 in verification or in the next step. The revised rank test holds guesses fixed. On its first run it exposed a native assertion when a forced guess was accepted before a drafter had been registered. Forced guesses now replace proposals after the drafter runs. The HTTP performance measurements use live proposals throughout.

The final window on 29 November 2026 ran from 09:20 to 09:45 UTC. TensorFold was restored after the assertion and again after the successful retry. A completion succeeded on both restorations. Raw per-request timings, trace spans, IDs and Common Test logs are on gx10-fa8e under `~/erllama-tp/results/2026-11-29-early-stream-0CFE5g/fixed/retry/`. The earlier control and seven-round diagnostic are in the parent experiment directory.
