# Choosing waiting requests by prompt length

Keep FIFO admission. Four simultaneous requests immediately took the four free slots. When there was a backlog and requests ended at different times, the scheduler usually had only one slot to fill. In both cases the prototype made the same decisions as FIFO.

The case that helped was a burst behind four requests that all finished on the same tick. The scheduler could group waiting prompts of equal length. For 250-token replies it advanced two customers by about 1.37 s each by moving two earlier customers back about 1.26 s each. The oldest waiting request always got the first available slot. Even with that fairness rule the second customer could lose a whole generation.

## Measurements

All measurements used the normal model scheduler on an M4 Pro CPU with LFM2-350M-Q8_0. The latency clock starts when each request is sent. It stops at its first nonempty text event. For backlogs the averages below cover the eight waiting requests. Medians of paired differences appear in the final column. Negative values mean earlier text.

| Arrivals | Measured pairs | Did matching change admission? | Change in mean first-text latency |
|---|---:|---|---:|
| Four original-length requests, four free slots | 12 | Never | −0.1 ms |
| Eight waiting, eight distinct lengths, four slots freed together | 12 | Never | −1.2 ms |
| Eight waiting, four lengths repeated twice, four slots freed together | 12 | Yes | −6.6 ms |
| Eight waiting, two lengths repeated four times, four slots freed together | 12 | Yes | −3.9 ms |
| Eight waiting with staggered completions | 12 | Never | −1.4 ms |
| Four speed prompts, four free slots, 250 output tokens | 4 | Never | −0.5 ms |
| Eight text prompts behind four equal-length generations, 250 output tokens | 4 | Yes | −29.5 ms |
| Eight text prompts with varied generation lengths | 4 | Never | +122.2 ms |

The short cases replay prompt lengths with distinct fixed token IDs and greedy generation of 5–12 tokens per request. All 624 per-request output hashes agreed across paired runs. In the 250-token burst, 28 of 48 differed. Every run reached its requested length and reported a cold cache. Changing which requests share a forward can change floating-point results. The hash comparison does not establish a quality difference.

The longer-run controls varied substantially even when the code chose identical cohorts. In the 250-token burst the wall-time differences over the four pairs were −240, +39, +825 and −384 ms. This sample cannot establish a throughput gain.

## Which requests could move

The trial takes the oldest queued request and considers only the first eight already waiting. When at least two slots are free, it selects peers with the same token count as the oldest. It repeats that choice for remaining free slots. It never waits to fill a batch. All free-slot admissions, and all one-at-a-time releases, still follow the ordinary path. The probe examines tokenized text up to 128 tokens. Cache saves were disabled in the benchmark. In a warm deployment the rendered prompt length can differ considerably from the suffix that needs prefill.

The GPU evidence comes from a different experiment. Four equalized 26-token sequences took 404 ms to return sampled tokens on split GLM. The original 27, 23, 30 and 24 took 870 ms. Equalizing moved tokens between requests. A queue policy cannot make that change for the four original users. Staging those same requests at the client also made the last pair wait longer. [Two-GB10 paired-arrival run](../2026-11-29-glm-pair-admission/README.md)

## Reproduction

The baseline is erllama `174491c`, llama.cpp v1.1.0, OTP 28.3.1 and the CPU backend with four compute threads. The LFM2 file SHA-256 is `b7bfeab6495a1ae3ae78811c1297df9f301b35261ff9580d42fb30dc4dc9034b`. Both scheduler modes use the same BEAM and the same NIF. Two model processes are loaded before timing. Each workload warms both modes and alternates their order across repeats.

The harness submits real asynchronous requests through the same gen_statem call as `erllama_model:infer/4`. Sending them from one process fixes the arrival order. In the text cases, tokenization happens before the clock starts. This excludes the HTTP adapter. Each row records first visible text, admission, completion, number of generated tokens, output hash and cold-cache status. The cohort records give the lengths already waiting and the lengths actually chosen. [Compressed JSONL](runs.jsonl.gz) · [Harness](queue_trial.erl) · [Experimental scheduler patch](trial.patch)

Run in a disposable checkout of that baseline after compiling the normal test profile. The patch only changes the model process in the experimental checkout.

```sh
d=bench/reports/2026-12-01-queued-admission
git apply "$d/trial.patch"
mkdir -p /tmp/erllama-admission-beams
erlc -Werror -I apps/erllama/include -o /tmp/erllama-admission-beams \
  apps/erllama/src/erllama_model.erl "$d/queue_trial.erl"
export LLAMA_TEST_MODEL=/path/to/LFM2-350M-Q8_0.gguf
TRIAL_REPS=12 TRIAL_CTX=1024 erl +S 2:2 +SDcpu 2 -noshell \
  -pa _build/test/lib/*/ebin -pa /tmp/erllama-admission-beams -s queue_trial run
TRIAL_REAL=1 TRIAL_REPS=4 TRIAL_CTX=2048 erl +S 2:2 +SDcpu 2 -noshell \
  -pa _build/test/lib/*/ebin -pa /tmp/erllama-admission-beams -s queue_trial run
```
