# Four-user GLM decode rounds on two GB10s

At one verified guess per request, erllama and TensorFold kept almost exactly the same number of tokens. TensorFold completed the round about 30.5 ms sooner. Its one-guess setting reached 61.1 tokens/s, essentially the same as the 61.4 tokens/s with its automatic MTP depth. erllama reached 45.6 tokens/s.

| Four concurrent users | erllama, one guess | TensorFold, one verified guess | TensorFold, automatic depth |
|---|---:|---:|---:|
| Aggregate tokens/s, including prefill | 45.60 | 61.12 | 61.38 |
| Three timed repeats, tokens/s | 46.16 / 45.75 / 44.90 | 61.30 / 61.07 / 60.98 | 61.29 / 61.42 / 61.44 |
| Median time to first visible text | 888 ms | 353 ms | 347 ms |
| Mean rounds per 250-token request | 142.9 | 142.3 | 105.3 |
| Guesses verified per request per round | 1.00 | 1.00 | 2.95 |
| Accepted per verified guess | 74.3% | 75.4% | 46.5% |
| Tokens committed per request per round | 1.74 | 1.75 | 2.37 |
| Post-first-text wall time per request round | 142.7 ms | 112.2 ms | 146.7 ms |
| Median time between streamed bursts while all four users were decoding | 139.1 ms | 111.4 ms | 149.0 ms |

With its normal automatic depth TensorFold advances 36% further than erllama per round and takes 2.8% longer per round at the client. The control shows a second way TensorFold sustains the same throughput. At equal verified depth it delivers tokens in shorter rounds. The difference persists after prefill. Shortening time to first text alone cannot close this 250-token throughput gap.

## Setup and measurement

Both servers ran GLM-5.3-Flash on the same two GB10s with the same four concurrent prompts from TensorFold's dec.py, greedy sampling and thinking off. erllama used its original Q4_K GGUF, Q8_0 MTP head, four slots, two recurrent snapshots, NCCL over RoCE, early streaming and ordinary mixed-length prompt processing. TensorFold used tensorfold-native 1.1.9, its EXL3 target, the native GLM MTP head and four slots. The different weight formats are part of the serving comparison. Each configuration ran one warm-up followed by three measured repeats in a block. There was no prefix reuse. The requests all finished at the 250-token limit with visible content and zero reasoning bytes.

This GLM build rejects the generic `--mtp-drafts 1` option. For the one-guess control we used the supported `--mtp-confidence 1`. GLM can still compute longer proposals internally. The confidence policy shortens the chain presented for verification. All 12 timed requests reported exactly one verified guess per round. The comparison matches verification width, and leaves each engine's drafter implementation in place.

The HTTP client timestamped every visible content event on rank 0's host. Throughput is 1,000 completion tokens divided by elapsed time until all four requests finish, averaged over three repeats. For time per request round we summed the intervals from first to last visible text and divided by the sum of the server-reported per-request rounds. These times include scheduling and streaming. Tokens committed per round are one target token plus accepted guesses. Multiplying that figure by the round count accounts for all but zero or one boundary token per request.

For an independent view of cadence, we grouped each stream's content events arriving less than 20 ms apart and measured gaps between burst starts during the period when all four streams had visible output. Using 10 or 40 ms gave the same medians. erllama also reported 446 shared native rounds across the three repeats, averaging 127.2 ms to verify, 8.5 ms to draft and 2.3 ms to roll back. Its native accepted and drafted counts agree with its HTTP responses. TensorFold's HTTP measurements do not isolate GPU verification time.

## What to try in erllama

A prior alternating depth sweep on the same prompts reached 46.0 tokens/s with one guess and 44.0 with two. Giving all four requests a second guess raised the average committed tokens per request round from 1.72 to 2.13, but native verification grew from 126 to 153 ms and drafting from 8.5 to 16.4 ms.

Profile a steady eight-row verification round on each engine with one verified guess per request and all four users active. Capture a short sample on both ranks. Attribute GPU time to routed experts, dense projections, collectives and output logits, and measure how much round time falls outside the GPU work. Check actual DRAM traffic where counters are available, since EXL3 and Q4_K encode the weights differently. Repeat timing with tracing off. This identifies which operation accounts for the largest part of the 30.5 ms client gap before choosing a change to erllama.

## First text

TensorFold's GLM CUDA source implements stepped prefill. Its lane driver advances a prompt by a chunk and can service other streams between steps. These HTTP measurements do not count the actual prefill forwards TensorFold used. In erllama, the equal-length diagnostic changed the tokens assigned to each request. Reordering the original four distinct lengths cannot make them equal. The one-pass prototype on the original prompts reduced median first text to 444 ms but did not preserve all stock greedy choices. [Mixed-length experiment](../2026-11-30-glm-mixed-prefill/README.md)

[Per-request measurements](requests.csv) · [Summary and native counters](summary.json)

The raw HTTP events, launch arguments, client and analysis script are archived on gx10-fa8e under `~/erllama-tp/results/2026-11-30-glm-mtp-rounds/`. Run `python3 summarize.py` in that directory to regenerate both tables. TensorFold returned to its deployed DFlash2 configuration with four parallel users and a 12 GiB prompt cache. The launch arguments matched the pre-test deployment and a real chat request returned “Mars”.
