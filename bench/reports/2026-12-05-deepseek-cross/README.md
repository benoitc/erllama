# DeepSeek V4 Flash on two GB10s: erllama against ds4, and where the forward goes

At four users erllama serves DeepSeek V4 Flash at 61.3 tokens/s against 28.5 to 29.1 for ds4, which runs the requests one after another in this configuration. For one user ds4 leads: 29.1 against 23.3 without a drafter, 32.6 against 31.6 with DSpark. One erllama forward spends about a third of its GPU time in more than 5,000 small operations, the same cost found on GLM-5.3-Flash. Routed experts take 12% to 27% of the DeepSeek forward, against 43% on GLM. [Per-leg results](summary.json) · [Per-section times](sections.json) · [Phase times](phases.txt)

| Tokens/s, median | One user | Four users |
|---|---:|---:|
| erllama, target only | 23.27 | 61.30 |
| erllama with DSpark | 31.60 | 60.11 |
| ds4, one session | 29.05 | 29.06 |
| ds4, four session slots | | 28.47 |
| ds4 with DSpark | 32.60 | |

| First visible text, median | One user | Four users |
|---|---:|---:|
| erllama, target only | 270 ms | 739 ms |
| erllama with DSpark | 275 ms | 884 ms |
| ds4, one session | 198 ms | 13.1 s |
| ds4, four session slots | | 868 ms |
| ds4 with DSpark | 208 ms | |

The ranges are narrow: every measured leg is within 0.6 tokens/s of its median. erllama drafts DSpark for a lone request only, so its four-user figure with the head loaded is ordinary batching. It accepted 516 of 954 guesses on the one-user leg. With one session, ds4 queues the four clients, which is why its median first text is 13 s.

## Where one erllama forward goes

Two seconds of GPU activity were captured on each rank during a four-user leg and a one-user leg. A forward is the interval between two output projections. The sections sum to within 3% of that interval.

| GPU time per forward, rank 0 | One row | Share | Four rows | Share |
|---|---:|---:|---:|---:|
| Quantized dense projections | 16.09 ms | 37% | 17.94 ms | 29% |
| Other GPU work | 15.96 ms | 37% | 19.66 ms | 31% |
| Routed experts | 5.29 ms | 12% | 16.64 ms | 27% |
| Collectives | 3.96 ms | 9% | 5.74 ms | 9% |
| Output projection | 2.60 ms | 6% | 2.43 ms | 4% |
| **Forward** | **43.70 ms** | | **62.58 ms** | |
| GPU activities per forward | 5,486 | | 5,821 | |

Rank 1 matches rank 0 within 0.5 ms on every section except the collectives, which take 3.05 ms at one row and 3.92 ms at four. Rank 0 waits 0.9 to 1.8 ms longer.

## What carries over from GLM

| Finding on GLM-5.3-Flash | DeepSeek V4 Flash |
|---|---|
| Small operations: 18.8 ms and 3,780 activities per eight-row forward | Carries over: 16.0 to 19.7 ms and about 5,500 activities per forward |
| Rank 0 waits longer in the collectives, 2.6 ms per forward | Carries over, smaller: 0.9 ms at one row, 1.8 ms at four |
| Routed experts are the largest section, 43% of the forward | Does not carry over: 12% at one row, 27% at four |
| A hand-written engine runs the one-row forward 13 ms faster | Carries over: ds4 decodes one token in 33.8 ms against 43.7 ms |
| Batched users are a lead over an engine that does not batch | Carries over: 2.1 times ds4 at four users |

The small operations and the rank start skew cost about the same on both models, so work there pays on every model. Expert format work pays mainly on GLM. An extra row costs DeepSeek 3.8 ms in the experts and 1.2 ms in the small operations.

## Protocol

Both engines loaded the same 86.72 GB mixed GGUF on both hosts over RoCE, and the same client sent the four prompts of the GLM parity runs: greedy, thinking off, 250 tokens, streamed, no cache hit. A one-user leg sends the four prompts one after another and a four-user leg sends them at once. Each arm paid its load and one short request before one warm-up leg and its measured legs, three for erllama and two for ds4. Every request returned 250 tokens of visible text and no reasoning.

What differs between the engines:

- erllama is the 1 December DSpark serving build on llama.cpp v1.1.0 with NCCL collectives, a 4,096-token context, four slots and unified KV. ds4 is revision `b3f5018` with its own RDMA transport and a 4,096-token context.
- erllama's DSpark head is the 12.52 GB standalone file and drafts at most two guesses. ds4 uses its 5.99 GB support file with blocks of five.
- The traced erllama arm ran 2% slower than the untraced one.

## Identities

- Weights: `antirez/deepseek-v4-gguf` at `f71f23d5`, model SHA-256 `ca22ae2f838e14077c22bc1c1417b71b45b5e5a3687bd96c2ac6e17fdb6261c0`. ds4 support file SHA-256 `7e319924541db3f7a163ed7e11d7532a70d48228ab59d36cb81e1d4511885360`.
- Archive: `~/erllama-tp/results/ds-cross-ds-a/results.tgz` on both hosts, SHA-256 `2a56cb1e730fb726b6804843e96621fa1fc499b40b9fa7a8b2e17cb930a4f644`. The Nsight captures are in `~/erllama-tp/ds-cross-20261205/windows/ds-a/result/trace/` on each host.
- Window: 07:53:13 to 08:13:54 UTC on 5 December 2026. TensorFold restarted with its original command and answered a completion. Both hosts ended with no benchmark process and a free reservation lock.

## Reproduce

Follow the [window harness](window/README.md), export each capture with `export_v110.py` from the 30 November harness, then:

```sh
python3 analyze.py /path/to/exports > sections.json
```
