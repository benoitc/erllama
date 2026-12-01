# DeepSeek V4 Flash 0731 with DSpark on two GB10s

Through erllama’s streaming chat API, enabling DSpark raised cold-request throughput from 18.2 to 25.8 tokens/s on the coding prompt and from 20.7 to 26.1 on prose. Both follow-ups restored a checkpoint on both machines and continued drafting. These are single measurements with greedy sampling. The drafted replies differed from ordinary decoding.

| Prompt and turn | Target only, tokens/s | Head loaded, explicitly off, tokens/s | DSpark default, tokens/s | DSpark first visible text | Accepted / drafted |
|---|---:|---:|---:|---:|---:|
| Code, cold | 18.23 | 17.59 | 25.82 | 1,042 ms | 60 / 69 |
| Code, warm | 18.29 | 18.57 | 28.03 | 400 ms | 31 / 32 |
| Prose, cold | 20.74 | 21.24 | 26.09 | 345 ms | 47 / 95 |
| Prose, warm | 18.37 | 18.16 | 27.72 | 397 ms | 31 / 31 |

Each arm loaded a fresh split model before timing. We ran code first, then prose, with one request at a time and no warm-up. On each cold turn, the HTTP client requested 96 tokens. It sent the returned assistant text and a new question for 48 more tokens. Throughput divides output tokens by wall time from submission until the stream ended. Every measured stream returned its full token count as visible content. The code cold-turn times include the first request on a fresh context. [Prompts](../2026-11-25-context-speed/dspark/prompts.json) · [Timings and token comparisons](results.json)

We used the original 86.72 GB mixed GGUF, the 12.52 GB standalone 0731 head on rank 0, llama.cpp v1.1.0, CUDA, and NCCL over RoCE. The context had 2,048 tokens, four sequences, unified KV, a batch limit of 512, and two rollback snapshots. The headless arm loaded the target alone. The explicit-off arm loaded the head and sent `"speculative": false` on every request. It still maintained draft state for checkpoints. In the default arm the client omitted the speculative field, and the server selected DSpark with at most two guesses per round.

The target was `antirez/deepseek-v4-gguf` at `f71f23d552d664e523b422157b2befbf74040380`.
The BF16 head was `ggml-org/DeepSeek-V4-Flash-0731-GGUF` at `64da7c18350c54db6406cd085731f2a34363bf66`.
The SHA-256 of the target on both hosts was `ca22ae2f838e14077c22bc1c1417b71b45b5e5a3687bd96c2ac6e17fdb6261c0`.
After copying the matching embedding and output tensors into the standalone head, its SHA-256 was
`c61930289db67de27bf4fb673cd07ab5bdb8e18c49a0cef5c2868681fad7a468`. [Head assembly script](../2026-11-25-deepseek-dspark/probe/weights.py)

## Checkpoints and concurrent requests

The code follow-up reused 161 of 176 prompt tokens. The prose follow-up reused 152 of 167. Both hits read a saved checkpoint from the RAM tier after the first request released its sequence. The coordinated restore took 123 ms for code and 125 ms for prose. The code checkpoint held 18,947,756 bytes of target state on each rank and another 790,028 bytes of draft KV on rank 0. This head’s auxiliary state was a one-byte version marker.

Four overlapping requests exercised the ordinary batched path. One request cancelled after five tokens. Its replacement returned ten tokens, both shorter neighbours finished, and the surviving request resumed drafting for ten rounds with 13 of 20 guesses accepted. The concurrency check used the streaming library API. All timed conversations used HTTP.

## Output comparison

Ordinary decoding produced identical token IDs and visible text on all four requests with and without the head loaded. With DSpark on, the cold code reply shared its first 69 tokens with that control. The cold prose reply shared 15. We also sent DSpark the exact control history for each follow-up. Those replays missed the cache because the preceding DSpark replies had differed. The code replay diverged at its first token and the prose replay after ten matching tokens. A later run, described below, matched the cache conditions as well.

This run caught an extraction boundary in the native wrapper. The head requests target layers 41, 42 and 43. DeepSeek exposes the final output of its 43 blocks at extraction index 43. The first build refused to load it. The reported measurements use the corrected bounds on rank 0 and the follower.

## Replaying the first differing token

On two GB10s, the normal HTTP endpoint reproduced the cold code difference at output token 70 and the prose difference at token 16. In both cases the next round sampled the token ranked first by the preceding target verify row. All 280 emitted decisions covered by the live trace matched their target row’s top token. The first two output tokens in each of the four requests fell outside those traced rows.

| Cold prompt | Ordinary token ID | Ordinary lead | DSpark token ID | Live target lead |
|---|---:|---:|---:|---:|
| Code, token 70 | 14 | 0.321 | 63 | 0.079 |
| Prose, token 16 | 48650 | 0.478 | 13216 | 0.187 |

The lead is the top logit minus the runner-up. The same two tokens traded places in each case. We replayed the same committed IDs on a fresh two-rank target with target feature extraction enabled. Using the full recorded batches, including rejected guesses and the corresponding trims, reproduced the live top eight logits exactly at both differences. Using single-token history with the same final three-row verify chose the ordinary token. Keeping the recorded history and evaluating the final row one token at a time also chose the ordinary token. Thus the previous batches and the width of the final verify both affected these decisions. At both differences DSpark followed the target’s changed ranking.

For each follow-up we sent the same user and assistant history from the ordinary conversation to both configurations, disabled cache storage, and confirmed both requests were cold. Code and prose each matched for all 48 output tokens. Replaying the 176- and 167-token prompts in the scheduler’s 128-token prefill chunks also reproduced the live top eight logits exactly at the final measured decision in both follow-ups. [Target logits, recorded batch schedules and replay controls](replay.json)
