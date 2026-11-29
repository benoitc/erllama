# Qwen1.5-MoE on two DGX Sparks

The five-row CUDA kernel cutoff that helped GLM gave no measurable serving
gain on Qwen1.5-MoE-A2.7B-Chat Q4_K_S. With six simultaneous requests, the
previous cutoff delivered 301.9 tokens/s and the new cutoff delivered 297.3
(−1.5%). Their ranges overlap. A GPU trace confirms both ranks took the
intended kernel path. Keep the published speed claim specific to GLM.

## HTTP serving

Two GB10s split one model evenly over NCCL/RoCE. Each build served the same
greedy prompts over the streaming chat endpoint with six sequence slots, unified
KV, a 4,096-token context and the checkpoint policy disabled. This Qwen run
used ordinary batched decoding. Six simultaneous users can reach the changed
kernel width without a drafter.

| Concurrent users | Previous cutoff, aggregate tok/s (range) | Five-row cutoff, aggregate tok/s (range) | Change | Median first text, previous → new |
|---:|---:|---:|---:|---:|
| 1 | 89.8 (85.3–92.7) | 88.2 (86.6–91.2) | −1.8% | 57 → 59 ms |
| 4 | 237.3 (228.4–242.4) | 238.6 (237.2–240.2) | +0.6% | 82 → 79 ms |
| 6 | 301.9 (298.8–305.1) | 297.3 (295.6–299.2) | −1.5% | 92 → 107 ms |

Each build had one warm-up and three timed legs per concurrency level. The
client used the four GLM speed prompts at one and four users. Six users also
got prompts about railway timetables and pipe organs. Each of the 84 timed
requests completed with HTTP 200 and 250 visible tokens. Aggregate throughput
includes prefill and streaming. The previous build ran first, so the timing
difference includes any drift between builds. [Individual legs](http-legs.csv) ·
[Per-request timings and output hashes](http-requests.csv)

## Fixed input and kernel choice

From the same 100-token prefix, each build decoded the same token IDs at each
width and returned every logits row. Wall times are medians of 20 calls after
three warm-ups. On DGX Spark, PR #127 changes routed Q4_K dispatch at widths
five through seven. The other widths provide controls.

| Rows | Previous cutoff | Five-row cutoff |
|---:|---:|---:|
| 1 | 9.8 ms | 10.1 ms |
| 4 | 13.6 ms | 14.4 ms |
| 5 | 14.8 ms | 15.7 ms |
| 6 | 16.3 ms | 17.2 ms |
| 7 | 18.1 ms | 18.2 ms |
| 8 | 19.4 ms | 19.9 ms |

The target chose the same top token for all 31 fixed-input decisions. The
four solo HTTP replies also had identical text hashes across builds and
repeats. At four and six users, at least one prompt produced different hashes
between repeats of the same build. The concurrent timings do not establish
byte-identical multi-request output. [Inputs, predictions and rank timings](fixed-rows.csv)

A separate Nsight capture covered one warmed six-row call per build.
Each rank made 24 Q4_K expert kernel launches. On rank 0 those launches took
4.24 ms with MMVQ and 4.32 ms with MMQ. Rank 1 measured 4.21 and 4.31 ms.
The gate and up experts are Q4_K in all 24 layers. The down experts are
Q5_0 in 21 layers and Q5_1 in three, and stayed on their original kernels.
Qwen selects four of 60 experts per token. [Captured kernel names, counts and times](six-row-kernels.csv)

## Reproduction details

- Model file `qwen1.5-moe-a2.7b-chat-imat-Q4_K_S.gguf`, SHA-256
  `6d194b4dbd4ca1a293921fbd6e76a62db829b71a297ce02f7557d04322c5ac29`,
  verified on both hosts. [Pinned GGUF revision](https://huggingface.co/qwp4w3hyb/Qwen1.5-MoE-A2.7B-Chat-iMat-GGUF/tree/9ab903a42e907331aad21f6a991552d41ee9b4ac)
- The arms used the archived pre- and post-cutoff native builds from the
  GLM experiment. The rank processes recorded the path of each loaded NIF.
  Both used CUDA GPU 0, direct I/O, `n_batch=1024`, flash attention,
  `NCCL_NET=IB` and `NCCL_IB_HCA==rocep1s0f0`. [Original dispatch comparison](../2026-11-28-glm-expert-dispatch/README.md)
- The runner, test sources, per-leg JSON, model manifest, trace summaries,
  CT logs and restoration probe are archived under
  `~/erllama-tp/results/2026-11-29-qwen15-dispatch/` on the benchmark hosts.
  Each build passed the fixed-input, HTTP and GPU trace cases.
