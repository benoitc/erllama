# GLM-5.3-Flash NVFP4 on two GB10s

## Two-host smoke

NVFP4 generated 32 visible tokens on each of two HTTP requests. Both the HTTP response and rank 0 counted 13 accepted guesses on the first turn and 11 on the second. With the MTP head loaded, the server saved the first turn and restored its 56-token prefix for the continuation. Q4_K passed the same checks. Both arms used greedy requests without sampling fields, one guess, thinking off, CPU affinity 0–3 and TP=2 over NCCL/RoCE. [Measurements and ordinary token IDs](measurements.json)

| Arm | Turn | HTTP | Visible tokens | Accepted / drafted in HTTP | Accepted / drafted on rank 0 | Prefix restored |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | First | 200 | 32 | 13 / 17 | 13 / 17 | 0 |
| NVFP4 | Second | 200 | 32 | 11 / 19 | 11 / 19 | 56 tokens |
| Q4_K | First | 200 | 32 | 14 / 16 | 14 / 16 | 0 |
| Q4_K | Second | 200 | 32 | 11 / 19 | 11 / 19 | 56 tokens |

The NVFP4 smoke used llama.cpp `111f429748689473e3c7250278cb1e45e2b44892`. The control used its previously validated v1.1.0 binary. The ordinary drafting-off prompt produced five matching tokens. At token six Q4_K emitted ID 279 and NVFP4 emitted 51400. This single-prompt observation has no acceptance threshold. [Q4_K token IDs](smoke/q4k/ordinary-ids.json) · [NVFP4 token IDs](smoke/nvfp4/ordinary-ids.json)

Both controllers finished successfully. Each follower logged a CUDA error during peer shutdown, after its Erlang monitoring ports closed. Neither log includes a stack. The scope of this error is unresolved. The HTTP responses, rank counters and checkpoint checks had already passed. [NVFP4 follower log](smoke/nvfp4/follower.stderr) · [Q4_K follower log](smoke/q4k/follower.stderr)

TensorFold was restored at 23:56 UTC on December 2 with DFlash2, four streams and a 12 GiB cache. Its command matched the original and a completion returned “Mars”. Both hosts had zero benchmark ranks. Each verified the smoke archive under `~/erllama-tp/results/2026-12-03-glm-nvfp4/smoke-f9a15465.tgz`, SHA-256 `f9a15465ade38f89740d3a6a2f1e7eac88f3de09c64997eded37e423ad8da335`. The model files remain staged for the comparison.

## Candidate and comparison

The candidate uses NVIDIA revision `76348ddb2be2e35e39ecfc00e75dc07703f4f3d5` under the NVIDIA Open Model Agreement. erllama and upstream llama.cpp use the MIT license. Conversion ran off-host. Both hosts verified the target and MTP hashes. The independent readback covered all routed expert codes, expert ordering and scales, and the dense tensors. The four reference prompt token sequences matched during tokenizer preflight. [Conversion inventory and SHA-256 values](conversion.json)

The next window uses both models on exactly the candidate binary. For each model run one warm-up and three uninstrumented four-user streaming HTTP repeats with the original prompts, 250 visible tokens, cold cache, one guess, four slots and two rollback snapshots. Collect per-request timings and draft counters, rank reduction counts and two separate steady eight-row Nsight profiles per model. Identify the indexed MoE gate/up and down kernels from the traces. Upstream PR #32610 covers dense few-row MMQ. [HTTP harness](matched/nv_matched.erl)

## Quality decision pending

The existing frozen set covers chat, code, multilingual and long-context text. For each workload the upper end of its paired 95% interval must be at most +0.02 nats/token. The equally weighted overall mean difference must be at most +0.01. The release owner still needs to set the fixed-history greedy-agreement and task-evaluation tolerances. The proposal is ≥95% pooled greedy agreement, ≥90% agreement in each workload and at most a two-percentage-point reduction in next-token top-1 accuracy in each workload. No quality run or timed comparison has started. [Original quality method](../../../scripts/glm_quality/ACCEPTANCE.md)

Serving qualification requires at least 1.03 times same-window Q4_K throughput and all quality and correctness gates. The standing four-user comparison is still 47.71 tok/s for erllama and 60.81 for TensorFold.

The trial branch reproduces the pinned vendor tree with the eight erllama patches. On OTP 28.3.1 the eight local checks passed, including 786 EUnit tests, 14 properties and 186 Common Test cases. Default Common Test skipped 139 opt-in cases. Hardware coverage on this pin in this window covers the two-host smoke. Further hardware regression suites and quality scoring remain open.
