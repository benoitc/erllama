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

## Frozen qualification rules

The release owner approved these rules in v20 before the matched benchmark or quality scoring. The Q4_K and NVFP4 arms use identical token histories on the frozen chat, code, multilingual and long-context scoring spans. The frozen set SHA-256 is `6fa7e227d33c555782ba222a89f061d4299d9a95126ce7316096bca0d75678e0`. [Scoring method](../../../scripts/glm_quality/ACCEPTANCE.md)

| Gate | Passing result |
| --- | --- |
| Negative log-likelihood | For each workload, the upper endpoint of the paired two-sided 95% t-interval across document means is ≤ +0.02 nats/token (NVFP4 minus Q4_K). The equally weighted overall mean difference is ≤ +0.01. |
| Fixed-history greedy agreement | ≥95% pooled over scored positions and ≥90% in each workload. Log both models’ top two token IDs and their logit margins at every disagreement. Flag a disagreement for manual review if either margin exceeds 0.5. |
| Next-token top-1 accuracy | Loss ≤2 percentage points in each workload. This screen is necessary. The separate frozen chat, code, multilingual and long-context task evaluations decide task quality. A missing task evaluation leaves qualification open. |
| Serving | Four-user uninstrumented throughput ≥1.03× same-window Q4_K, with all quality and correctness gates green. |
| Same-weight batching or kernel changes | 1,000/1,000 fixed-history decisions, 8/8 recurrent digests, checkpoint/resume, forced MTP accept/reject, cancellation and recorded-schedule rollback. Offline kernel replays must match archived fingerprints byte for byte before timing. |
| Follower shutdown | Merge requires a fix with a regression case or evidence with a regression case that the CUDA error is benign at teardown. Performance collection may proceed independently. |

The trial branch reproduces the pinned vendor tree with the eight erllama patches. On OTP 28.3.1 the eight local checks passed, including 786 EUnit tests, 14 properties and 186 Common Test cases. Default Common Test skipped 139 opt-in cases. Hardware coverage on this pin in this window covers the two-host smoke. Further hardware regression suites and quality scoring remain open.
