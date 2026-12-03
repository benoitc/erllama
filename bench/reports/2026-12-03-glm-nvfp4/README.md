# GLM-5.3-Flash NVFP4 on two GB10s

## Serving decision

Keep Q4_K for four-user GLM serving. NVFP4 averaged **42.23 tok/s**, compared with **48.44 tok/s** for Q4_K on the same two GB10s. It missed the **49.90 tok/s** qualification threshold and two independent quality gates. The rules were frozen in commit `ba70fbdfd2e5a2dec9ba61f8345a4037061241cd` before scoring.

| Four simultaneous users, 250 visible tokens each | Q4_K | NVFP4 |
| --- | ---: | ---: |
| Aggregate tok/s, three repeats | 48.71 / 47.89 / 48.73 | 42.60 / 42.40 / 41.71 |
| Median first visible text, 12 requests | 921 ms | 998 ms |
| Target verification per native round | 119.9 ms | 141.2 ms |
| Output tokens per native round across users | 6.81 | 6.90 |
| Guesses accepted | 74.2% | 75.8% |

Each arm used its paired draft head and one greedy guess. Q4_K ran first, then NVFP4, with one warm-up per load. The four prompt lengths were 27, 23, 30 and 24. Both arms disabled the serving cache for this cold comparison. The HTTP usage field for cached tokens was absent. All measured requests streamed 250 visible tokens. Native round and acceptance metrics are means of the three run-level ratios. TensorFold’s previously measured MTP rate was 60.81 tok/s on this workload. It served the post-window probe only. [Repeat data](repeats/) · [Measurements](measurements.json)

## Eight-row verification

Every complete eight-row round in the four traces performed **90 BF16 layer reductions and two FP32 logits reductions**. Each rank reported identical total layer reductions to its peer in every HTTP run. Q4_K dispatched 42 fused gate/up MMQ kernels and 42 few-row down-projection kernels per target forward. NVFP4 dispatched 84 indexed `mul_mat_vec_q_moe<type 40>` kernels, 42 at each of two grid shapes. Its 126 routed expert tensors use NVFP4 while 531 other target tensors use BF16. The experiment compares the full checkpoints. [Conversion inventory](conversion.json) · [Per-rank counters](rank-reductions.csv)

On rank 0 the summed expert kernel durations averaged 70.7 ms for Q4_K and 74.7 ms for NVFP4. Rank 1 measured 71.8 and 75.1 ms. The approximately 4 ms difference accounts for only part of the 21.3 ms increase in live verification time. Dispatching the dense few-row NVFP4 MMQ path in upstream PR #32610 does not cover these indexed expert operations. The traces were collected separately from the throughput measurements. [Per-round trace data and four Nsight reports](traces/)

## Fixed-history quality

All 56 document token hashes, scored positions and target IDs matched across arms. Positive NLL differences indicate higher loss with NVFP4. Each interval is paired across document means. The overall NLL weights the four workloads equally. Agreement and accuracy use the actual number of scored positions.

| Workload | Positions | Mean NLL difference [95% interval] | Greedy agreement | Top-1 accuracy change, pp | Margin flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 8,380 | −0.2171 [−0.2804, −0.1538] | 84.44% | +0.86 | 956 |
| Code | 20,480 | +0.0035 [−0.0032, +0.0102] | 93.41% | −0.04 | 693 |
| Long context | 16,384 | +0.0098 [−0.0032, +0.0229] | 89.83% | −0.23 | 433 |
| Multilingual | 11,963 | +0.0044 [−0.0089, +0.0177] | 88.61% | +0.12 | 519 |

The overall NLL difference was −0.04985 nats/token. Long context missed the workload upper-bound limit of +0.02. Pooled agreement was 90.07% against a 95% requirement. Chat, long context and multilingual also fell below the 90% workload minimum. The top-1 accuracy screen passed all four workloads. The separate frozen downstream task-evaluation fixtures, scorer and tolerances were unavailable, so their scores remain open. [Scores](quality/scores.json) · [Document pairs](quality/documents.json)

The margin log contains all 5,683 disagreements. In 2,601 cases at least one top-2 margin exceeded 0.5. At chat/ed40566d84c1f6bd position 1202, Q4_K chose the reference token 2421 with a 10.09 margin and NVFP4 chose 10290 with a 1.34 margin. At chat/0a420466a2fc92d0 position 477, NVFP4 chose the reference token 3146 with an 8.51 margin and Q4_K chose 6489 with a 2.14 margin. The examples illustrate why average accuracy and greedy agreement answer different questions. [Full review list](quality/disagreements.csv)

## Follower shutdown

Single-host TinyLlama exited normally under GDB with implicit and explicit teardown. Two-host TinyLlama reproduced the follower failure after Erlang’s monitoring ports closed. The backtrace shows `nif_free_context → llama_free → ggml_backend_cuda_context::~ggml_backend_cuda_context → cudaGraphExecDestroy`. The installed CUDA runtime identifies “driver shutting down” as `cudaErrorCudartUnloading` (4). The coordinator stops followers asynchronously after rank 0 exits, and the hardware helper could begin shutting down the peer VM while its follower was still freeing the CUDA context. [Native stack](teardown/rank-3692687.stderr)

The test helper now waits for all rank processes to exit before stopping the peer VMs. A CPU regression holds a follower alive after the leader exits and checks that shutdown waits for it. On hardware, both GLM explicit-wait runs completed with both ranks exiting normally after drafting. Explicit TinyLlama cleanup also succeeded. The hardware ran the barrier reproducer. The integrated helper was exercised by the local regression. [Hardware reproducer](teardown/nv_teardown.erl) · [CPU regression](../../../apps/erllama/test/erllama_tp_hosts_tests.erl)

## Window and next experiment

The exclusive window ran 02:13:58–02:54:27 UTC on December 3. TensorFold resumed with DFlash2, four streams and a 12 GiB prompt cache and answered “Mars”. Both hosts had zero benchmark rank processes. The raw per-position scores, trace exports and host logs are archived under `~/erllama-tp/results/2026-12-03-glm-nvfp4/` on each host.

Both hosts verified the SHA-256 of `window-b844562c.tgz` as `b844562cb01d4a354ca93a23aa87355d1a255441d59d3580a442f73cacc94f63` and independently verified all 324 members. After checking an off-host copy of both GGUFs, cleanup reclaimed about 183 GiB per host. Available disk space was 219 GiB on fa8e and 245 GiB on e25e. [Archive manifest and deployment receipts](receipts/)

All eight local project checks passed on OTP 28.3.1 after the helper change, including 788 EUnit tests, 14 properties and 186 Common Test cases. Default CT skipped 139 opt-in cases. Hardware coverage here includes the earlier MTP checkpoint smoke, the matched serving window, fixed-history quality and the shutdown reproducer. The full optional hardware suite was not rerun.

Resume the offline Q4_K gate/up investigation. First check whether the captured expert weights already reside on the device before attributing time to host placement. Replay the archived eight-row inputs, require byte-identical fingerprints and a saving of at least 3 ms per round before another serving window. No batching or kernel change was introduced in this trial.

## Two-host smoke

NVFP4 generated 32 visible tokens on each of two HTTP requests. Both the HTTP response and rank 0 counted 13 accepted guesses on the first turn and 11 on the second. With the MTP head loaded, the server saved the first turn and restored its 56-token prefix for the continuation. Q4_K passed the same checks. Both arms used greedy requests without sampling fields, one guess, thinking off, CPU affinity 0–3 and TP=2 over NCCL/RoCE. [Measurements and ordinary token IDs](measurements.json)

| Arm | Turn | HTTP | Visible tokens | Accepted / drafted in HTTP | Accepted / drafted on rank 0 | Prefix restored |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | First | 200 | 32 | 13 / 17 | 13 / 17 | 0 |
| NVFP4 | Second | 200 | 32 | 11 / 19 | 11 / 19 | 56 tokens |
| Q4_K | First | 200 | 32 | 14 / 16 | 14 / 16 | 0 |
| Q4_K | Second | 200 | 32 | 11 / 19 | 11 / 19 | 56 tokens |

The NVFP4 smoke used llama.cpp `111f429748689473e3c7250278cb1e45e2b44892`. The control used its previously validated v1.1.0 binary. The ordinary drafting-off prompt produced five matching tokens. At token six Q4_K emitted ID 279 and NVFP4 emitted 51400. This single-prompt observation has no acceptance threshold. [Q4_K token IDs](smoke/q4k/ordinary-ids.json) · [NVFP4 token IDs](smoke/nvfp4/ordinary-ids.json)

Both controllers finished successfully. Each follower logged a CUDA error during peer shutdown, after its Erlang monitoring ports closed. Neither log includes a stack. The matched-window investigation below identifies the failing destructor. The HTTP responses, rank counters and checkpoint checks had already passed. [NVFP4 follower log](smoke/nvfp4/follower.stderr) · [Q4_K follower log](smoke/q4k/follower.stderr)

TensorFold was restored at 23:56 UTC on December 2 with DFlash2, four streams and a 12 GiB cache. Its command matched the original and a completion returned “Mars”. Both hosts had zero benchmark ranks. Each verified the smoke archive under `~/erllama-tp/results/2026-12-03-glm-nvfp4/smoke-f9a15465.tgz`, SHA-256 `f9a15465ade38f89740d3a6a2f1e7eac88f3de09c64997eded37e423ad8da335`. The model files remain staged for the comparison.

## Candidate and comparison

The candidate uses NVIDIA revision `76348ddb2be2e35e39ecfc00e75dc07703f4f3d5` under the NVIDIA Open Model Agreement. erllama and upstream llama.cpp use the MIT license. Conversion ran off-host. Both hosts verified the target and MTP hashes. The independent readback covered all routed expert codes, expert ordering and scales, and the dense tensors. The four reference prompt token sequences matched during tokenizer preflight. [Conversion inventory and SHA-256 values](conversion.json)

Both models ran on the same candidate binary. Each model had one warm-up and three uninstrumented four-user streaming HTTP repeats with the original prompts, 250 visible tokens, cold cache, one guess, four slots and two rollback snapshots. The client recorded each request and separate Nsight runs traced both ranks. [HTTP harness](matched/nv_matched.erl)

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

The trial branch reproduces the pinned vendor tree with the eight erllama patches. On OTP 28.3.1 the eight local checks passed, including 786 EUnit tests, 14 properties and 186 Common Test cases. Default Common Test skipped 139 opt-in cases. Hardware coverage on this pin in this window covers the two-host smoke. The matched window and subsequent checks are recorded below.
