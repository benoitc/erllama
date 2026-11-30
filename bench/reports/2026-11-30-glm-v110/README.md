# GLM-5.3-Flash on llama.cpp v1.1.0

The release pin is v1.1.0 (`bdda03620c7355b4779afa8f78cb86129e9bf408`). The erllama base is `5a88c61`. Both GB10s retain copies of their v1.0.0 stock and mixed-prefill native binaries under `~/erllama-tp/ab-v110-20261130/baseline/`, with SHA-256 manifests under `evidence/`.

## Before the upgrade

These are the historical, uninstrumented four-user HTTP controls. Each request returned 250 tokens with one MTP guess on GLM-5.3-Flash. The erllama target used Q4_K. TensorFold used EXL3. The raw measurements are archived on the serving host under `~/erllama-tp/results/2026-11-30-glm-round-profile/`.

| Historical control | Aggregate output tok/s | Post-first-text ms per request round | Committed tokens per request round |
|---|---:|---:|---:|
| erllama, v1.0.0 tree | 45.2 | 143.8 | 1.73 |
| TensorFold, deployed engine with MTP | 61.1 | 112.2 | 1.75 |

The separate v1.0.0 trace measured 126.19 ms for target verification on rank 0, against 88.50 ms for TensorFold. The 37.69 ms difference applies to those builds, formats and routes.

## What changes in v1.1.0

GLM with two rollback slots now saves recurrent inputs for replay. Its graph joins the old convolution history and projected rows with channels first, then transposes the result. The v1.0.0 proposal to optimize the short, strided history copy targets the old graph. The new MoE cache serves experts placed in host memory. This protocol keeps the routed weights on the GPUs.

erllama now builds `llama_batch_ext` from the same per-sequence token IDs, absolute positions and output flags sent to the follower and drafter. The cache key includes rollback depth because it changes the sizes of the saved replay inputs. Each hardware leg checks the native pin loaded on its rank processes.

## Measurement protocol

- Stock HTTP uses the original four prompts, Q4_K target, Q8_0 MTP head, one guess, unified KV, four sequence slots, two rollback slots, RoCE and cold prompts. Keep one warm-up and three measured repeats. Record throughput, first visible text, tokens per round and verify time.
- Compare the original lengths 27/23/30/24 with 26/26/26/26 (104 prompt tokens in both), and 23/23/23/23 (92 tokens). Record the reduction count independently on each rank.
- Mixed prefill uses a separate binary and `ERLLAMA_GLM_MIXED_PREFILL=1`. Compare mixed and stock inside the same version using identical forced inputs. Check token positions, per-rank recurrent and attention state, accept/reject and checkpoint resume.
- Profile eight-row verification after the uninstrumented baseline and regression checks. Any kernel replay must retain input fingerprints and the same expert routing. DSpark uses a different drafter and requires its own comparison.

## Mac regression results

On OTP 28.3.1 the branch built the Metal NIF, passed 784 EUnit tests and all 14 PropEr properties, and passed lint, xref and Dialyzer. Common Test passed 186 cases and skipped 137 opt-in cases. A separate run with TinyLlama 1.1B on Metal passed all 51 real-model cases. The three-rank bootstrap test required at least three dirty I/O schedulers; it passed in the full rerun with four, while the ordinary scheduler count stayed at two.

## Stock release on two GB10s

On November 30 the three uninstrumented HTTP repeats produced 48.94, 48.70 and 48.10 aggregate output tokens/s. Each repeat completed all four overlapping requests with 250 visible tokens each and exercised MTP on each request. The median was 48.70 tok/s, 7.7% above the archived v1.0.0 control and 79.7% of the historical TensorFold MTP rate. The post-first-text round fell from 143.8 to 135.54 ms, leaving 23.34 ms to the historical TensorFold control. These comparisons use separate measurement windows.

| Stock v1.1.0, medians of the three HTTP runs | Measurement |
|---|---:|
| First visible text | 917 ms |
| Committed tokens per request per round | 1.75 |
| Native verify | 121.26 ms |

### Prefill controls

Rank call medians from the equal-length control. Reduction counts matched on both ranks. Each tensor-parallel forward issued 90 reductions on each rank.

| Four prompt lengths | Stock v1.1.0, ms | Stock forwards | Experimental mixed v1.1.0, ms | Mixed forwards |
|---|---:|---:|---:|---:|
| 27/23/30/24 | 889.3 | 4 | 428.3 | 1 |
| 26/26/26/26 | 409.7 | 1 | 417.6 | 1 |
| 23/23/23/23 | 383.1 | 1 | 384.5 | 1 |

The experimental arm lost rank 0 during its first HTTP warm-up. Its rank timings above measure prefill only. The controller reported a disconnected rank. This attempt did not preserve the native diagnostic.

### State and rollback

On stock, all four sequences kept the expected real token positions on both ranks. Forced accept and reject in the same round passed, as did the four-sequence continuation and checkpoint-resume checks. With fixed teacher-forced inputs, 978 of 1,000 decisions matched the historical v1.0.0 outputs. The stock cache-enabled two-turn HTTP test passed on both GB10s.

The dedicated split suites passed all three rank-failure cases, all four checkpoint cases, both rollback cases, and the batched MTP and scheduler cases. The checkpoint tests restored the mirrored bytes on newly formed ranks and continued correctly with one and four live sequences. The cache-enabled HTTP turn reused a 120-token prefix. The rollback suite exercised an even split and a 3:1 split, taking back one or two tokens.

On the 1,000 fixed decisions, experimental mixed v1.1.0 matched **978/1,000** stock v1.1.0 decisions. The eight per-sequence, per-rank recurrent digests all differed. The mixed build passed forced accept/reject, but its checkpoint continuation had zero clear-lead tokens before its first divergence in one case. It failed the existing acceptance rule. The mixed patch is isolated from the stock release pin. Hardware logs for these legs are in windows `20261130T145118Z`, `20261130T150049Z` and `20261130T151823Z` in the hardware archive.

## Eight-row target verification

After the uninstrumented tests we captured a separate stock HTTP run. Both ranks contributed 14 full eight-row rounds. Every accepted trace interval contained 42 routed gate/up kernels, 42 routed down kernels, 90 BF16 layer reductions, one target output projection and two FP32 logits reductions. The v1.1.0 down projection uses the small-batch Q4_K matmul on a 64×64 grid. Counting only kernels with the old general MMQ name would miss all 42 down projections.

| Stock v1.1.0, traced mean ms per round | Rank 0 | Rank 1 |
|---|---:|---:|
| Target verification | 119.07 | 115.96 |
| Expert gate and up, including activation | 51.02 | 51.16 |
| Expert down | 20.39 | 20.37 |
| Other GPU work | 18.81 | 19.35 |
| Other quantized projections | 20.79 | 20.86 |
| Layer collectives including waits | 8.24 | 4.43 |
| Output projection | 1.46 | 1.46 |
| Between projection and final logits copy | 1.27 | 1.24 |
| Gaps minus overlapping execution within forward | −2.91 | −2.91 |

The archived v1.0.0 trace had rank-0 target verification of 126.19 ms. The new trace is 7.12 ms shorter. The two largest decreases are other GPU work (22.67 → 18.81 ms) and the expert down projection (23.80 → 20.39 ms). Gate/up measured 50.66 ms in the historical trace and 51.02 ms here. In the separately measured TensorFold EXL3 trace, gate/up was 37.88 ms. This leaves a reason to replay gate/up on identical archived inputs. The traces use each engine's own routes and quantization, so they cannot assign the difference to a kernel alone.

### Gate/up replay

We rebuilt the standalone stock and interleaved gate/up kernels against the v1.1.0 CUDA sources. Each rank verified the archived routing, activation and output fingerprints for all 16 cases before timing. Each pair of kernels reproduced the reference output bytes both before and after the alternating runs. This holds inputs and routes fixed across the release boundary.

| Rank | Stock mean of case medians, ms | Interleaved, ms | Faster cases | Saving per kernel | Projected per 42 calls |
|---|---:|---:|---:|---:|---:|
| 0 | 1.1544 | 1.1487 | 16/16 | 0.49% | 0.24 ms |
| 1 | 1.1527 | 1.1474 | 16/16 | 0.46% | 0.22 ms |

The two ranks execute concurrently. At this scale the gain is below the variation in the HTTP runs. Keep the original GGUF and leave the packed layout out. Retire the old convolution-history-copy experiment as well. The new replay graph uses a different layout.

## Initial hardware gate

A stock correctness check failed in the two-guess MTP suite. On the second speed prompt, position 52, row 0 after a rejected draft, the live context chose token 3085 and a fresh prefill of the same committed tokens chose 576. The live top-two margin was 0.6154. The predeclared limit for a disagreement is 0.5. The maximum absolute difference across the live top eight logits was 1.1704, within the separate 2.0 limit. The one-guess benchmark, forced rollback checks and checkpoint passes do not supersede this result.

The general MTP decode and divergence cases passed, as did the duplicate-sampler and per-sequence refusal cases. All ten NCCL tests passed in one rerun after the harness explicitly connected the two Erlang peers before communicator bootstrap. In the initial run the first fixture timed out during connection setup and was skipped. The second mixed HTTP attempt again lost rank 0 in the first warm-up. Its rank stderr supplied no native stack trace.

DSpark remains a follow-up for a validated stock pin. The upstream variant query identifies the draft head. Serving also needs the right draft context, target features, per-request lifecycle and cache restore. The GLM measurements above use its MTP head.

We reran that exact assertion on the archived stock v1.0.0 binary. It also failed on prompt two, position 52, row 0, with the same live token 3085 and fresh token 576. The old live margin was 1.0015 and the maximum top-eight difference was 1.1141. This is a pre-existing failure under the standing protocol. Both versions used the same limits.

Raw reports are under `~/erllama-tp/ab-v110-20261130/` on the hosts. On gx10-fa8e, `windows/20261130T144020Z` holds the uninstrumented HTTP legs, `20261130T160144Z` the profile, `20261130T160705Z` the fingerprint replay window, `20261130T161155Z` the failing stock v1.1.0 test, and `20261130T173745Z` the corresponding archived v1.0.0 test. Each host has its rank's trace and replay CSV. [Machine-readable measurements](measurements.json)

Of the four additional GLM integration cases, three passed, including split-versus-single-GPU logits and cache restore after reload. The four-stream case stopped at its initial solo control. Asked to name three colors, the model returned “Red, blue, and yellow.” and the stop token. The test required exactly 32 streamed tokens and received seven. Its four-stream cancellation assertions therefore did not execute in this case. This is independent of the 250-token performance client, which verified the length of every reply.

### Position 52 control on v1.1.0

We captured the live rounds for prompt two, validated each accepted input against the committed transcript, and reconstructed its history on fresh ranks. The final three-row verify and its sampled row were identical in every arm.

| History before the verify | Top token | Logit of 3085 | Logit of 576 |
|---|---:|---:|---:|
| Live MTP | 3085 | 20.173805 | 19.558422 |
| Replay the recorded verify batches and trims | 3085 | 20.173805 | 19.558422 |
| Replay only the committed rows of each round, with zero trims | 3085 | 20.242460 | 19.704035 |
| Prefill the entire committed prefix at once | 576 | 19.180658 | 20.057508 |

The recorded-batch replay reproduced all eight captured live logits exactly. The zero-rollback arm also disagreed with the one-prefill reference. At this position the reference is sensitive to how the prefix is batched, even when no rollback occurs. Keep the original failed result visible. The revised regression uses the recorded batch schedule to test replay fidelity and the committed-only arm as an independent continuation check. The transcript and full logits are in `windows/20261130T174851Z/new/statecontrol/` on gx10-fa8e.


### Corrected hardware gate

On the same stock v1.1.0 binary, the rollback regression passed on all four prompts. For every selected row the recorded schedule reproduced the live greedy choice and all eight captured logits exactly. A second replay decoded only the committed tokens and passed the original numerical limits for the independent comparison.

The fixed-length fixture now suppresses end-of-generation tokens for both the one-GPU control and split run. Both passed. In the split cancellation case the second request stopped at eight streamed tokens and the other three reached 32 each. The 250-token performance client and its recorded results use their original settings. TensorFold served a real completion after the window. Logs are in `windows/20261130T192729Z`.
