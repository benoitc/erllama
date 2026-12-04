# Where the four-user GLM verification time goes

At one verified guess per request, erllama's target model took 126.2 ms on the serving rank. TensorFold took 88.5 ms. The largest measured kernel difference was in the routed experts. The gate and up projections alone took 50.7 ms in erllama and 37.9 ms in TensorFold, including their activation. This is across 42 MoE layers in one eight-row batch.

The benchmark ran GLM-5.3-Flash on the same two GB10s with four simultaneous greedy HTTP requests of 250 tokens each. erllama used the original Q4_K GGUF, its Q8_0 MTP head and one guess. TensorFold used its EXL3 checkpoint and MTP head with a confidence floor of 1. The HTTP counters confirmed one verified guess per round for every request. Each engine generated its own replies. Expert identities, activations and weight encodings can differ between engines.

## HTTP controls

| Four users, one guess | erllama | TensorFold |
|---|---:|---:|
| Throughput with tracing off | 45.2 tok/s | 61.1 tok/s |
| Post-first-text time per request round with tracing off | 143.8 ms | 112.2 ms |
| Committed tokens per request round with tracing off | 1.73 | 1.75 |
| Throughput in the leg containing the trace | 45.8 tok/s | 60.3 tok/s |
| Post-first-text time per request round in that leg | 141.6 ms | 113.6 ms |

One warmed control leg per engine reproduced the earlier three-repeat comparison. The erllama control used the same Nsight-launched processes after capture stopped. TensorFold's control used a separate launch without Nsight or engine event timing. Both engines' benchmark ranks were limited to CPUs 0–3 on each host. Thinking was off and all requests took the cold prompt path. [Previous three-repeat benchmark](../2026-11-30-glm-mtp-rounds/README.md) · [HTTP measurements](http-summary.json)

## GPU time by rank

Arithmetic means in milliseconds per steady round. Each erllama rank yielded 14 complete rounds and each TensorFold rank yielded 18. Every included round contains 90 layer collectives and 84 routed-expert matrix multiplies.

| Work | erllama rank 0 | TensorFold rank 0 | erllama rank 1 | TensorFold rank 1 |
|---|---:|---:|---:|---:|
| Routed expert kernels | 74.46 | 57.31 | 75.34 | 57.10 |
| ↳ Gate/up multiply and activation | 50.66 | 37.88 | 51.18 | 37.80 |
| ↳ Down multiply | 23.80 | 18.28 | 24.16 | 18.18 |
| Other quantized projections and associated kernels | 20.77 | 25.46 | 20.78 | 25.53 |
| Layer collectives, including device waits | 8.25 | 4.20 | 4.81 | 3.77 |
| Other GPU work through the output projection | 22.67 | 10.56 | 22.97 | 10.52 |
| Output projection | 1.46 | 1.47 | 1.46 | 1.46 |
| Gaps less overlap through the output projection | −2.70 | −10.56 | −2.67 | −10.64 |
| Elapsed after projection through logits exchange | 1.29 | 0.06 | 1.28 | 0.04 |
| **Elapsed target verification** | **126.19** | **88.50** | **123.96** | **87.79** |
| Elapsed outside verification per round | 15.56 | 24.58 | 16.99 | 25.08 |
| **Time between successive target batches** | **141.75** | **113.08** | **140.95** | **112.87** |
| Of the whole round, time with no traced GPU kernel or copy | 7.69 | 1.69 | 18.40 | 1.67 |

The serving rank's target gap was 37.7 ms. TensorFold spent about 9 ms more **outside** target verification, bringing the traced round gap to 28.7 ms. Outside verification includes drafting, rollback, synchronization and host work. The final row measures idle gaps on that particular GPU. erllama drafts on rank 0.

On rank 0 the routed experts account for 17.2 ms of the target difference. Other GPU work adds 12.1 ms in aggregate, including recurrent-state, attention, routing, float matrix operations and copies. These groups reflect each implementation's kernel boundaries. TensorFold also ran more kernels concurrently. The difference between summed kernel time and elapsed time through the output projection was 10.6 ms for TensorFold and 2.7 ms for erllama. The collective row includes waiting for the other rank, so the time shown there is an upper bound on the gain from changing transport.

erllama's eight logits rows contain 4,956,160 bytes of FP32 scores, reduced in two chunks. TensorFold selects the best local score and token per row on the GPU, gathers 128 bytes per rank and returns 256 bytes on rank 0. The measured difference in elapsed time after projection is 1.23 ms. Both engines' output projections took about 1.5 ms.

## Decision

Benchmark the fused Q4_K expert gate/up multiply first. Capture representative routing IDs and activations from actual eight-row erllama rounds and replay those exact inputs on the stock and candidate kernels. This distinguishes improvements in the multiply from changes in which experts the prompts select. Start with the existing Q4_K weights and a small-batch kernel variant for the observed shapes. Verify output against stock, then repeat the four-user HTTP benchmark. Keep any change only if it survives the end-to-end comparison. The measured cross-engine gate/up difference of about 13 ms is a target for investigation. Its recoverable fraction is unknown.

## Measurement details

Nsight Systems captured CUDA graph nodes, kernels and copies on both hosts for two seconds during steady decode. Each included round began at the target's eight-row input kernel. It finished after the output scores or selected token pairs were exchanged. The next target input marks the full round interval. We discarded partial boundary rounds. Requests on both stacks remained active throughout the captures. TensorFold's independent eight-row CUDA event summaries covered 256 calls per rank and measured 86–89 ms GPU time per verify. erllama's native counter reported 126.6 ms in the instrumented leg. Kernel group totals count simultaneous kernels separately, with the overlap adjustment shown explicitly. The routed expert total includes TensorFold's rotation and combine kernels. The indented rows are components of that total.

Nsight reported insufficient privilege for DRAM counters on both hosts. These timings cannot separate weight traffic from dequantization, arithmetic or launch geometry. The GB10s returned to TensorFold DFlash2 with four slots and the 12 GiB prompt cache. A real chat request returned “Mars”.

The traces, capture scripts and analysis are under `~/erllama-tp/results/2026-11-30-glm-round-profile/` on the GB10s. Rank 0 holds both ranks' compact events. Run `python3 analyze.py` there to regenerate the per-round tables. [Per-round GPU measurements](kernel-summary.json)

## Can TensorFold run the erllama checkpoint?

The deployed GB10 image `tensorfold-glm53-spark:4835fc852d34` (native 1.1.9) refused the first shard of the original GLM Q4_K GGUF in its `info` command. It requires a directory or a Hugging Face repository ID. Given the directory containing both GGUF shards, it returned `no registered Zig family serves model_type unknown`. Both invocations exited with status 1. As a positive control the same binary identified the deployed checkpoint at `/model` as `glm5_next`. These metadata probes used a read-only mount and required no inference window. A same-GGUF comparison is unavailable through this build's normal loader. The share of the expert timing difference caused by weight encoding remains unknown.

## Kernels inside “other GPU work”

We regrouped the original events by kernel name, combining template variants. Every round's sum reproduced its published residual before averaging. The four largest erllama families account for 13.45 of 22.67 ms on the serving rank. TensorFold arranges the same model work differently. Its largest individual entries here were router tiling (1.99 ms), grouped top-k (1.96 ms) and its segmented KDA step (1.85 ms). Differences between individual kernel names cannot establish an equivalent wall-time saving. [All kernel families on both ranks](other-kernels.csv)

| erllama operation | Calls per verify per rank | Rank 0 ms | Rank 1 ms |
|---|---:|---:|---:|
| Floating-point matrix multiplies (`mul_mat_f`, seven grid shapes) | 255 | 5.51 | 5.65 |
| Strided concatenation | 102 | 3.23 | 3.26 |
| Gated DeltaNet update | 34 | 2.82 | 2.81 |
| Vector row gathers | 68 | 1.89 | 1.97 |

The most direct replay is the strided concatenation. GLM joins old convolution history to the new projected rows once each for Q, K and V in 34 recurrent layers. Its generic CUDA kernel launches a 256-thread block for each channel and sequence, with threads iterating over the short history-plus-input axis. All 102 launches used the same grid of 4,096 by 4 by 1 on both ranks. Test a copy that distributes threads over several adjacent channels per block, using the actual source strides and offsets for all three windows. Compare the assembled bytes with stock before timing. The output feeds both the convolution and rollback snapshots. Keep both consumers unchanged in this experiment. [GLM graph](../../../apps/erllama/c_src/llama.cpp/src/models/glm5-next.cpp) · [CUDA concatenation](../../../apps/erllama/c_src/llama.cpp/ggml/src/ggml-cuda/concat.cu)

Removing all 3.23 ms from a 141.75 ms round would improve cadence by only 2.3%, assuming the whole saving reaches the critical path. An HTTP comparison is justified only if the replay shows a material saving. Larger gains require improving other operations too. The 12.1 ms residual gap sums kernel durations across streams and includes work TensorFold fuses into different kernels. The observed overlap and collective waits also share parts of the same timeline.

The rank-0 host still reports insufficient privilege for Nsight GPU metrics. The memory column of `nvidia-smi dmon -s u` reports a utilization percentage. Neither the saved traces nor that percentage gives DRAM bytes per verify.
