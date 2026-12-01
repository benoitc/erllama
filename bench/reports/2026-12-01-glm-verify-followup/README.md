# GLM gate/up and greedy logits exchange on two GB10s

The v1.1.0 GLM run served four requests at 48.7 tokens/s. TensorFold MTP measured 61.1 on its own weights. The largest remaining difference in the traces was expert gate/up at 51.0 ms on erllama and 37.9 ms on TensorFold. These follow-ups isolated a kernel layout choice and the final greedy logits exchange. [Serving run and 14-round profiles on both ranks](../2026-11-30-glm-v110/README.md)

## Expert weights

A Q4_K block holds 256 weights in 144 bytes. For one selected expert on either rank, the gate and up halves together occupy 2 × 1,024 × 4,096 × 144 / 256 = 4,718,592 bytes. We counted each distinct expert once per input. The 16 archived inputs selected 36–58 experts, averaging 45.44. The median effective bandwidth, calculated from stock CUDA event times and these logical bytes, was 185.9 GB/s on rank 0 and 186.1 on rank 1. DRAM traffic can differ through cache reuse and repeated loads. Both the route distribution and weight format can differ on TensorFold. The NVIDIA driver restricts profiling counters to administrators. [Per-input byte counts and timings](weight-traffic.json)

We changed CUDA block order to visit adjacent output-row tiles of the same expert first. The stock and alternate kernels used the same Q4_K weights, tile shape and accumulation. Each rank verified 16 route, activation and output fingerprints before timing. The inputs were captured on the earlier pin and reproduced by the v1.1.0 kernel. We took the median of ten interleaved pairs per input, then averaged the 16 inputs.

| Rank | Stock, ms/call | Reordered, ms/call | Inputs faster |
| --- | ---: | ---: | ---: |
| 0 | 1.1529 | 1.1537 | 4/16 |
| 1 | 1.1440 | 1.1499 | 2/16 |

Keep the stock order. At 42 calls per verify, the observed mean differences correspond to **0.04 and 0.25 ms slower**. A separate attempt at a 64-row tile encountered a CUDA illegal memory access on both ranks before producing a timing. We excluded that attempt. Both windows restored the original TensorFold command and answered a real chat request. [Measurements](measurements.json)

## Greedy logits exchange

GLM's separate output head splits over vocabulary rows. A rank can select the best finite score inside its own vocabulary slice, exchange that score and token ID, then take the global winner. Comparing only the owned slice matters because the missing slice in a host-side tensor can appear as zeros. Equal scores must pick the lowest global token ID.

The standalone CUDA/NCCL benchmark used eight rows, 154,880 vocabulary entries, and two contiguous equal shards. Each rank contributed **64 bytes** (eight float-score/integer-token pairs) and received **128 bytes** in the gathered result. The control summed the zero-padded score rows before taking the global argmax. Both arms started on the GPU. All eight results were checked on every iteration, including cross-rank ties, wins on each shard and negative-only rows. The benchmark used synthetic scores and NCCL over RoCE on rocep1s0f0. After ten warm-up pairs we timed 40 alternating pairs with CUDA events.

| Rank | Sum then argmax, median / p95 | Local argmax and gather, median / p95 |
| --- | ---: | ---: |
| 0 | 0.769 / 0.806 ms | 0.113 / 0.125 ms |
| 1 | 0.769 / 0.804 ms | 0.115 / 0.130 ms |

This saves **0.65 ms per eight-row exchange** in isolation, versus roughly 23 ms per round needed to reach the TensorFold MTP throughput. The serving trace's 1.27 ms interval also includes copies and synchronization. A serving implementation needs access to the actual GPU tensor and its owned vocabulary range before llama.cpp copies it to the host. The next sampler call can still consume full logits after a rejection, a request finishing or an ordinary fallback. Validate those handoffs against the current sampler, and use the full row whenever logprobs, penalties or a trace require it. Mirrored and partial-sum output heads need their own handling.

The CUDA benchmark can be built with nvcc and libnccl on both hosts. Run rank 0 first. It publishes the NCCL bootstrap ID atomically at the file given as its second argument. Copy that file to the peer and launch rank 1 with its path while rank 0 is still running. Per-rank CSV columns are rank, repeat, gather flag and milliseconds. [CUDA benchmark](greedy_exchange.cu) · [Measurements](measurements.json)
