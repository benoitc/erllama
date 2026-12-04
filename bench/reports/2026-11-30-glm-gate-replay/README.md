# GLM fused gate/up launch order on two GB10s

Keep the stock fused Q4_K kernel. Reordering its CUDA blocks preserved every output byte and gave no speedup on either rank.

| Mean time per sampled layer call | Stock | Expert-first block order | Samples won by the variant |
|---|---:|---:|---:|
| Rank 0 | 1.14314 ms | 1.14334 ms | 7 of 16 |
| Rank 1 | 1.14795 ms | 1.15094 ms | 5 of 16 |

The four-user profile had measured 50.7 ms across the target model's 42 gate/up calls per verification on rank 0. The experiment above times individual calls on real inputs. The two timing units differ. [Original GPU profile](../2026-11-30-glm-eight-row-profile/README.md)

## What changed

Stock launches a 296 × 16 CUDA grid. The fastest-changing grid index chooses the routed tile, and the next index chooses the output-row tile. The variant launches 16 × 296 and swaps those indices, so consecutive block indices visit successive output-row tiles for one routed tile. Both versions launch 4,736 blocks, use the existing expert and slot tables, skip the same empty tiles and call the same arithmetic implementation. The model's Q4_K weights, tensor layout and accumulation order are identical. CUDA controls the actual execution order of scheduled blocks.

## Inputs, timing and correctness

The ordinary streaming HTTP endpoint served the four benchmark prompts concurrently on the original Q4_K target with one MTP guess per request. All four requests returned 250 visible output tokens. Both ranks loaded the experimental NIF. We sampled four layer calls in each of four eight-row target batches. The selected experts ranged from 36 to 58 per sample, averaging 45.4, and both ranks agreed on every routing map.

For each input the live process held the original weights, packed Q8 activations and routing tables in place and ran stock and candidate into separate, differently initialized output buffers. The rank also saved the activation bytes, slot indices, tile descriptors and stock outputs. Each sample produced 65,536 FP32 values. All 2,097,152 values across both ranks matched byte for byte and were finite.

After warming both kernels, CUDA events timed eight pairs per input on the same stream, alternating which variant ran first. The table averages the 16 per-input medians on each rank. CUDA graph capture was disabled for this diagnostic. Before the run, the rule for advancing to a fresh HTTP throughput comparison required exact outputs, a lower mean time and wins on more than half of inputs on **each** GPU. The timing criteria failed. The HTTP requests used for capture include diagnostic work and carry no throughput claim. [Per-input times, fingerprints and routing counts](replay.csv)

## Reuse

Each host's archive is at `~/erllama-tp/results/2026-11-30-gate-replay/`. It includes the captured input files, raw timing pairs, build script and experimental code. Each binary holds 64 destination slot indices, 296 tile descriptors, the packed activations and the expected output rows. The weights are supplied by the original GGUF. The CSV identifies each rank's activation and output by SHA-256. For a different implementation, first reproduce the stock output fingerprint before timing that sample.

The benchmark used four CPU cores per rank. TensorFold returned to its deployed DFlash2 configuration with four streams and a 12 GiB prompt cache and answered a real completion. The GPU window ran from 10:25:32 to 10:29:29 UTC.
