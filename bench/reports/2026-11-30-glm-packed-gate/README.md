# Packing the GLM expert gate and up weights together

Keep the original GGUF layout for serving. Packing eight up rows followed by eight gate rows saved 0.44–0.61% inside the fused Q4_K kernel. Applied to all 42 routed layers, the measured per-call difference projects to 0.21–0.30 ms per four-user round. An erllama round took about 143 ms in the earlier HTTP comparison. The two ranks execute concurrently, so their savings cannot be added. [Four-user profile](../2026-11-30-glm-eight-row-profile/README.md)

| Mean of per-input median kernel times | Stock | Packed | Saving | Inputs faster when packed |
|---|---:|---:|---:|---:|
| Rank 0 | 1.15026 ms | 1.14321 ms | 0.61% | 16/16 |
| Rank 1 | 1.14670 ms | 1.14160 ms | 0.44% | 16/16 |

The original kernel alternates reads from the up and gate tensors every eight rows. We copied each active expert's original Q4_K rows, including quantization metadata, into one buffer in that order. The packed kernel reads the buffer sequentially by tile row. The launch grid, token routes, activation bytes, quantization and multiply/activation arithmetic were the same on both paths. The timing excludes reading, packing and transferring the weights.

Each GPU replayed its own 16 archived inputs from real eight-row GLM verification batches. These cover four batches and model layers 4, 18, 31 and 43. Each call wrote 65,536 FP32 values. We identified the rank's weight slice by reproducing the archived stock output, then required the packed output to match the same bytes. Both passed on every input, totaling 2,097,152 checked values per implementation across the two GPUs. We checked the outputs again after timing. Ten stock/packed pairs per input ran in alternating order using CUDA events. [Per-input results](samples.csv) · [Original captures](../2026-11-30-glm-gate-replay/README.md)

At the previously measured 45.6 tokens/s, the projected saving corresponds to roughly 0.1 token/s if acceptance and every other part of the round stay constant. The earlier three HTTP repeats spanned 44.90–46.16 tokens/s. This small kernel saving does not justify integrating the repacking path or running a fresh HTTP throughput trial. There is no measured serving speedup from this experiment. [HTTP baseline](../2026-11-30-glm-mtp-rounds/README.md)

## Reproduction

Both hosts hold the isolated harness under `~/erllama-tp/results/2026-11-30-gate-pack/`. Run `python3 manifest.py` to locate the tensors in the original GGUF, then `python3 verify_inputs.py` to check the saved activation and output fingerprints. Rebuild with `taskset -c 0,1 python3 build.py`. With the GPUs free, run `taskset -c 0,1 ./run RANK ../2026-11-30-gate-replay` on each host, substituting 0 or 1 for RANK. The program exits on a reference mismatch. The archived rank CSVs and `summarize.py` reproduce the table.

The GPU window ran from 10:44:22 to 10:46:28 UTC. TensorFold returned to its deployed DFlash2 configuration with four streams and a 12 GiB prompt cache, and answered a real completion.
