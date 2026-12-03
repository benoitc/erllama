# Q4_K expert weight placement on two GB10s

Keep the stock eight-warp Q4_K gate/up kernel and its CUDA device allocations. The live eight-row verifier used device memory for all 84 routed gate and up tensors on each rank. Moving those weights to mapped pinned host memory reproduced the stock output but missed the 3 ms-per-round threshold on both hosts. Reducing the launch from eight warps to four failed the output check. [Measurements](measurements.json)

| Offline kernel replay | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Stock device weights, ms per layer | 1.1556 | 1.1520 |
| Mapped pinned host weights, ms per layer | 1.2007 | 1.1499 |
| Projected time saved across 42 layers | −1.89 ms | +0.09 ms |
| Captures where mapped weights were faster | 0/16 | 11/16 |

## What the server actually uses

The probe intercepted the fused indexed CUDA matrix multiply on the December 3 candidate build of llama.cpp at `111f429748689473e3c7250278cb1e45e2b44892`. Four concurrent HTTP requests each generated 16 visible tokens with greedy one-guess MTP. For eight-row verify calls, it queried the CUDA pointer attributes of the up and gate inputs and the ggml buffer name. On both ranks, all 42 layers had both weights in `CUDA0`, CUDA memory type 2 (device), with local shape 4096 × 1024 × 288. The memory type establishes the allocation API class. GB10 shares physical system memory between CPU and GPU. [Rank 0 pointers](data/placement-r0.csv) · [Rank 1 pointers](data/placement-r1.csv) · [Probe requests](service/placement-requests.json)

## Replay and correctness

Each GPU used its own 16 archived inputs spanning four layers and four decode rounds. For each input the harness loaded the routed expert weights from the original Q4_K GGUF and identified the local shard against the archived output. It compared all 65,536 float outputs byte for byte before timing. The stock and mapped arms ran the same kernel and reproduced all 1,048,576 values per rank. Each arm ran 12 times per input, alternating which arm went first. The table averages the per-input CUDA-event medians. Multiplying the mean difference by 42 estimates a verify-round effect. The experiment did not measure serving throughput. [Timing data and fingerprint logs](data/) · [Replay sources](replay/)

The four-warp candidate changed only the thread count on the eight-row Q4_K configuration, keeping the 128-row tile. It differed from the archive at 32,768 of 65,536 values in every capture on each rank. The first run stopped at the first mismatch. A second, independent replay counted mismatches for every capture and timed only the two exact placements. This rules out the tested launch-only change. It does not evaluate a redesigned warp-to-output mapping.

## Remaining opportunity

On the previously collected Q4_K traces, **150 dense Q8_0 few-row launches of the same grid shape** consumed 14.55 ms per target verify on rank 0 and 14.81 ms on rank 1. The next offline check is to map those launches back to their projection nodes, identify which siblings share an input, and estimate how much launch or activation-read work grouping would save. Identical grid sizes alone do not establish that the operations can be combined. Require exact replay and a projected saving of at least 3 ms before another four-user serving measurement. [Per-rank kernel times](data/target-kernel-times.csv) · [Underlying Q4_K traces](https://github.com/erllama/erllama/tree/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/traces)

## Deployment

The placement and first replay ran 08:14:09–08:17:45 UTC. The independent replay ran 08:18:05–08:20:12 UTC. Both used the idle check, CPU affinity limits and service restoration guard. TensorFold resumed on its recorded DFlash2, four-stream, 12 GiB-cache configuration and answered “Mars” after both windows. Both hosts had zero erllama rank processes afterwards. [Commands and completion receipts](service/)

Both hosts verified all 57 evidence files in `~/erllama-tp/results/2026-12-03-q4k-expert-placement/evidence-617f8c98.tgz` (SHA-256 `617f8c98893b089e5d58c9811f850e6330246f1a32f02996743db3638504f9c9`). Temporary replay builds were removed. All eight project checks passed on OTP 28.3.1. [Archive manifest](service/archive-contents.sha256)
