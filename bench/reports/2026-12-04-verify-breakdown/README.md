# Where the four-user GLM verify spends GPU time

**Eleven verifies can be matched across the two GB10 traces. Rank 0 spent 2.60 ms more per verify in the 90 BF16 collectives. The very first collective accounts for 1.62 ms of that difference.** The previous 3.81 ms difference used 14 rounds per rank from partly different portions of the run. Both results describe the original stock llama.cpp v1.1.0, four-user, one-guess GLM-5.3-Flash capture. This analysis used the archived traces and took no serving window. [Original measurements](../2026-11-30-glm-v110/README.md)

## Timing of the two ranks

| Mean per matched eight-row verify | Rank 0 | Rank 1 | Rank 0 minus rank 1 |
|---|---:|---:|---:|
| First target GPU kernel to final logits copy | 116.78 ms | 115.19 ms | 1.59 ms |
| Time inside all 90 layer all-reduces | 6.77 ms | 4.17 ms | 2.60 ms |
| Difference at the first all-reduce only | | | 1.62 ms |
| Difference summed over the remaining 89 | | | 0.98 ms |

The difference between collective durations needs no cross-host clock correction. The first collective was longer on rank 0 in all 11 pairs, by 1.04–2.21 ms. The total difference across the remaining 89 ranged from −0.83 to +2.60 ms. These are GPU kernel durations. They include communication and any time spent waiting inside NCCL, so the 2.60 ms cannot be claimed as recoverable network time.

The first verify kernel starts on rank 1 about **1.55–1.62 ms later on average**, conditional on one constant offset between the two clock domains. Rank 0's earlier start and the longer first collective point to the beginning of the forward. To distinguish dispatch, pending GPU work and collective execution, record rank 0's command send, the follower's command receive, CUDA submission and the first kernel on each rank in the same round. The existing exports contain GPU activity start and end times only. [Per-round offsets](rounds.csv) · [Every matched reduction](collectives.csv)

The Nsight session starts are 593.347862 ms apart. Adding each session start to its GPU timestamps identifies rank 0 rounds 4–14 and rank 1 rounds 0–10 (zero-based). Each pair falls within 5 ms, while neighbouring verify rounds are roughly 130 ms apart. Each forward contains 90 BF16 reductions, 84 routed expert kernels, the target output projection and two FP32 logits reductions before the final transfer. Rank 0's last interval contains this complete target; its capture ends before the next verify starts, so it only contributes to the paired target timings.

Using unadjusted host timestamps gives an average rank-1 start lag of 0.58 ms. For the adjusted range we require the GPU intervals for each corresponding nonempty ring all-reduce to overlap and intersect the allowable constant offsets over all 990 pairs. The resulting correction to rank 1 is +0.973098 to +1.035850 ms. This is a feasibility interval under that assumption. The capture contains no independent host-clock synchronization measurement. [Clock inputs and archive checksums](summary.json)

## The other GPU work

On rank 0 the original classification gives **18.81 ms in erllama and 10.56 ms in TensorFold**, an 8.24 ms difference. This excludes the routed expert matrix multiplies, quantized projections, output projection and layer collectives. Each reported duration sums GPU activity times through the output projection. Overlapping activities can contribute to more than one kernel's duration.

| erllama operation | Calls per verify | Rank 0 | Rank 1 |
|---|---:|---:|---:|
| Float and BF16 matrix multiplies (`mul_mat_f`) | 255 | 5.40 ms | 5.56 ms |
| Row gathers (vector and scalar kernels combined) | 295 | 3.14 ms | 3.33 ms |
| Gated DeltaNet scan | 34 | 1.49 ms | 1.48 ms |
| CUTLASS kernel | 90 | 1.01 ms | 1.04 ms |
| RMS normalization | 305 | 0.95 ms | 0.98 ms |
| All other activities in this bucket | 2,801 | 6.82 ms | 6.97 ms |
| **Total** | **3,780** | **18.81 ms** | **19.35 ms** |

TensorFold has 659 activities per verify in the same historical bucket. Its router-tile and top-k/group-sum kernels take 3.95 ms on rank 0. Its three segmented KDA kernels take 2.20 ms. Its HC partial, finish and post kernels take 2.28 ms. Fusion and the Q4_K versus EXL3 formats distribute work differently, so subtracting individual rows across engines would misattribute some of the difference. [Every operation on both engines](operations.csv) · [Kernel names and grid dimensions](shapes.csv)

**Next compute experiment.** Map the input tensors and dependencies for the 255 float/BF16 projections before writing a fused kernel. The most obvious consecutive BF16 grid pair (4×1×1 then 128×1×1) appears 68 times, yet all 136 kernel durations together account for only **1.55 ms per round on either rank**. Eliminating their entire measured device time would still fall short of the 3 ms replay threshold. A broader candidate would need to include other projections or row gathers and demonstrate matching input fingerprints and output bytes. The entire float/BF16 multiply bucket is 5.40 ms on rank 0, so recovering 3 ms there alone would require removing over half of it. No serving speedup was measured here.

## Reproduce

Use the original `erllama-r{0,1}.json.gz` exports from `~/erllama-tp/ab-v110-20261130/windows/20261130T160144Z/new/profile/` on the two ranks. The TensorFold exports are `tf-r{0,1}.json.gz` from `~/erllama-tp/results/2026-11-30-glm-round-profile/`. Place the two files for each engine in one directory. The script checks all four SHA-256 digests, the expected signatures and the original per-rank work totals before writing its results.

```sh
python3 analyze.py /path/to/erllama-exports /path/to/tensorfold-exports --out /tmp/verify-breakdown
```

The operation tables use the original 14 closed marker intervals per erllama rank and 18 per TensorFold rank, preserving the published means. The paired timeline uses only overlapping erllama captures. Each CSV names its units, and the per-reduction export includes the unadjusted, session-relative nanosecond timestamps.
