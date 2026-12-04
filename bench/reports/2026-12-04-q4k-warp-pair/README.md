# Q4_K eight-row replay, two output fragments per warp

This offline comparison uses the unmodified Q4_K GGUF and the 16 archived gate/up calls on each of two GB10s. The four physical warps each compute a pair of 16-row output fragments. They load the same eight RHS activation columns once per inner K block and use those values for both fragments. The two independent FP32 gate/up accumulator groups keep the stock reduction order. The shared-memory loader still fills the entire 128-row tile and writeback covers every output channel.

An earlier launch-only change from eight warps to four left 32,768 of 65,536 values different on every input. Its MMA and writeback still assigned just 16 output rows to each of four warps. Stock uses eight warps and 16 output rows per warp. The new mapping assigns 32 output rows per warp. This changes per-thread register usage from 158 to 236; PTXAS reports zero local memory and zero stack on both.

Both stock and candidate passed all 32 archived rank-specific captures, 2,097,152 candidate floats in total, before either GPU recorded timings. For each timed input the harness alternates which arm runs first across 12 pairs, checks both outputs again, and reports CUDA-event time. The projected round saving is 42 times the mean of the per-input differences between the median stock and candidate times. Both GPUs must recover at least 3 ms to qualify for HTTP measurement. This replay measures the gate/up kernel only.

| Rank | Stock ms/layer | Pair ms/layer | Saved ms/round, across 42 layers | Captures faster |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.1251 | 1.1366 | −0.48 | 2/16 |
| 1 | 1.0818 | 1.1032 | −0.90 | 0/16 |

The pair missed the 3 ms gate on both ranks. Keep the stock kernel and close this variant. Every output remained byte-exact after timing. The service guard admitted the replay on both hosts at its original 640 MiB reserve, with no overlapping or discarded attempts. TensorFold stayed deployed and returned “Mars” after the run. No HTTP speed is inferred.
