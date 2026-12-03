# Grouped Q8_0 projections on two GB10s

Keep the stock projections for four-user GLM serving. Grouping Q, K and V gave byte-identical results and saved **0.60 ms on rank 0 and 0.54 ms on rank 1** per eight-row verification round. Both fell below the 3 ms cutoff. The one reservation ran from 09:19:59 to 09:23:37 UTC on December 3, including TensorFold shutdown, model loading and service restoration. [Decision by rank](evidence/decision.json) · [Window log](evidence/window.log)

## Which operations share work

The earlier Q4_K trace contained 150 dense Q8_0 launches of grid 256 × 1 × 1 per rank and target forward. Probing the real operations on the same candidate pin identified 102 Q/K/V projections, 45 attention output projections and three dense feed-forward down projections. GLM's 34 recurrent layers each contributed a Q/K/V triplet. All three inputs in each tested triplet had the same tensor identity, data address, stream and activation bytes. The other 48 operations consume later intermediate results. They cannot join these triplets. [Previous kernel profile](https://github.com/erllama/erllama/blob/eedb8bf31b9e98140198ff23d8e3cf2bd2cb5b80/bench/reports/2026-12-03-q4k-expert-placement/README.md) · [Rank 0 captures](evidence/rank0.csv.gz) · [Rank 1 captures](evidence/rank1.csv.gz)

## What the replay actually saved

| Candidate | Rank 0 ms saved per verify | Rank 1 ms saved per verify |
| --- | ---: | ---: |
| Group Q and K, copy results to individual buffers, run V separately | 0.31 | 0.21 |
| Group Q, K and V, copy results to individual buffers | 0.60 | 0.54 |
| Group Q and K, omit result copies from timing | 0.49 | 0.34 |
| Group Q, K and V, omit result copies from timing | 1.08 | 0.86 |

The probe used two real eight-row inputs at every recurrent layer on each rank. It packed the original Q8_0 weight rows ahead of timing, shared the input quantization and called the pinned CUDA matrix multiply. The reference was the original three projections on the same input. Before timing, every arm compared all output bytes with the live results and recorded SHA-256 fingerprints of the input and three outputs. In total each arm checked **6,684,672 float values per rank**. Timing used ten rotated repeats per arm and input. For each of the two verifies we summed the 34 per-layer median differences. The table averages those two sums. The two optimistic arms copied results out after timing for the exactness check.

The diagnostic disabled CUDA graph capture to read the live tensors and time launches. The stock three projections accounted for about 8.0–8.2 ms across the 34 layers in this replay. Grouping still reads all three weight matrices. The results are kernel replay measurements. The candidate missed the cutoff even when the output copies were left outside timing, so the script skipped the serving comparison. The latest measured four-user Q4_K figure remains **48.44 tok/s**. [Earlier HTTP benchmark](https://github.com/erllama/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md)

## Repeat the pack

From a controller with SSH access to the prepared GB10 pair, run this once from this report directory.

```sh
bash pack/run.sh
```

The runner uses the existing Q4_K model, paired MTP head, OTP 28.3.1 host harness and llama.cpp build at `111f429748689473e3c7250278cb1e45e2b44892`. It compiles on two CPU cores before the reservation, verifies the same probe binary on both ranks and waits for TensorFold to be idle. One model load covers mapping, stock replay, both grouping widths and both output-copy controls. Each candidate qualifies independently. Only a byte-exact candidate saving at least 3 ms **on both samples on both ranks** proceeds to a same-window stock/candidate HTTP comparison. The runner restores the original launch command, checks a real completion, verifies the archive on both hosts and cleans its working directories. The conditional serving leg did not run in this trial. The reusable controller stages a fresh directory for each run. [Runner](pack/run.sh) · [Decision logic](pack/gate.py)

Both hosts verified the 26-file archive `~/erllama-tp/results/gb10-q8-pack.gqBTKJ/evidence-c8a67983a585.tgz` (SHA-256 `c8a67983a5858b12ebb6664a9bad80a5d9850e9d6948f1576588c1f2b121fe36`). TensorFold resumed with DFlash2, four streams and a 12 GiB prompt cache, and answered “Mars”. Both hosts had zero erllama rank processes afterwards. [Archive manifest](evidence/archive-contents.sha256) · [Restored service response](evidence/restored.json)

A separate CPU-only rehearsal exercised the reusable controller against the archived inputs and timings. It rebuilt and distributed the probe, reproduced the same decision, and verified all 26 evidence files on both hosts while TensorFold continued serving. All eight project checks passed on the experiment worktree.
