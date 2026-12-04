# Two-layer K4 serving pilot on two GB10s

The four-bit routed gate/up kernel matched the independent K4 reference on both GPUs. With two layers enabled, GLM-5.3-Flash completed four simultaneous HTTP requests and restored a conversation from its checkpoint. The first cold HTTP request paid a large first-use cost. This experiment measured no warmed serving throughput or downstream task quality. [Measurements](measurements.json)

## Same-window HTTP check

Four clients sent the same four prompts as the K3 pilot (24, 30, 23 and 27 prompt tokens in client order), with greedy decoding, one MTP guess and 16 output tokens. Both arms used the same binary and original Q4_K checkpoint over RoCE. The pilot replaced routed gate/up for layers 18 and 43 only. Each arm ran once in a fresh rank group, with no warm-up. [Stock requests](evidence/stock-http-http-smoke.json) · [K4 requests](evidence/pilot-http-http-smoke.json)

| Four clients | Q4_K stock | Two-layer K4 |
|---|---:|---:|
| HTTP 200 / visible completion tokens | 4 / 64 | 4 / 64 |
| First visible text, median | 1.98 s | 20.69 s |
| Wall time for all four replies | 3.31 s | 22.00 s |
| Total tokens/s including first text | 19.35 | 2.91 |
| Native verify per round, 9 rounds | 133.50 ms | 131.28 ms |
| Accepted / drafted guesses | 29 / 34 | 29 / 34 |
| Layer reductions per rank | 1,350 | 1,350 |

Most of the extra HTTP time occurred before visible output. The fixture did not time pack I/O, hashing, upload or graph construction separately. Both ranks recorded 15 forwards and 173 input rows at each selected layer. Three of the four text digests matched stock. The different digest came from the 23-token prompt. [Graph dispatch](evidence/pilot-http-dispatch.json)

## What passed

- **Four native oracles.** The two layers use different codebooks (MCG at 18, PMCGX at 43). On each rank, seven row counts (1, 3, 7, 8, 9, 16, 19), each with two input variants, gave 14 graph calls and 126 rows per layer. All 4,128,768 float outputs matched the independent K4 oracle bit-for-bit. The harness also checked buffer padding. [Rank 0](evidence/rank0/oracle.csv) · [Rank 1](evidence/rank1/oracle.csv)
- **Serving graph.** Real 1-, 4- and 8-row forwards produced finite logits and 90 layer reductions per rank per forward. The dispatch counters agreed between hosts. [Logit fingerprints](evidence/shapes-shapes.json) · [Dispatch](evidence/shapes-dispatch.json)
- **Warm conversation.** Both turns returned 32 tokens and visible text. The second reused the recorded 56-token prefix, after restoring a checkpoint to both ranks. It accepted 10 of 20 guesses. The first turn accepted 12 of 18. [Turn one](evidence/cache-first.json) · [Turn two](evidence/cache-second.json)
- **CPU build and checks.** All eight project checks passed on OTP 28.3.1 with the build capped to two CPUs. EUnit passed 786 tests, PropEr passed 14 properties and Common Test passed 186 cases. The default CT run skipped 139 optional cases. [Native build hashes](evidence/native-build-hashes.json)

## Reproduction and identities

The pilot uses llama.cpp pin `111f429748689473e3c7250278cb1e45e2b44892`. Its packed eight halves per expert/rank use 262,144-byte FC1 units at K4. Across both layers and hosts the packer verified 18,432 source units. Complete pack files are 1,210,056,704 bytes per layer per rank. K4 dispatches `k1_tr3_fc1_ovl<true,false,2,CB>` with `KS1=4` and `WG=2`. The two rank runtimes, plugin and oracle each have identical SHA-256 across hosts. Both ranks put the pilot in the same width-specific cache namespace, distinct from K3 and stock. [Rank 0 packs and source hashes](evidence/rank0/pilot.json) · [Rank 1 packs and source hashes](evidence/rank1/pilot.json) · [Native namespace checks](evidence/rank0/stage.json)

`prepare_fixtures.py` reconstructs each contiguous rank's independent oracle from the archived striped reference, validating its inputs against their capture hashes. The same transform reproduced all four previous K3 reference fixtures exactly. For K4, set `ERLLAMA_EXLR8_WIDTH=4` for the pack/controller scripts. In the shared window directory, run `bash launch.sh prepare <fresh-id>` and then `bash launch.sh run <fresh-id> pilot` with that variable exported. The controller checks hashes and the independent reference before HTTP. [Fixture builder](prepare_fixtures.py) · [Reference hashes](../2026-12-04-k3-serving/window/k4-expected.json) · [Controller](../2026-12-04-k3-serving/window/launch.sh)

The reservation ran on 2026-12-04 from 17:30:45 to 17:39:34 UTC. A stale lock from the previous completed window was traced to an orphaned deployment memory guard. Its parent had exited. The pilot used `flock --close` so the restored guard could not inherit the reservation. TensorFold resumed DFlash2, four streams and 12 GiB of prompt cache and answered “Mars”. The new memory guard was running, both hosts had zero rank VMs and a fresh nonblocking lock acquisition succeeded. Both hosts verified all 50 manifest entries in `~/erllama-tp/results/k4-serving-http-k4-dec04a/results.tgz`, SHA-256 `11a09c2286fa14df8cda605eed0c274c1d55163836ba080dc9f5b9b1286d85b6`.

The earlier isolated K4 gate/up replay measured 793.46 and 809.82 µs on the two ranks. Its 12.99–15.72 ms projected 42-layer saving is an extrapolation from that replay. K4 matches the nominal width of TensorFold's four-bit checkpoint. Quantization, codebook and engine can still differ. The prior K3 pilot used a separate window. A sustained throughput result needs a warmed matched 250-token HTTP run. A serving-format decision also needs the frozen task evaluations, NLL and agreement gates. [Earlier operator replay](../2026-12-03-expert-formats/README.md) · [Earlier K3 pilot](https://github.com/erllama/erllama/tree/7a671c0/bench/reports/2026-12-04-k3-serving)
