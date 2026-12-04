# Packed native gate/up replay

The optional replay compares the stock Q4_K gate/up kernel with the Flash TP=2 EXLR8 K2/K3/K4 routed kernel on each GB10. Both receive the same eight rows and route IDs from 16 archived forwards per rank across four layers. The EXLR8 input floats are reconstructed from Q4_K's stored quantizer output. The stock kernel consumes that packed input directly. EXLR8 times its input cast, FC1 and fused result transform. Each candidate uses its own shard’s channel mapping, codebook and scales. This experiment evaluates the routed gate/up component. The archive has no same-call pre-quantization floats or mixture weights.

Run the following from the controller. Each job ID must be unique for a new reservation. Preparation builds the pinned Q4_K kernel on two CPU cores and verifies the ELF on both hosts. Validation verifies the rank weights, source hashes and shared route files on CPU. Resident mode runs probes in idle intervals with TensorFold deployed. Exclusive mode requires a separate serving window.

```sh
bash launch.sh batch <fresh-job-id>
```

Batch mode stages both hosts in parallel, builds the stock control once, validates both ranks once, runs the idle-time comparisons and verifies the archives before cleaning its run directories. The prepared two-host configuration uses the existing rank archives and Q4_K model in `~/erllama-tp/`. The standalone EXLR8 adapter must be installed as `~/erllama-tp/exlr8-replay-v1/bin/exlr8_replay`. Stage all twelve per-layer/width packs under `~/erllama-tp/exlr8-replay-v1/packs/lLLL/kK/` on each host, with its own `rankR.pack`, `rankR.manifest.json` and the corresponding `receipt.json`. [Native adapter](../native/) · [Pack builder](../packs/)

Each width first runs an independent native control on the complete case. Its separately dispatched baseline FC1 and reference finishing implementation generate the full 64 × 1,024 FP32 result. The candidate runs through a distinct FC1 and finishing path. Every output byte must match within that format before timing that width. At calls 127 and 166 a separate CPU reconstruction checks selected routed blocks against the published quantizer within 2% relative L2. This check detects shared coordinate or pack errors in the native reference and candidate. [CPU oracle](../oracle/compare.py) The controller checks positive coverage of all 16 cases on both ranks. A failed width comes out of the timing queue, and both ranks skip timing entirely if no candidates remain. Q4_K verifies against the archived production bytes for its own rank. The tiny CPU dry run checks that a mismatching fingerprint, incomplete case set or bad timing blocks qualification.

CUDA-event timings are separate from archive generation, upload and loading. There are 12 repeats per input. The stock arm runs first on rank 0 and last on rank 1, and EXLR8 width order rotates across calls. The saving is the paired mean of the per-call kernel median differences, multiplied by 42 routed layers. A projection of at least 3 ms on each rank justifies evaluating integration. The resident stock binary on both hosts has SHA-256 `4998daa5336d7fca5fd972d7a833c09800f3c344a4d58704e81560ec38c98ed9`. A measured HTTP result requires an erllama binary serving both formats with the same settings. This standalone adapter has no such integration.

In resident mode the deployed command is inspected before and after the replay and a real completion is checked at each end. Each rank runs at most one replay process. The guard checks the live and queued request gauges and the cumulative request, prompt-token and generation-token counters before, during and after each native invocation. Sampling targets 200 ms intervals while running. Counter changes, lost observation or low headroom cause that attempt to be discarded and retried after idle time. There is a polling interval during which new demand can overlap a running kernel. These results characterize resident replay only.

A short subprocess asks CUDA for free bytes before every launch. The bound includes both 288-expert Q4_K allocations (1.36 GB total), or the actual EXLR8 pack plus the larger of the 192 MiB staging ring and FC1 scratch space. Both bounds include 8 MiB for other buffers and require 640 MiB of additional CUDA headroom. The guard also checks OS available/free memory. CPU preflight hashing issues a page-cache release hint for each verified pack. The stock resident reader releases only the ranges of the Q4_K shards it has copied. Monitoring JSONL and command receipts are archived alongside the replay output.

The separate `run` command implements the original exclusive stop/restore path. The verified bundle lands at `~/erllama-tp/results/exlr8-window-<job-id>/evidence.tgz`. Its `receipts/decision.json` records which widths passed. An overall stock or infrastructure failure can terminate earlier; inspect the retained phase logs and verified archive for the cause.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 test_gate.py
PYTHONDONTWRITEBYTECODE=1 python3 test_resident.py
```

## Preparation receipt

The `dec03-native` CPU-only preflight completed on both hosts. It checked the source revision, per-layer route union, every local half's global ID, all twelve packed-file hashes per rank, their manifest hashes, model shard paths and the 16 unpacked input fingerprints. The rank 0 and rank 1 preflight JSON files have SHA-256 `f5645a2df2cacd29124254b072137e406fda3b37a6d3b1a83c9869ab2151b957` and `a5f7beb41c6e13b1fd495728a95b4a68270eb616e41728bc6598276f84e205ad`. The two installed candidate binaries matched at `104365a6ede4c0d71b3809ff13bdd76cd0061a4e52fc8423f9b6206b926e2fbc`. The five CPU decision tests passed.
