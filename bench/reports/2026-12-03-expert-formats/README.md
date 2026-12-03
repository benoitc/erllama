# Expert formats on the two GB10s

**All three EXLR8 widths cleared the 3 ms kernel-replay threshold on both GB10s.** K3 saved a projected 15.95–18.39 ms per verifier round. K4, the higher-precision option, saved 12.99–15.72 ms. K2 saved 29.40–31.50 ms. Every width beat Q4_K on every sampled input on both ranks. Keep Q4_K for serving until a mixed checkpoint qualifies through the normal server. The latest four-user serving results are 48.44 tok/s for Q4_K and 42.23 for NVFP4 in the same reservation, with 60.81 for TensorFold MTP in an earlier reservation. [Matched HTTP comparison](https://github.com/erllama/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md)

## Eight-row gate/up on archived inputs

| Expert gate/up | Rank 0, µs/layer | Rank 1, µs/layer | Projected saving over 42 layers, rank 0 / rank 1 |
| --- | ---: | ---: | ---: |
| Stock Q4_K | 1,167.82 | 1,119.10 | Reference |
| EXLR8 K4 | 793.46 | 809.82 | 15.72 / 12.99 ms |
| EXLR8 K3 | 729.99 | 739.35 | 18.39 / 15.95 ms |
| EXLR8 K2 | 417.73 | 419.13 | 31.50 / 29.40 ms |

Each entry averages the median of 12 CUDA-event samples at each of 16 real inputs across four routed layers. Projection multiplies the paired average saving by 42. The archived inputs preserve the eight token rows and their original expert selections. Stock consumes the Q8-packed activation. EXLR8 receives its FP32 reconstruction, and its time includes casting, reading the trellis weights, gate/up arithmetic and the output transform. Routing, the subsequent down projection, loading weights, communication and HTTP are outside the timed interval. The projection is a reason to run an end-to-end trial. [Per-rank CSVs, fingerprints and decision](evidence/) · [Timing protocol](window/README.md)

Stock reproduced the previous Q4_K output fingerprints on both ranks. For each EXLR8 width, two native dispatches agreed on 1,048,576 FP32 outputs per rank, **6,291,456 values** across all widths and ranks. The timed process checked the values again after its last repetition. The independent CPU reference also checked 2,304 activated values across MCG and PMCGX. Its worst block relative L2 was 0.083%. This validates packed channels and arithmetic at this operation. Model quality still requires fixed-history and task evaluation. [Native reference](native/README.md) · [Independent check](oracle/README.md)

## Format decisions

| Format | Evidence for this workload | Disposition |
| --- | --- | --- |
| EXLR8 | The pinned GLM-5.3-Flash checkpoint includes rank slices for TP=2. gr8 documents a two-Spark Flash recipe. We validated both codebooks, all three widths and the two owners of real gate/up units. The gr8 engine is MIT, the format reference offers MIT or Apache-2.0, and the Flash weight card declares MIT. | K3 proceeds to integration. K4 is the first alternative to test if K3 loses quality. K2 remains the fastest measured width. [Weights](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/dd31288aa3a2a29456d682e4b135548b596c70f7) · [Flash recipe](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/docs/FLASH.md) · [Engine license](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/LICENSE) |
| EXL3 | Both deployed copies of Mia’s 4-bit MCG Flash checkpoint are revision 76c0b517. The same eight sampled projection units reproduced identical FP32 outputs on the common inputs. At 4 bits the raw tile count matches K4. Scale handling, codebook rounding and rank ownership differ. | Use the deployed pack as the format control. A fast TensorFold HTTP result by itself cannot establish a gain from an erllama loader. [Weights and licenses](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold/tree/76c0b5173166d2795dd48860f45d8224817f894c) · [Control measurements](control/README.md) |
| GLQ | Its published build targets x86-64. The pinned project documents fused CUDA and CPU MoE paths. The advertised model list and an HF search for Flash models tagged GLQ yielded no matching artifact. The implementation is GPL-3.0. | No matched arm prepared. An external benchmark needs a Flash quant and an ARM64 SM121 build. Any proposal to distribute a port must address its licensing separately. [Upstream](https://github.com/cnygaard/glq/tree/e69b527b1fd8ed386adb62b049e8ffd26b5afd28) · [License](https://github.com/cnygaard/glq/blob/e69b527b1fd8ed386adb62b049e8ffd26b5afd28/LICENSE) |

The two-box gr8 recipe uses different batching, KV and drafting settings from erllama’s four-user, one-guess workload. No upstream tok/s was substituted into the serving standings.

## What was verified

Each host furnished 16 eight-row captures across four layers. The original route, packed-activation and rank-specific reference-output fingerprints passed. Reconstructing the Q8 blocks gave the same 8 × 4096 floats on both ranks. We preserved the original token and top-eight routing order. A pre-quantization source capture would additionally be needed to reproduce a new format’s *live* activation precision. The fixtures suffice for a controlled offline comparison. [Unpacker, checks and manifests](inputs/README.md)

We range-read the published gate and up units at layers 4 and 43 for experts actually selected in calls 127 and 166. Each sample has 128 output channels and 4,096 inputs. The complete index files passed their published SHA-256 checks and each unit passed the reference loader’s code-and-scales checksum. The Rust gr8 decoder and PyTorch reference matched all **12,582,912 decoded tile values byte for byte** across 24 units, covering MCG and PMCGX. After rotation and scaling, the harness recorded the reference weights and the projection on every selected archived row. The same-format tile comparison tests a different property from cross-format quality. These samples cover two experts. [Fingerprints](exlr8-reference.json) · [Reference code](https://github.com/kindlingai/exlr8/tree/4376bd61769ec81e21a630d91e00d673af5bb6ee)

The archived routes selected 45.4375 distinct experts per sampled layer on average. Counting one read of gate and up weights per distinct expert at the 4096 × 1024 rank shape gives the following projected traffic. Q4_K includes its block scales. The trellis column counts code bytes and excludes side vectors, indices, rotations, padding and repeated reads. These are decimal MB and do not measure DRAM traffic. [Calculation inputs](inputs/rank0.json) · [Measurements](measurements.json)

| Format | Packed MB per rank and sampled layer |
| --- | ---: |
| Q4_K | 214.4 |
| EXLR8 K2 | 95.3 |
| EXLR8 K3 | 142.9 |
| EXLR8 K4 / EXL3 4-bit | 190.6 |

## Reproduce the CPU reference

Check out kindlingai/exlr8 at 4376bd61769ec81e21a630d91e00d673af5bb6ee and kindlingai/gr8 at ccce11ed1de7c58e2bf24b2fe61994d6a58219b2. Use Python with CPU PyTorch, NumPy, xxhash and pytest, plus Cargo and curl. Export the archived matrices first using the unpacker. Run these commands in the report directory. The cache directory holds sparse partial model files and should be dedicated to this probe.

```sh
bash build_reference.sh /path/to/gr8 /tmp/gr8-decoder
python exlr8_reference.py /path/to/exlr8 /tmp/exlr8-reference-cache \
  /tmp/gr8-decoder/target/release/decode_tiles /tmp/erllama-replay-inputs
```

## Integration and qualification

The input adapter uses Flash geometry, 4,096 hidden values and 288 routed experts. The two hosts verified 24 packed files covering all routed experts in the captures. The independent reader checked 45,120 packed units and scales against the pinned source indexes. The samples span two codebooks. [Pack manifests and builder](packs/README.md)

Before feeding these activations to erllama's existing Q4_K down projection, its 1,024 rank-local channels must be in the order expected by the target. Stock uses contiguous halves. The default EXLR8 pack stripes 128-channel blocks across the hosts. A K3 pack built in contiguous order reproduced all 2,048 global activation values in each of two CPU fixtures. We then fed the K3 activations to the actual CUDA Q4_K indexed down multiply on each GB10 at layers 18 and 43. All 1,048,576 down-projection outputs were byte-identical to an independently reordered control. Sending the striped channels in their original order changed every output. This covers the operator connection on captured routes. [GPU handoff results](integration/gpu/) Keeping both complete gate/up formats resident would add about 35.52 GiB per rank. An actual weight replacement would free about 17.64 GiB per rank. A serving implementation must support its prefill and ordinary decode shapes as well as eight-row verification. [Channel order and memory proof](integration/README.md)

The next serving decision uses the original four prompts, one warm-up and three cold-cache HTTP repeats per arm, four users and one MTP guess. Use normal model activations and the same dense tensors, down weights and draft head in both arms. Qualification needs the frozen NLL, greedy agreement with margin review, accuracy screen and downstream task scores. The project includes the first three fixtures. The earlier score file records that the separate downstream task cases, scorer and tolerances were unavailable. There is no model-level EXLR8 score or serving-rate measurement in this report. The EXL3 loader spike and wider drafting remain conditional. [Frozen rules](https://github.com/erllama/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md)

## Archive and service

Both ranks ran the replay while TensorFold stayed deployed with DFlash2, four streams and a 12 GiB prompt cache. From 21:26:00 to 21:39:57 UTC, the controller observed traffic counters and memory around every native invocation. It recorded zero discarded attempts on either rank. The unchanged deployment returned “Mars” after the run. Both hosts and the controller verified all 935 files in the native evidence archive at `~/erllama-tp/results/exlr8-window-dec03-resident/evidence.tgz`, SHA-256 `afa6160cc1618125951f5b719590ccdf72525116fb3c87664c601ed6cf6eff0e`. [Result summary](evidence/native-results.json)
