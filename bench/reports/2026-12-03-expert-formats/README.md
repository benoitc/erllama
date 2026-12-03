# Expert formats on the two GB10s

**Shortlist EXLR8 K3 for a Flash gate/up kernel replay.** K4 is the quality-oriented arm, K2 the lower-byte arm, and the deployed EXL3 pack the control. Keep the current Q4_K serving recipe. The matched HTTP result is 48.44 tok/s for Q4_K and 42.23 for NVFP4. TensorFold MTP measured 60.81 tok/s in an earlier window. This screening run measured format compatibility, reference outputs and packed weight bytes. It produced no new serving rate. [Matched run](../2026-12-03-glm-nvfp4/README.md)

## Format decisions

| Format | Evidence for this workload | Disposition |
| --- | --- | --- |
| EXLR8 | The pinned GLM-5.3-Flash checkpoint includes rank slices for TP=2. gr8 documents a two-Spark Flash recipe. We validated both codebooks, all three widths and the two owners of real gate/up units. The gr8 engine is MIT, the format reference offers MIT or Apache-2.0, and the Flash weight card declares MIT. | K3 has a credible reduction in weight reads. Measure the cost of decode, activation transforms and scale reads in the routed kernel before claiming a speedup. [Weights](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/dd31288aa3a2a29456d682e4b135548b596c70f7) · [Flash recipe](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/docs/FLASH.md) · [Engine license](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/LICENSE) |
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

## Next packed window

Both GB10s compiled and linked the pinned gr8 K1 executable for Flash, TP=2. The SM121a device images had identical SHA-256. The upstream standalone test uses randomized inputs and routing. Its example Python pack writer and numerical checker contain full-GLM dimensions (6,144 hidden and 256 experts). The production Flash loader uses 4,096 hidden and 288 routed experts. Running the upstream example unchanged would answer a different question. [Build receipts](build.json) · [Standalone test](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/engine/kernels/tests/k1_v2_test.cu)

Before taking the GPUs, wire the archived rows and routes into the Flash harness and materialize Flash rank packs for **all** selected experts. Check global channel IDs after each format’s shard mapping. Establish native per-format reference output fingerprints for the full gate/up arithmetic. Floating-point GPU reduction order can differ from the CPU projection reference. For a live-precision arm, capture source activations before Q4_K packs them, in the same reservation. Run stock Q4_K, K3 and both width controls against the same rows, separately on each rank. Carry a candidate to serving only after same-format exactness and a repeatable saving of at least 3 ms per round on both ranks. Then run one warm-up and three cold-cache HTTP repeats per arm, four users and one MTP guess, without instrumentation.

The frozen NLL, greedy-agreement, margin and accuracy fixtures are available. The separate downstream task cases, scorer and tolerances referenced by the master plan were absent from the searched evaluation paths and the prior result explicitly records a null. Review those owner-frozen artifacts before scoring a new format. The CPU projection probes provide no model-level task score. The EXL3 loader spike and wider drafting are contingent on the format and verifier results. No GB10 service window was opened for this report. [Frozen rules and prior quality results](../2026-12-03-glm-nvfp4/README.md)
