# Native Flash routed gate/up replay

The executable runs eight archived activation rows and their eight routed expert IDs per row using one TP=2 rank’s Flash weights. Each row has 4,096 hidden values. It writes 65,536 float32 values in `[token, original top-k index, rank-local channel]` order. Each 128-channel slice uses the corresponding global half in the pack table. Flash clips gate to at most 10 and up to [−10, 10] before SiLU. The observed value is the engine’s rounded half-precision SwiGLU widened to float32. Routing weights first enter after this boundary. [Pack manifests](../packs/) · [CUDA source](replay.cu)

The reference uses gr8’s combined FC1 launch with the shared expert disabled by its empty table entry. The GPU then runs the upstream FC2 prologue through its partial sums, inverse Hadamard, output scales and activation. A separate observer writes those activation values. The candidate uses the routed-only FC1 launch and a separate one-warp-per-route implementation of that prologue. Both launch paths share gr8’s native trellis decoding and first-projection arithmetic. A CPU check of selected expert outputs against independently decoded weights tests that shared arithmetic and the coordinate mapping. [Reference extraction](build.py) · [CPU reference](../exlr8-reference.json)

## Build

Compile on a GB10 host with the CUDA 13 toolkit, using a checkout of gr8 at the recorded commit. This step uses two CPU cores and does not open a CUDA context. Both hosts have the same executable SHA-256. [Build receipt](build.json)

```sh
taskset -c 0,1 python3 -I build.py /path/to/gr8 /tmp/exlr8_replay
```

## Run one archived call

The pack prefix names two files ending in `.manifest.json` and `.pack`. The archive-input prefix names the reconstructed `.f32le` matrix and `.routes.i32le` expert IDs. These are Q8-dequantized rows. A live before-quantization capture would answer a different precision question. [Input provenance](../inputs/README.md)

```sh
/tmp/exlr8_replay --pack "$pack" --layer 4 --archive-input "$input" \
    --reference --dump reference.f32le
/tmp/exlr8_replay --pack "$pack" --layer 4 --archive-input "$input" \
    --expect reference.f32le --dump candidate.f32le
/tmp/exlr8_replay --pack "$pack" --layer 4 --archive-input "$input" \
    --expect reference.f32le --bench 12 --dump post-timing.f32le
```

The controller checks reference and candidate fingerprints for every call and rank before timing. A timed process also checks every value before its first timed iteration and after the last. Output lines use `timing_us,iteration,microseconds` with iterations starting at one. CUDA events cover the float-to-half input conversion, the routed gate/up projections with their input transforms, and the output transform and activation. Pack loading, host transfers and fingerprint comparisons are outside the timed interval. The stock Q4_K replay starts with its native packed Q8 input. Treat these numbers as warm standalone kernel costs on the fixed inputs. A normal HTTP run is needed to establish a serving gain.
