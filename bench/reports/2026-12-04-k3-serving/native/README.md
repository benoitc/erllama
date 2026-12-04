# Optional K3 CUDA producer for GLM Flash

The library and test executable compiled on GB10 with CUDA 13.0.88. Both hosts have the same binaries and rank-specific test fixtures. The two-layer graph replay matched the independent K3 reference on both hosts at all seven tested batch sizes. [Replay result](../measurements.json) [Build receipt](build.json)

The experimental C interface accepts three device pointers for the input activations, top-eight expert IDs and output. It queues four kernels per tile on the caller's CUDA stream. The device builds a compact expert map, converts the hidden activations to FP16, runs the native gr8 gate/up kernel, and writes the clipped SwiGLU result directly to the provided float32 tensor. It processes a final partial tile as needed and respects the caller’s input, expert-ID and output byte strides. [API and lifetime](erllama_k3.h) · [Implementation](erllama_k3.cu)

Create the context and load immutable per-layer pack prefixes outside CUDA capture. Each pack must contain all 288 routed experts at width K3 and the correct contiguous rank half. The loader checks tensor shapes, individual SHA-256 hashes, padding and table offsets during load. One context owns one preallocated scratch area shared by that stream's layers. A model using concurrent CUDA streams needs independent scratch ownership. Finish all launches and destroy any graphs referencing the weights before destroying the context.

The device counts logical forwards and rows, including replayed CUDA graphs. Read those counters after synchronizing the stream. A skipped ID of −1 returns zero. An out-of-range ID writes NaNs to that routing slot and latches an error in the count query. The code targets SM121a, two equal GB10 ranks, 4,096 hidden values, eight routes, and 1,024 rank-local channels. [gr8 source pin](https://github.com/kindlingai/gr8/tree/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2) · [MIT notice](NOTICE)

Build with the pinned gr8 checkout and an output directory.

```sh
taskset -c 0,1 sh build.sh /path/to/gr8 /tmp/k3-native
```

The staged oracle compares against the archived native contiguous K3 results. It captures graphs with 1, 3, 7, 8, 9, 16 and 19 rows, then replays each after changing the row and routing order. It also checks duplicate and skipped IDs, untouched stride padding and the measured graph-execution counters. Its final input intentionally contains an out-of-range expert. The check expects a poisoned result and an error from the count query. [Oracle source](oracle.cpp) · [Reference output provenance](../../2026-12-03-expert-formats/integration/gpu/README.md)
