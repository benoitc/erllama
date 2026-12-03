# Warm prompt retries on MLX, Apple M4 Pro

Six warm retries returned first visible text in **249 ms median**, compared with **866 ms** on six cold requests. All 12 requests produced 128 output tokens with thinking off. Both passes reused 55, 54 and 53 tokens for the three prompts, each time leaving a one-token suffix. Every measured retry was a partial hit in RAM. [Raw request records](requests.json) · [Per-request timings](measurements.json)

| Before first visible text on retry | Median | Range over six retries |
| --- | ---: | ---: |
| Read binary from RAM tier | 0.008 ms | 0.006–0.008 ms |
| Write 157.4 MB checkpoint to worker's scratch file | 67.0 ms | 43.0–119.4 ms |
| MLX load, validate and materialize tensors | 9.1 ms | 6.1–22.6 ms |
| Advance the restored pending token during suffix prefill | 78.9 ms | 75.9–86.4 ms |
| Compute and select first output token | 75.4 ms | 73.7–85.2 ms |
| Remainder through first visible HTTP text | 10.3 ms | 7.8–14.1 ms |
| **First visible HTTP text** | **249.0 ms** | **214.8–309.0 ms** |

Each row is a separate median. The spans add to the total per request. File staging and the extra model forward before the first decode are the two costs to target. A faster search for the cached prefix would leave those costs intact. A low-risk first experiment is to reuse an immutable worker-local checkpoint file across hits, keyed to the existing checkpoint and with a bounded lifetime. Test cancellation, eviction, replacement and worker restart before enabling it.

The November numbers were 186 ms for erllama and 113 ms for TensorFold. This instrumented run measured erllama only, on a later build. Its 249 ms median describes today's erllama path. It cannot attribute the historical 73 ms difference to a single stage or measure TensorFold's current latency. The server registered a system-memory high-watermark alarm during the run, and the staging time varied by 76 ms across requests.

## What the timers cover

The client measures from submission to the first non-empty visible content delta. The timers below cover successive parts of that interval for an immediate retry.

- **RAM read** retrieves the checkpoint binary from erllama's RAM tier.
- **File staging** writes the binary to the MLX worker's scratch safetensors file. A RAM cache hit still uses this file to pass MLX tensors between the BEAM and the worker.
- **MLX restore** loads and checks the tensors, constructs per-layer state and synchronously evaluates it.
- **Suffix prefill** advances from the restored state with the one uncached prompt token. The checkpoint retains one pending token. The worker evaluates that pending token and leaves the suffix token pending.
- **First decode** evaluates the suffix token and reads back the greedy token ID. It includes the synchronous model forward and argmax.
- **Remainder** is each request's observed first-text latency minus those five spans. It includes admission, rendering/tokenization, frame handling and HTTP delivery. Each duration comes from a monotonic timer local to its process.

The server's finish counter supplies the number of tokens reused. The HTTP usage object in this build omits that number. The harness requires a complete stream with all 128 output tokens and no reasoning, and asserts nonzero reuse and a single observation per timed stage on each retry.

## Reproduce

Use the single-client setup and checkpoint from the [November MLX serving comparison](../2026-11-26-mlx-http/README.md). The measured erllama checkout was `a8ad7a0920b8075c77dba1e4ecfcddd91244464f`, the MLX version was 0.32.5 and MLX-LM was 0.32.2. The Qwen3.8-27B checkpoint was pinned to `22d8d538154e0e5b6f8dcb1fcc74a60a0798104c`. Build the checkout's test profile first. The harness copies two BEAM modules and the Python worker to its output directory and inserts timing probes there. It caps the VM at two schedulers and native CPU math libraries at two threads. The output path must be new.

```sh
python3 profile.py --repo /path/to/erllama --output /tmp/erllama-retry-timing \
  --python /path/to/mlx-env/bin/python --model /path/to/qwen-27b \
  --otp /path/to/otp-28.3.1/bin
python3 summarize.py /tmp/erllama-retry-timing/requests.json
```

The two passes start fresh servers with a 1 GiB RAM cache, one slot, a 2,048-token context and the same short warm-up. Each of the three November prompts runs cold and again 0.5 seconds after the first response. The second pass reverses prompt order. The model stays loaded within a pass.

The EXL4 project documents Apple Silicon quantized kernels and a Qwen3-4B loader example. It provides no measured checkpoint-restore result for the Qwen3.8-27B workload here. This profile uses the shipped affine-4bit MLX weights. [EXL4 project](https://github.com/Infatoshi/exllama-ish)
