# Serve GLM-5.3-Flash on two GB10s

Use one DGX Spark per rank and put the HTTP server on rank 0's host. The two
GPUs share the original Q4_K target equally over RoCE. Rank 0 runs the Q8_0
multi-token prediction (MTP) head. Four requests can generate together. Each
can propose one token per round, which the target verifies in the shared batch.

## Set up the ranks

1. Build the same CUDA/NCCL release with support for `group.draft_model` on
   both hosts. Copy the three role configurations from the repository.
   [Release configs and SHA-256 manifest](https://github.com/benoitc/erllama/tree/main/examples/glm-two-gb10)
2. Place both target GGUF shards in `/models/glm` on each host. Put the MTP
   file in that directory on rank 0 as well. The manifest gives the exact
   filenames. In that directory run `sha256sum -c /path/to/SHA256SUMS` on
   rank 0 and `grep 'Flash-Q4_K' /path/to/SHA256SUMS | sha256sum -c -` on
   rank 1. [Pinned model revision](https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF/tree/93ae818df1f051c6ae901ca798baf5e13be654b3)
3. Replace the example hostnames in the configs. Set up the three matching
   `vm.args`, TLS certificates and Erlang cookie as in the rank-group guide.
   In each rank's environment set `NCCL_NET=IB` and
   `NCCL_IB_HCA='=rocep1s0f0'`, substituting the local RDMA device from
   `ibv_devices`. Set `NCCL_DEBUG=INFO` during bring-up and check both logs
   for `Using network IB`. Erlang distribution carries the rank commands.
   NCCL carries the tensor reductions. [Start and check the group](tensor-parallel.md)
4. Start `serve` on host A, then `rank0` on A and `rank1` on B. Both rank
   configs select local GPU 0 and use direct I/O when loading weights.
   Check `/ready` and `/status` on port 8080 for the ready two-rank group
   with four sequence slots. From the repository root on A, check that the
   server actually drafts by sending a greedy request:

   ```sh
   python3 scripts/glm_serving/bench_client.py http://127.0.0.1:8080 glm:latest \
     probe reasoning_effort '{"speculative":{"type":"mtp","n_max":1}}'
   ```

   Expect HTTP 200, visible text, zero reasoning bytes and a positive
   `speculative.rounds`. MTP and thinking mode are request options. The
   server loads the head once. The example uses the regular cache policy.

## Measure the result

From the same checkout run the client with `1` or `4` in place of `probe`.
Both modes use the same four prompts and request 250 output tokens each.
Warm up once per mode, then alternate the two modes for three repeats.
Report aggregate output tokens/s and the median time to first visible text
(`ttft` in seconds). Record cache hits separately. The historical speed
runs used the cold path with caching switched off in the benchmark harness.
For a cold replication use the opt-in `server_bench` case. To check cache
restore on a second turn and cancellation with other requests active, run
`cache_multiturn` and `mtp_scheduler`. These tests start their own rank
processes and need the GPUs free. [Hardware suite setup](https://github.com/benoitc/erllama/blob/main/internals/hardware-suites.md)

| Measured HTTP configuration | One user, tok/s | First text | Four users, total tok/s | First text |
|---|---:|---:|---:|---:|
| erllama, one guess (28 Nov) | 24.9 | 321 ms | 45.9 | 953 ms |
| erllama, one guess and early streaming (29 Nov) | 25.0 | 238 ms | 46.2 | 801 ms |
| TensorFold, deployed DFlash2 (29 Nov) | 41.2 | 133 ms | 74.6 | 338 ms |

The erllama measurements used its HTTP server with the model loaded by the
hardware harness. The serving example enables `early_stream_token => true`
for this GLM group, as in the second row. Set it to `false` in the serving
model entry to compare first-text latency on your hardware.
The example uses the original prompt order. On four users one guess achieved
46.0 tokens/s against 44.0 for two guesses in a separate paired run.
Use one guess as the starting point for this model. A second two-GB10 test
with Qwen1.5-MoE found no throughput gain from the five-row expert kernel
cutoff at one, four or six users. [Qwen benchmark](https://github.com/benoitc/erllama/tree/main/bench/reports/2026-11-29-qwen-moe-dispatch)

To qualify an expert
kernel for wider use, try a second MoE with the same expert weight type on
the same GPU. Keep its weights and prompts fixed. Compare the stock and
candidate kernels at one and four concurrent requests, including greedy
tokens, verify time and end-to-end throughput. A second model can exercise
the expert kernel even if it has no compatible MTP head.
[Baseline measurements](https://github.com/benoitc/erllama/tree/main/bench/reports/2026-11-28-glm-parity-baseline) ·
[Split early streaming](https://github.com/benoitc/erllama/pull/128)
