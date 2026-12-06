# Rank timing window

This harness runs the two-host NCCL suite and then serves split GLM-5.3-Flash with its MTP head through erllama_server, reading both ranks' forward timings around every leg. Use it to see where a tensor-parallel forward's time goes across the two GB10s.

## Build

```sh
bash launch.sh build /path/to/erllama/checkout
```

This builds commit `9e1c7ba` in `~/erllama-tp/tp-timing-9e1c7ba` on both hosts with CUDA and NCCL at four jobs, in the background. TensorFold keeps serving during the build. It takes about 30 minutes; `build.log` ends with `rc=0`.

## Prepare

```sh
bash launch.sh prepare <new-id>
```

This copies and compiles the harness on both hosts. It performs no GPU operation. The test helpers are compiled from the build, and `erllama_tp_hosts.erl` here replaces main's copy for the window:

- nodes are named by their RoCE addresses;
- rank nodes run on CPUs 0 to 3 with two schedulers, as in the 30 November parity harness;
- each new node connects to the nodes started before it, because the first connection to a fresh node on gx10-fa8e stalled for 7 seconds and lost the group in two runs.

`bin/ssh` runs rank 0's commands on gx10-fa8e itself, which cannot ssh to itself. `rank-stderr` keeps each rank's native logs in `~/erllama-tp/tp-timing-9e1c7ba/rank-logs`.

## Run

```sh
bash launch.sh run <new-id> nccl glm
```

This is the reservation. It stops TensorFold once, runs the phases in order and restores TensorFold on exit. The window is detached from the launching connection. A failed phase is recorded and fails the window at the end.

| Phase | What it runs |
|---|---|
| `nccl` | `erllama_tp_nccl_SUITE` on TinyLlama, all ten cases |
| `glm` | `tp_timing:run/0` on GLM-5.3-Flash Q4_K with one MTP guess |

The `glm` phase measures the offset between the hosts' realtime clocks over Erlang distribution, then runs one warm-up leg and `TPT_REPEATS` (default 4) pairs of legs at four users, then at one user. Each pair runs one leg with staged logits sums and one with in-place sums. Every request is greedy, thinking off, 250 tokens, streamed, cache off. Before each leg both ranks' timings are cleared; after it they are saved with the HTTP result in `result/glm/s<users>-<mode>-<n>.json`. The clock offset is measured again after the last leg.

## Results

`python3 summary.py result/glm` prints the medians per stream count and logits mode. The window archive is `~/erllama-tp/results/tp-timing-<id>/results.tgz` on both hosts.
