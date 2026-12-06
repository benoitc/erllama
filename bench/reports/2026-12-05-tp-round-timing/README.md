# Where a split GLM forward's time goes across the two GB10s

Rank 1 receives each decode command about 1.25 ms after rank 0 sends it, at one user and at four, and rank 0 waits for it in its first reduction. That is 1.0% of a four-user forward and 2.4% of a one-user forward. Rank 1 starts decoding 7 µs after the command reaches its NIF, so the whole lag is in the Erlang path between the ranks. Summing the logits in place in page-locked memory saves 0.06 to 0.33 ms a forward and does not change throughput. The GPU wait is 96% of the forward. [Medians and spreads](summary.json) · [Text summary](summary.txt) · [Phase times](phases.txt)

| | Four users, staged | Four users, in place | One user, staged | One user, in place |
|---|---:|---:|---:|---:|
| Tokens/s, median of 4 legs | 48.52 | 48.54 | 26.81 | 26.80 |
| Forward, rank 0 | 116.96 ms | 116.68 ms | 53.32 ms | 53.30 ms |
| GPU wait, rank 0 | 112.51 ms | 112.56 ms | 51.06 ms | 51.12 ms |
| Rank 1 command lag, median | 1.22 ms | 1.24 ms | 1.27 ms | 1.27 ms |
| Rank 1 command lag, 10th to 90th percentile | 0.68 to 1.46 ms | 0.76 to 1.47 ms | 1.03 to 1.45 ms | 1.04 to 1.45 ms |
| Logits sum per forward | 0.99 ms | 0.66 ms | 0.43 ms | 0.37 ms |

Medians are over the forwards of the usual size: eight rows at four users (560 and 555 forwards), two rows at one user (2,296 each). Every leg is within 1.6% of its median.

## How the lag is measured

Both ranks finish a forward on the same final reduction of the logits, so rank 0's span from sending the command to the end of the forward, minus rank 1's span from receiving it, is how late rank 1 received it. This needs no clock between the hosts. On the hosts' realtime clocks, with their offset measured over Erlang distribution before and after the legs, the lag reads 1.32 to 1.37 ms and the two ranks end their forwards within 0.06 to 0.14 ms. The hosts' clocks drifted apart by 2.4 ms during the eight minutes of legs, so the offset is interpolated. A first reading with the offset measured once gave 1.7 to 3.0 ms; that reading was wrong.

## What it means for the next step

- The lag is spent between rank 0's send and rank 1's NIF: the forwarding process, Erlang distribution, the follower process's mailbox and the dirty scheduler. A direct path could save up to about 1.2 ms a forward: about 1% of throughput at four users and 2.3% at one user.
- The logits round trip through the GPU was worth 0.1 to 0.3 ms. In-place sums stay off by default.
- Outside the GPU, rank 0 queues the graph in 1.7 ms (two rows) or 3.0 ms (eight rows), before the GPU wait.

## Protocol

Commit `9e1c7ba` (branch `perf/tp-round-timing`), built with CUDA and NCCL on both hosts. GLM-5.3-Flash Q4_K split over both GB10s with NCCL over RoCE, its Q8_0 MTP head on rank 0, one guess, a 4,096-token context, four slots, unified KV and two rollback snapshots. The client and prompts are those of the GLM parity runs: greedy, thinking off, 250 tokens, streamed, no cache hit. A one-user leg sends the four prompts one after another and a four-user leg sends them at once. One warm-up leg, then four pairs of legs per stream count, each pair one staged and one in-place leg. Every request returned 250 tokens of visible text and no reasoning, and both ranks recorded the same forwards with the same rows and reductions.

The NCCL suite passed all ten cases in the same window, including identical greedy tokens with staged and in-place sums.

## Identities

- Weights: `~/erllama-tp/models/glm53-flash-q4k`, the files listed in its `sha256.txt` on both hosts.
- Archive: `~/erllama-tp/results/tp-timing-dec05-e/results.tgz` on both hosts, SHA-256 `9804e15d414b59e84fcd3c399e4ce8abf45ede27c01dfeabbad56fe7380ab756`.
- Window: 20:03:56 to 20:16:02 UTC on 5 December 2026. TensorFold restarted with its original command and answered a completion. Both hosts ended with no benchmark process and a free reservation lock.
- Three earlier starts of the same window failed before any leg: rank 0 could not ssh to its own host, then twice the first connection to a fresh node on gx10-fa8e stalled. TensorFold was restored after each.
- `summary.py` was extended after the window with the clock-free lag, the interpolated clock offset and the GPU wait. The archive holds the version that ran.

## Reproduce

Follow the [window harness](window/README.md), then:

```sh
python3 window/summary.py /path/to/result/glm --json > summary.json
```
