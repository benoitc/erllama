# Shortest-first admission on the two-GB10 long-arrival trace

Keep stock scheduling for this fixture. Shortest-first admission projects **2.89 s** median time to first visible text for the two newcomers. The 40% improvement gate requires **2.39 s**. The baseline and the older 25% policy were measured through HTTP. The shortest-first estimates reuse the stock service times. [Repeat data](measurements.json)

| Long-prompt admission case | Median first visible text for newcomers | Change from stock |
| --- | ---: | ---: |
| Stock, measured | 3.988 s | — |
| Reserve 25% decode time, measured | 5.057 s | +26.8% |
| Same row assignments, remove all wait outside four mixed ticks, estimated | 3.765 s | −5.6% |
| Give the shorter prompt all rows first, emit at tick end, estimated | 2.887 s | −27.6% |
| Same shortest-first order, allow fractional-tick emission, estimated | 2.650 s | −33.6% |

Two users were already generating when two more arrived. The traced stock scheduler admitted all 779 and 837 new prompt rows in four ticks. The counts across the two prefills were 512, 512, 512 and 80. Each tick also decoded one token on each existing stream. While both newcomers had more than 256 rows left, reordering them under the existing 256-row slice would still give each 256 rows. In the 25% arm the controller observed the same four mixed ticks plus fourteen reserved decode ticks.

## What the simulation assumes

The archive has per-request HTTP chunk times and a separate untimed scheduler trace. It has no native timestamps on the per-tick operations. Both leaders showed exactly four gaps longer than 500 ms between newcomer submission and first text in all three measured stock repeats and the separate traced run. The replay uses the median across leaders for each gap as a proxy for the corresponding mixed tick. Those four spans account for 3.765 s of the 3.988 s stock wait. Each estimate removes the remaining time. [Replay script](replay.py)

The shortest-first arm allows one request to consume all 512 rows per tick. The first newcomer finishes on tick two, the second on tick four. Tick service costs come from the stock two-prompt mix. The optimistic arm also assumes linear progress inside a tick and allows text to appear as soon as the 779th row finishes. In practice the native call must return before text can be sent. A different native batch can change the underlying kernel times in either direction, so these estimates cannot rule out a faster implementation. This replay supplies no measured decode-round improvement or new correctness result.

The earlier hardware test gives a second reason to keep this off the GPU schedule. Its long fixed-history control matched 971 of 1,000 decisions and zero of eight recurrent digests. Its standing post-first-text wall time per MTP round rose from 132.12 to 134.84 ms. Shortest-first changes batch shapes and would have to pass those controls in its own run. On the standing four short prompts all input fits in the first scheduler tick under both policies. The bottleneck there is the native equal-width split into four forwards. The source archive includes the E1 hardware report at `evidence/report/README.md`, also recorded in local commit `14460cd`.

## Reproduction

The input archive is on both hosts at `~/erllama-tp/results/2026-12-02-lane-prefill/evidence.tar.gz`. The script verifies its SHA-256, reads it in place, checks the recorded schedule, then replays the three measured repeats. It uses one CPU process. Its separate trace control reproduces the same pattern.

```sh
python3 -I replay.py /path/to/evidence.tar.gz > replayed.json
cmp replayed.json measurements.json
```
