# First visible text when four GLM requests arrive together

Keep simultaneous admission as the default for this workload. Submitting two
requests first got their first text to the client about 400 ms sooner. The
last two people waited about 325 ms longer, and the group finished at about
the same time. A single median across all four users hides that trade-off.

Four client workers were ready at a common arrival time. In one mode they
all sent immediately. In the other, two sent immediately and two waited
until the client had received visible content for **both** leading requests.
All latency figures below include that wait. Every leg had four overlapping
HTTP streams. The experiment changes admission at the client, so it tests a
policy a gateway can implement today. A scheduler that interleaves GPU work
could behave differently.

| Matched repeat | Mode | First user to see text | Last user to see text | Total output tok/s | Time until all finished |
|---|---|---:|---:|---:|---:|
| 1 | All four | 805 ms | 805 ms | 46.96 | 21.29 s |
| 1 | Two pairs | 442 ms | 1,158 ms | 45.55 | 21.95 s |
| 3 | All four | 806 ms | 807 ms | 45.84 | 21.81 s |
| 3 | Two pairs | 378 ms | 1,119 ms | 46.04 | 21.72 s |
| 4 | All four | 798 ms | 798 ms | 46.30 | 21.60 s |
| 4 | Two pairs | 422 ms | 1,135 ms | 45.24 | 22.11 s |

Repeat 1 used the original CPU affinity on both hosts. Rank 1 was pinned to
four of its 20 logical CPUs during repeat 2. That repeat is preserved in the
CSV and excluded above. Repeats 3 and 4 held the follower on those four CPUs
and rank 0 on its original affinity. Across these two repeats the first pair
saw text at about 400 ms and the second at 1,127 ms. All four saw text at
about 802 ms under simultaneous admission. Mean throughput was 45.64 versus
46.07 tok/s respectively. Two repetitions provide a directional comparison.

## Reproduce

Use two GB10s, NCCL/RoCE, the original GLM-5.3-Flash Q4_K target, its Q8_0
MTP head, four slots, one guess, natural ordering and early streaming.
The experiment reused the hardware harness's early-streaming build
(`7429f63`) and disabled checkpoint saves. Every request returned 250
visible tokens, zero reasoning bytes and a positive number of MTP rounds.
The greedy reply hashes varied between repeats within both modes.
[Model settings](../../../guides/server/glm-two-gb10.md)

Run the client on rank 0's host against the serving HTTP endpoint:

```sh
python3 scripts/glm_serving/bench_admission.py http://127.0.0.1:8080 glm:latest legs.jsonl
```

The client uses one warm-up per mode followed by four matched repeats,
alternates the mode order and rotates which two prompts lead. The output
file must be new. For a fresh run, set CPU limits before model load and
keep them fixed on both hosts for both modes. The per-request table records
submission, first text and finish against the shared clock, as well as token
counts, speculation counters and text hashes. [Per-leg data](legs.csv) ·
[Per-request data](requests.csv)

Both GPUs returned to TensorFold after the window. A real chat completion
returned “Mars”. The runner and original JSONL are on gx10-fa8e in
`~/erllama-tp/results/2026-11-29-glm-pair-admission/`.
