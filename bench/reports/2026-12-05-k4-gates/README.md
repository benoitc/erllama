# K4 gate/up state and quality gates on two GB10s, partial

The full K4 arm passed its shape, smoke, cache and fixed-history gates. Its quality run scored the 48 short documents and stopped before the 8 long ones when a network interruption between the hosts hung the harness. On the 48 documents K4 matches Q4_K on loss and next-token accuracy, but it picks a different greedy token at 7.3% of positions, which fails the agreement screen as written. Forced accept and reject, cancellation, checkpoint resume, the long documents and the second timed comparison did not run on K4. [Phase times](phases.txt) · [Partial comparison script](partial_quality.py)

## What ran

| Gate | Q4_K control | K4 gate/up, 42 layers |
|---|---|---|
| Shapes at 1, 4 and 8 rows | pass | pass |
| Four-user HTTP smoke | pass | pass |
| Two-turn HTTP with checkpoint restore | pass | pass |
| Fixed history, 1,000 decisions and 8 state digests, run twice | agree | agree |
| Quality set, 56 documents | 56 scored | 48 scored, long documents missing |
| Correctness suite, three cases | 2 pass, 1 fail | not run |
| Timed comparison | not run | not run |

## Quality on the 48 documents both arms scored

| Workload | Positions | NLL, K4 minus Q4_K | 95% interval | Greedy agreement | Top-1 accuracy, Q4_K / K4 |
|---|---:|---:|---|---:|---|
| Chat | 8,380 | -0.0243 | -0.0701 to +0.0216 | 87.9% | 53.50% / 53.51% |
| Code | 20,480 | +0.0009 | -0.0030 to +0.0048 | 95.2% | 80.14% / 80.23% |
| Multilingual | 11,963 | +0.0035 | -0.0045 to +0.0114 | 91.8% | 57.30% / 57.37% |

Overall agreement is 92.7% over 40,823 positions. Of 2,992 disagreements, 1,314 have a lead above 0.5 nat on one side and would need review.

The screen in `checks.py` requires 95% agreement overall, 90% per workload and an interval upper bound of at most 0.02 per workload. K4 misses the first two, and the chat interval by 0.0016. K4 is a separate four-bit quantisation of the same model, not a re-encoding of Q4_K. Loss and accuracy say it is as close to the reference text as Q4_K is. Agreement says the two are not interchangeable token for token. The screen was written for a candidate expected to track Q4_K, so the owner has to decide which criterion applies to K4.

## The correctness failure is on the control arm

`mtp_batch` failed on Q4_K in both windows of the day, in the four-request checkpoint regression. It compares the restored and live greedy continuations only where the top token leads by at least 1 nat, and needs 4 such tokens per request. One request had 3 before the two paths diverged at a token without a clear lead. No token differed where the lead was clear. Earlier runs of the same case resumed after round 6 or 9 and found 5 to 7 clear tokens per request. These runs resumed after round 13. The cause of the later resume round is not known.

## What stopped the window

Around 02:06 UTC the lead host's connections to the second host hung. The second model load of the K4 quality phase timed out, and the window script then waited on a dead connection until the hung process was killed by hand at 02:21. TensorFold was down from 01:16 to 02:21 UTC, about 13 minutes of that on the dead connection. It restarted with its original command and answered a completion. The window script now sets keepalives on its connections so that a dead one fails within a minute.

## Identities

- Runtime, packs and plugin as in the [speed window](../2026-12-05-k4-speed/README.md).
- Archive: `~/erllama-tp/results/k4-serving-dec05-full-b/results.tgz` on both hosts, SHA-256 `a03f4085682c382877eb4653eacc6c8bd4890e30dc58a9dd5bd236c3185255ac`.
- The earlier window of the day, `k4-serving-dec05-full-a`, stopped at the control arm's correctness failure before any K4 gate.
