# Warm prefix lookup on the M4 Pro

The opt-in radix index helped most when a long incoming prompt missed a cache with many distinct checkpoint lengths. At 128 lengths the median dropped from 418 µs to 0.46 µs. A hit on the longest entry in the same fixture took 29.4 µs with the radix index and 13.0 µs with the default. Keep the default length scan. The new `{cache_prefix_index, radix}` setting is for workloads with frequent misses and many stored lengths. This benchmark measured cache lookup on one CPU caller. The cold-cache GLM throughput benchmark disabled the cache.

| Published checkpoint lengths | Incoming query | Default µs | Radix µs |
| --- | --- | ---: | ---: |
| 4 short benchmark prompts | Last stored prompt plus suffix | 1.14 | 1.07 |
| 4 short benchmark prompts | Unrelated text | 1.58 | 0.40 |
| 32 lengths up to 4 KiB | Unrelated text | 35.62 | 0.44 |
| 32 lengths up to 4 KiB | Longest prompt plus suffix | 3.96 | 7.80 |
| 128 lengths up to 16 KiB | Unrelated text | 417.81 | 0.46 |
| 128 lengths up to 16 KiB | Longest prompt plus suffix | 12.97 | 29.42 |
| 128 lengths up to 16 KiB | Different final byte | 19.28 | 32.72 |

Each lookup used the library entry point `erllama_cache:lookup_longest_text_prefix/2` on OTP 28.3.1 with two schedulers. The four short inputs are the benchmark's raw English prompt bodies. The 4-, 32- and 128-entry ladders use deterministic binary prefixes at 128-byte intervals. Each of 11 paired repeats rebuilt the same metadata, alternated index order, warmed each query, and timed 30 lookups per case. The table shows medians across repeats. Stock and radix returned the same key and matched byte length in all 24 cases, including lookups under a different model fingerprint. Publication and tree construction were outside the timed interval. [Timing samples](measurements.json)

The meta server publishes radix edges only for available checkpoints and removes them on eviction. Direct ETS reads still recompute the full namespaced SHA-256 for a candidate and check row availability. A disk-tier startup rebuilds the index from the rendered bytes in the file. The index retains prompt bytes and copied edge labels in memory. In the 128-entry fixture, the sum of full prompt byte lengths alone is 1,056,768 bytes. A positive-length row from a caller that supplies only the length makes lookup use the existing scan until that row is removed. Reservations, cache file format and publication stay on the existing paths.

From the repository root with OTP 28, generate the test-profile beams then run the benchmark.

```sh
rebar3 as test compile
escript bench/reports/2026-12-03-cache-prefix/prefix_lookup.escript
```

All 165 cache EUnit tests passed with the radix setting enabled. Added regressions cover divergent siblings, a shorter prefix inserted after a longer one, namespaces, legacy length-only rows, checkout, eviction and disk restart.

With radix enabled on TinyLlama, all three real-model cases passed: disk cold-to-warm reuse, RAM cold-to-warm reuse, and longest-prefix resume without a parent key. The checkout uses the existing cache checks before unpacking.

All eight project checks passed on OTP 28.3.1, with 790 EUnit tests, 14 properties and 186 Common Test cases passing. The default CT run skipped 139 optional cases. The three-rank bootstrap case timed out in the first CT run when only two dirty I/O workers were available. The final gate used four dirty I/O workers and two CPU schedulers.
