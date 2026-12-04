# K4 pack verification with hardware SHA-256 on two GB10s

The plugin rebuilt with ARM SHA-256 instructions gives the same integrity verdict as the original on both ranks and both pilot layers. Checking one 1.21 GB pack takes 0.84 s instead of about 6 s. Both measurements are CPU only, on one core, with TensorFold serving. The effect on first visible text through HTTP is still unmeasured.

| Implementation | Layer 18, s per pack | Layer 43, s per pack |
|---|---:|---:|
| Original plugin, scalar SHA-256 | 5.95 to 6.67 | 5.99 to 6.78 |
| Rebuilt plugin, hardware SHA-256 | 0.84 | 0.85 to 1.81 |

Each range covers five passes on each of the two ranks. The layer 43 passes on rank 0 include disk reads that were not yet cached. One tensor holds 99.8% of each pack, so more hash workers cannot shorten the check; `hash_threads` stays at 1.

## What was checked

Every pass streams the canonical pack through the pinned loader's own checker. The pack files are opened read-only. Corruption, truncation and padding are applied to the bytes in flight.

| Case | Expected verdict | Both implementations, both ranks, both layers |
|---|---|---|
| Intact pack | complete, 0 hash mismatches, 0 nonzero padding bytes | as expected |
| One bit flipped in each tensor and one in the trailing padding | 5 mismatches, every tensor named, 1 nonzero padding byte | as expected |
| Input cut in the middle of the last tensor | not complete | as expected |
| One 4,096-byte page of zero padding inserted before the second tensor | complete, 0 mismatches, 0 nonzero | as expected |
| Same padded stream with one padding bit set | complete, 0 mismatches, 1 nonzero | as expected |

The real packs have no gap between tensors and 2,512 bytes of trailing padding. The first fixture required an internal gap and stopped before testing anything; this one tests real contiguous packs and exercises internal padding with a synthetic layout that reuses the real tensors and their manifest digests. The script fails if any verdict column differs between the two implementations. [Rank 0 results](rank0.csv) · [Rank 1 results](rank1.csv) · [Verifier](verify.cpp) · [Runner](verify.sh)

## Reproduce

On each host, with the pinned gr8 loader sources and both plugin builds staged:

```sh
cd ~/erllama-tp/k4-cold-dec04/fast
VERIFY_CPU=6 bash verify.sh 0        # rank 1 on the second host
```

Set `GR8_SOURCE` when the loader sources are not under the default path. The rebuilt plugin comes from `../2026-12-04-k3-serving/native/build.sh` with `ERLLAMA_GB10_PACK_SHA2=1`, which compiles only the pack loader with ARM crypto support. Its SHA-256 is `0a71c44d1a588dd0d3992a9ffc1d8352cdebfc453d3b11e4a32970a3e612b23b` on both hosts; the original is `be4d856dbf3e7526bd55a7fb4e6f18c15fc40ea28b054d4a63c0d80e48da6cd5`.

## Serving use

Both hosts hold the rebuilt plugin and the unchanged oracle binary in `~/erllama-tp/k4-serving-20261204/native-sha2/`. The original `native/` directory is untouched. The window harness selects the directory with `K3_NATIVE=native-sha2` and checks its digests against `k4-expected-sha2.json`. The in-window oracle run still has to reproduce the K4 reference outputs with this binary before any HTTP request.

At about 4 s a layer for read, check, allocation and upload, the first forward of a 42-layer K4 model is projected at about 3 minutes. The harness times that first request alone and keeps it out of the measured legs. Loading packs when the model loads, instead of inside the first forward, is still required before K4 can be served.
