# K3 serving pack checkpoint

Four of the target's 42 routed layers are staged on both GB10s. Layers 3, 4, 18 and 43 contain K3 gate and up weights for all 288 routed experts. The two-layer pilot covers both Flash codebooks. Preparation paused at a verified layer boundary for the offline Q4_K gate. Both hosts have zero converter or transfer workers. The other 38 layers remain outstanding.

| Group | Common identity on both ranks |
| --- | --- |
| Pilot, layers 18 and 43 | `9287fb35810241120b7e1e17d65cbacb374b646f52b3f4b51f20f744e95f5a71` |
| Staged, layers 3, 4, 18 and 43 | `74c2c96d8d30018f87f693123d5a2a2502dbed28097226c445b5393cea10b4ce` |

Both hosts use `ERLLAMA_K3_ROOT=$HOME/erllama-tp/k3-serving-20261204/packs`. Each `lNNN/k3/` contains its local `rankR.pack`, `rankR.manifest.json`, the common `receipt.json`, the release index, a table of 9,216 SHA-256 unit hashes, and a rank-specific checksum manifest. Each unit contains one half of one projection, covering 128 intermediate channels. The native table gives channels 0–1023 to rank 0 and 1024–2047 to rank 1, as required by the existing Q4_K down projection. The common receipt records both pack and manifest digests, the pinned source/revision, and every expert's owner map. The group ID hashes the numeric-layer-sorted ASCII lines `lNNN/k3 SHA256(receipt.json)\n`. The two sides independently produced the same IDs and verified every local staged file. [Host checks and transfer receipts](staging.json) · [Contiguous ownership proof](../../2026-12-03-expert-formats/integration/README.md)

## Transfer and disk

| Layer | Fetch host | Routed data | Fetch rate | Pack and validate | Copy and publish both ranks |
| --- | --- | ---: | ---: | ---: | ---: |
| 18 | fa8e | 1.812 GB | 98.0 MB/s | 7.2 s | 6.0 s |
| 43 | e25e | 1.812 GB | 96.8 MB/s | 7.1 s | 5.8 s |
| 3 | fa8e | 1.812 GB | 59.4 MB/s | 6.6 s | 5.9 s |
| 4 | e25e | 1.812 GB | 57.4 MB/s | 6.9 s | 5.7 s |

Each host handled half the source layers. The packer downloads the pinned layer index, the 64 KiB width header, and the two routed K3 projection ranges. It checks the source unit xxHash64 including its two scale vectors, then an independent reader traverses each generated native table to verify all units again. Each host owns just one final rank pack per layer. Transfer workers use 32 MiB requests, up to four concurrent ranges, two CPU cores per host and one BLAS thread. A downloaded chunk can be reused after interruption when its SHA-256 verifies. Temporary layer files are removed once both rank packs pass their checks. Partial layer 5 on fa8e and layer 6 on e25e remain resumable.

At pause each host held 3.69 GB of packs and metadata. Scratch held 0.65 GB on fa8e and 0.72 GB on e25e. Free disk was 228.5 and 257.3 GB respectively.

## Full target and fallback

The complete target needs all routed layers 3 through 44. Layer 45 belongs to the draft head. The existing Q4_K checkpoint supplies down, dense, shared and other tensors. Each full K3 layer costs 908,066,816 bytes per rank. Across 42 layers this is 35.52 GiB. Replacing the 53.16 GiB of resident Q4_K routed gate/up would save 17.64 GiB per rank. Retaining both sets would use 88.68 GiB per rank for those projections alone. The extra 35.52 GiB exceeds the previously measured 22/32 GB of headroom under the Q4_K serving recipe. These are storage projections; a full mixed-format model has no measured peak allocation here.

For full integration, skip Q4_K routed gate/up allocation at model load on both ranks and use a K3 operation for every supported shape. An eight-row-only kernel needs a shape-general implementation or a measured fallback for prefill, ordinary decode and short batches. One prototype option would stage a bounded pool of Q4_K shards from the existing files, evict each only after its GPU event completes, and report transfer time and fallback counts per shape. A partial-layer smoke or a shape-specific fallback cannot establish a full-K3 serving result. The full identity and every layer must validate before qualifying such an arm.

## Reproduce

[fetch.py](fetch.py) and [build.py](build.py) use Python 3.12 with NumPy 2.3.5 and xxhash 3.6.0. Copy the files, [prepare.py](../../2026-12-03-expert-formats/packs/prepare.py), and the upstream `tools/convert/pack.py` from gr8 revision `ccce11ed1de7c58e2bf24b2fe61994d6a58219b2` into `~/erllama-tp/k3-serving-20261204/`, preserving the upstream file's relative path. The model revision is `dd31288aa3a2a29456d682e4b135548b596c70f7`. All 36,864 staged units passed the source checksum. [Pinned model](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/dd31288aa3a2a29456d682e4b135548b596c70f7) · [Pinned writer](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/tools/convert/pack.py)

On each host, the pilot-only command is `.venv/bin/python build.py R --pilot` with rank 0 on fa8e and 1 on e25e. Omitting `--pilot` resumes the assigned layers and prefetches at most one more layer. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and launch under `taskset -c 0,1 nice -n 10 ionice -c2 -n7`. The program publishes a peer pack over direct SSH before replacing the local pack directory. To check a group and write its identity, run `python3 identity.py packs pilot R --verify-files`, using `staged` or `full` for the other groups. Compare both hosts’ identities. [Identity verifier](identity.py)
