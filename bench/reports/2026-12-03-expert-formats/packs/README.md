# Routed Flash gate/up packs for native replay

The two ranks have all K2, K3 and K4 weights used by the 16 archived eight-row inputs. The 24 packs occupy 8,892,014,592 bytes in total, or 4,446,007,296 bytes per host. A CPU reader walked the on-disk rank table and verified all 45,120 gate/up units against the release checksums. Each unit contains one projection for 128 global intermediate channels. The width file, per-channel scales and per-block scales are covered by the unit checksum.

| GLM layer | Codebook | Captured calls | Unique routed experts |
| --- | --- | --- | ---: |
| 4 | MCG | 127, 379, 799, 1345 | 159 |
| 18 | MCG | 141, 393, 813, 1359 | 95 |
| 31 | MCG | 154, 406, 826, 1372 | 114 |
| 43 | PMCGX | 166, 418, 838, 1384 | 102 |

Each pair uses a uniform bit width. There are 16 halves per expert across the two hosts. Each rank stores its eight halves in ascending global order, with the gate and up codes adjacent for each half. The table leaves unselected experts and the shared-expert row empty. The packs cover the FC1 replay only.

## Sources and evidence

- The checkpoint, including the SHA-256 layer indexes and the individual unit checksums, is pinned at `dd31288aa3a2a29456d682e4b135548b596c70f7`. The Flash pack uses hidden size 4,096 and 288 routed experts. [Published checkpoint](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/dd31288aa3a2a29456d682e4b135548b596c70f7)
- The pack writer and independent rank ownership check use gr8 at `ccce11ed1de7c58e2bf24b2fe61994d6a58219b2`. [Converter source](https://github.com/kindlingai/gr8/tree/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/tools/convert)
- The [per-pair receipts](receipts/) include the input call IDs, expert IDs, global half IDs by rank, model and converter pins, index and width-header SHA-256, pack sizes and both ranks’ file hashes. The [read-back results](readback.json) give the independently checked unit counts. The [host manifest fingerprints](host-manifests.json) cover each rank pack, its manifest and its common receipt. Both hosts passed `sha256sum --check SHA256SUMS` for every pair.
- The smoke pair was layer 18 at K3. It covered all 95 selected experts, 3,040 projection units and 299,560,960 bytes per rank. The remaining 11 pairs used the same procedure. These checks cover the input weights. The GPU replay measures arithmetic and timing separately.

## Reproduce

Use Python 3.11+ with NumPy and xxhash, curl, a checkout of the pinned gr8, and the archived inputs with `out0/` and `out1/` in their original layout. Run from this directory. The CPU work uses one BLAS thread. The four workers request adjacent ranges of selected units and reuse every validated range in the sparse local cache.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 prepare.py "$gr8" "$index_and_unit_cache" "$archived_inputs" "$pack_dir" 18 3
python3 check.py "$gr8" "$index_and_unit_cache" "$archived_inputs" "$pack_dir" \
    --layer 18 --width 3 --output pilot-readback.json
python3 stage.py "$pack_dir" 18 3
```

Repeat preparation and staging for layers 4, 18, 31 and 43 at each of K2, K3 and K4. For a full read-back, omit the `--layer` and `--width` options. Staging writes to `~/erllama-tp/exlr8-replay-v1/packs/lNNN/kK/` on each designated host. Rank 0 lives on `gx10-fa8e.local` and rank 1 on `gx10-e25e.local`. Each directory contains the local `rankN.pack`, `rankN.manifest.json`, `receipt.json` and `SHA256SUMS`.
