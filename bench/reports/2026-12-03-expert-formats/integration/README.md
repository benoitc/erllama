# EXLR8 K3 gate/up with the stock Q4_K down-projection channel order

The K3 gate/up pack can give each GB10 the 1,024 intermediate channels its stock down projection consumes. Put global 128-channel halves 0–7 in rank 0's pack and 8–15 in rank 1's pack. Copy each half's codes, channel scales and block scales together. Neither the trellis codes nor the per-layer signs need recalculation.

The archived Q4_K replay matched rank 0 to the first half and rank 1 to the second at all 16 calls across four layers. The GGUF gate/up tensor has 2,048 output channels per expert. The stock read starts at `(2 * expert + rank) * half_weight` and reads 1,024 consecutive channels. llama.cpp pairs the gate/up output-axis split with an input-axis split for the down projection. [Stock rank receipts](stock/) · [Stock replay reader](../window/q4_stock.cpp) · [Tensor split rules](../../../../apps/erllama/c_src/llama.cpp/src/llama-model.cpp)

## CPU checks

| Layer | Codebook | Routed experts over 4 archived calls | Published unit hashes checked, both ranks | Global SwiGLU lanes differing, contiguous | Differing if the striped lanes feed stock down in place |
| --- | --- | ---: | ---: | ---: | ---: |
| 18 | MCG | 95 | 3,040 | 0 / 2,048 | 1,792 / 2,048 |
| 43 | PMCGX | 102 | 3,264 | 0 / 2,048 | 2,048 / 2,048 |

The reader verified all 6,304 raw units and both scales for each unit through the new on-disk rank tables. For a numerical check it used the first token's first expert at call 141 (expert 220) and call 166 (expert 96). It reconstructed every gate/up weight for those two experts from the new packs and compared each FP32 weight against the pinned source decoder by global half ID. It applied the same archived 4,096-value rank-0 activation to both simulated ranks and computed clipped SwiGLU on CPU. Joining rank 0's lanes followed by rank 1's lanes reproduced the original global values exactly for both experts. The last column uses the same values and the original striped ownership as a negative control. [Per-rank hashes and results](results.json) · [Pack receipts](receipts/)

These checks establish channel compatibility on TP=2 with an even split. Native CUDA rounding, the stock Q4_K down multiply on K3 activations, routing weights, the all-reduce and downstream model quality still require live validation. Full model packs for other shapes or split ratios must derive ownership from the actual backend split.

## Resident weight estimate per GB10

| Routed gate/up storage | GiB per rank |
| --- | ---: |
| Original Q4_K pair | 53.16 |
| Replacement K3 pair with side tensors and pack alignment | 35.52 |
| Both resident for fallback | 88.68 |

The estimate covers 42 MoE layers, 288 experts per layer, hidden size 4,096, and 1,024 local intermediate channels. A Q4_K block holds 256 values in 144 bytes. K3 stores 196,608 bytes per 128-channel projection unit plus its scales. Including the signs, table, zeroed unused side-vector lane and 4 KiB alignment gives 908,066,816 bytes per layer per rank. Replacing the complete Q4_K gate/up allocation frees about 17.64 GiB per rank. Adding K3 while retaining Q4_K costs another 35.52 GiB. Down weights, shared experts, KV, workspace, draft head and file-backed OS caches are outside these estimates.

For a live integration, have the loader select the correct rank pack and avoid allocating the original routed gate/up weights when all required batch shapes can use K3. At an eight-row-only prototype stage, keep a fallback and budget its storage explicitly. The native operation must return clipped SwiGLU in the stock `[token, routing slot, local channel]` order, without the EXLR8 down-specific Hadamard, then pass that tensor to the existing down multiply and its usual routing and reductions. Validate the GPU output in contiguous order before collecting mixed-model quality or timing. Measure prefill, ordinary single-row decode and batched verify separately when selecting a fallback.

## Reproduce

The test reads the archived source index and range cache prepared by the [pack builder](../packs/README.md). It writes two independent local pack pairs. Python needs NumPy, xxhash and CPU PyTorch. The frozen model, gr8 and quantizer revisions are recorded in the results. Run in this directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 contiguous.py "$gr8" "$quantizer" "$unit_cache/experts" "$replay_packs" \
    "$archived_inputs" stock "$separate_contiguous_packs" results.json
```
