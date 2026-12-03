# Decoding the archived eight-row inputs

The rank archives contain the **already quantized input** to Q4_K's fused gate/up multiplication. The exporter produces one little-endian float32 matrix of shape [8, 4096] and one little-endian int32 matrix of eight expert IDs per token. These are deterministic inputs for comparing per-format decoders or kernels offline. For a live-precision comparison, capture the same forward's source tensor before the activation quantizer. Rounding each group of 32 values to signed bytes discards its original floating-point values.

## Reproduce

On either corresponding host, point the script at `~/erllama-tp/results/2026-11-30-gate-replay`. Select the expected manifest by rank. The exporter uses Python's standard library and runs on a single CPU core.

```sh
python3 -I unpack.py ~/erllama-tp/results/2026-11-30-gate-replay \
    --expect rank0.json --output-dir /tmp/erllama-replay-inputs
```

The archive holds four verifies at layers 4, 18, 31 and 43. The exported filename stem retains the numbered source call. Each matrix row follows the original token order. Each routing row preserves the top-eight slot order, and contains the zero-based expert IDs. The ordinal alone conveys no association between a verify row and an HTTP request.

Each 562,048-byte capture holds these entries in order.

| Contents | Bytes |
| --- | ---: |
| 64 int32 destination indices | 256 |
| 296 tile descriptors of four int32 values each | 4,736 |
| 32 feature blocks × 64 compact rows × 144 bytes | 294,912 |
| 64 × 1024 float32 fused output values | 262,144 |

The CUDA helper writes `destination = token * 8 + top_k_slot`. Nonempty tile ranges identify the expert for each compact row. Q4_K uses the DS4 layout. Each 128-feature block contains four half-precision scale/sum pairs followed by 128 signed quantized values. Each group of 32 reconstructs as its stored scale times its code. The sums use the original float scale before independent half rounding. [Block definition](../../../../apps/erllama/c_src/llama.cpp/ggml/src/ggml-cuda/mmq.cuh) · [Quantizer](../../../../apps/erllama/c_src/llama.cpp/ggml/src/ggml-cuda/quantize.cu) · [Route mapping](../../../../apps/erllama/c_src/llama.cpp/ggml/src/ggml-cuda/mmid.cu)

## Validation

All **32 captures** passed the source SHA-256 checks for routing, packed input and stock output. Checks cover complete and unique assignment of all 64 slots, eight distinct experts per token, every scale/sum group, and byte-identical block data on all eight routes for each token. A separate NumPy calculation reshaped the block array, broadcast the scales, inverted the destination permutation and reproduced all 32 float files byte for byte. All 16 paired calls across ranks have identical activations and routes. Each has a different archived fused output on the two ranks, which own different expert-weight slices. [Rank 0](rank0.json) · [Rank 1](rank1.json)

The original capture hook in the archive writes the destination IDs, tile specification, packed activation and stock output. Its companion gate-pack and round profile preserve replay metrics and traces. The separate layer trace covers layer-0 single-pass prefill at position 23. None of these artifacts supplies the pre-quantization floats or the router mixture weights for the same eight-row calls. The gate/up microbenchmark can use a common reconstructed stimulus across candidates. Limit any resulting claim to that stimulus until a coupled live capture verifies it.
