# Independent projection check

The Flash quantizer's decoder and PyTorch reconstruct one 128-channel gate and up block on each rank for two routed experts. The check covers calls 127 and 166, all three bit widths and 2,304 activated outputs. Every input and FP32 projection must reproduce the previously published SHA-256. The builder applies Flash's limit of 10 to the gate and ±10 to the up projection, then computes SiLU(gate) × up. [Projection fingerprints](../exlr8-reference.json) · [Pinned native activation](https://github.com/kindlingai/gr8/blob/ccce11ed1de7c58e2bf24b2fe61994d6a58219b2/engine/kernels/activation.cuh)

The packed rank's first 128 output lanes belong to the first global half that rank owns. The checker reads those lanes at the original token and top-eight routing slot. Its input has shape 8 × 8 × 1024 in little-endian FP32. Relative L2 above 0.02 stops that arm for inspection. This loose diagnostic allows for native FP16 intermediates while detecting misplaced experts, channels or token rows. The controller also compares all 65,536 values per capture byte for byte between two native paths. The downstream model qualification uses the separate frozen gates.

Rebuild the fixture with the quantizer, partial release cache and unpacked rank inputs from the parent report. Building requires CPU PyTorch. Comparing a native result uses standard Python only.

```sh
python build.py /path/to/quantizer /path/to/partial-release /path/to/unpacked-inputs expected.json
python compare.py 0 3 127 /path/to/call-127.reference.f32le
```
