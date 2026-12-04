# EXL3 control on the deployed model

The two GB10 hosts supplied identical model bytes for the eight sampled units. On CPU the two copies reproduced every float32 projection byte at the same archived token rows as EXLR8. The control uses 4-bit MCG trellis words and the checkpoint's own input and output scales. [Source byte hashes](source.json) · [Weights and projection fingerprints](measurements.json)

| Verify call | GLM layer | Routed expert | Archived rows that chose it | Sample |
| --- | ---: | ---: | --- | --- |
| 127 | 4 | 8 | 1, 6 | gate and up outputs 0–127 and 128–255 |
| 166 | 43 | 2 | 2 | gate and up outputs 0–127 and 128–255 |

Each 4096 × 128 unit occupies 262,144 packed bytes, plus scale and marker data. The extractor used the deployed HF revision `76c0b5173166d2795dd48860f45d8224817f894c`. It checked each selected shard's cached revision, the tensor header, the MCG marker and the slice coordinates. It read 2,131,984 tensor bytes per host. The manifest includes the HF-receipted whole-shard ETags and the independently computed hashes for the selected bytes. It did not rehash entire multi-GB shards.

The EXL3 units use the same global channel numbers as the EXLR8 samples. TensorFold's EXL3 upload divides contiguous output channels across TP ranks. EXLR8's loader maps a 128-channel half to rank `(16 × expert + half + layer) mod world`. Reading both on-disk checkpoint copies confirms input consistency. It does not imply the same unit is computed on the same live rank.

The independent CPU reference unpacked and re-packed every 16 × 16 tile exactly, checked the tail-biting bitstream and reconstructed weights with the checkpoint's scales and 128-wide normalized Hadamards. FP32 matrix multiplication used the [Q8-reconstructed inputs](../inputs/README.md). Each host copy was replayed on the same single-threaded Mac CPU backend with its own archived inputs. Across eight units, the largest absolute projection difference from the FP64 calculation was 0.00000223. GPU arithmetic, end-to-end task quality and decode time require separate measurements. [Pinned reference implementation](https://github.com/turboderp-org/exllamav3/blob/b92508bcaaecab0a680acc1161488446446c1d7a/tests/testlib/trellis.py)

## Reproduction

Run the standard-library extractor on each host. It writes one tar stream containing the selected parts of the checkpoint. After extraction on the controller, run the pinned reference in an environment with PyTorch 2.15.0 and NumPy 2.5.5. Pass the corresponding rank's reconstructed input directory.

```sh
python3 -I read_slices.py > expert-slices.tar
mkdir slices && tar xf expert-slices.tar -C slices
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    python3 -I replay.py /path/to/exllamav3 slices /path/to/inputs --projections outputs
```
