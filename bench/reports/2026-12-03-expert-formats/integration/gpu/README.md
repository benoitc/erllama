# Native K3 gate/up into the stock Q4_K down projection

Both GB10s ran the actual llama.cpp CUDA `MUL_MAT_ID` operator on the archived eight-token, eight-expert batches. Across two calls and two ranks, **all 1,048,576 output floats matched byte for byte** when checked against the independently reordered native activations. Feeding the original striped channel order directly changed all 1,048,576 values.

| Call | Layer | Codebook | Distinct experts | Floats per rank | Differences from reordered control, rank 0 / 1 | Differences with wrong ownership, rank 0 / 1 |
| --- | --- | --- | ---: | ---: | --- | --- |
| 141 | 18 | MCG | 37 | 262,144 | 0 / 0 | 262,144 / 262,144 |
| 166 | 43 | PMCGX | 36 | 262,144 | 0 / 0 | 262,144 / 262,144 |

The native EXLR8 producer generated the contiguous 1,024 rank-local SwiGLU lanes from the K3 packs. The control reconstructed those same lanes by global half ID from both ranks’ archived striped outputs. The two inputs already agreed byte for byte at the producer boundary. For each original route, the consumer read the rank’s 1,024 consecutive Q4_K weight columns at each of the 4,096 output rows from the deployed GGUF. It built the indexed matrix multiplication with the original 288-expert tensor shape and route IDs, using the CUDA libraries linked into the candidate NIF. The operator ran on CUDA0 on each GB10. [Graph source](down.cpp) · [Control construction](run.py) · [Rank 0 fingerprints](rank0.json) · [Rank 1 fingerprints](rank1.json)

The connection used a float32 file between producer and consumer processes. This tests the real consumer’s tensor layout and calculations. Live device-buffer handoff, the model loader, routed weighting, shared experts, rank reduction, serving speed and task quality remain outside this check.

TensorFold stayed resident throughout. Six guarded processes completed per rank during observed idle periods, and the final serving probe returned “Mars”. Both hosts verified all 44 archived files and removed the two temporary pack sets and consumer executables. The complete evidence is under `~/erllama-tp/results/2026-12-03-exlr8-down-graph/evidence.tgz` on both hosts. Its SHA-256 is `720f1d7729bccd90408db8d45ff2c8d78fde4814b5d8d6949bea294be21492ad`. [Graph logs and service receipt](service-and-graph.json)
