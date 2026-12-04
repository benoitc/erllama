# K3 routed experts on two GB10s

The experimental erllama NIF linked on GB10 and loaded into OTP on both hosts. Its CUDA plugin reproduced all **4,128,768** reference values across two layers and both ranks. A four-user K3 HTTP throughput figure is still open. The last matched serving run measured Q4_K at **48.44 tokens/s** and NVFP4 at **42.23 tokens/s**. TensorFold MTP measured **60.81 tokens/s** in an earlier window. [Matched serving report](https://github.com/benoitc/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md)

| Check | Result |
|---|---|
| Routed gate/up at layers 18 and 43 | Each rank matched the independent contiguous K3 reference on both layers |
| CUDA graph shapes | 1, 3, 7, 8, 9, 16 and 19 rows, two replay inputs per shape |
| Device counters | 14 calls and 126 rows per layer per rank |
| Isolated NIF | Identical SHA-256 on both hosts, beginning `814393dc2c42` |
| Cache identity | Stock and pilot return distinct native format keys. Both ranks agree on each key |
| Packs | Both ranks verified layers 3, 4, 18 and 43. The full model uses 42 routed layers |

The replay uses archived activations and routing decisions. The graph also exercises padded strides, duplicate and skipped routes, and invalid expert IDs. The runner releases its captured stdout only after the oracle exits successfully. Rank 0 retried two CUDA memory queries before an idle interval met the headroom requirement. No replay overlapped a serving request. TensorFold answered “Mars” after the run. [Oracle and input provenance](native/) · [Raw receipts](evidence/) · [Verified packs](packs/)

The experiment replaces the selected GLM gate and up allocations with rank-local K3 packs. The down projection and MTP head use the original GGUF tensors. The branch requires an equal two-rank split, includes the pack identity in the native cache format, and keeps the tagged operations on one CUDA stream per context. The stock path uses the original weights when the experiment is disabled. [Graph and rank changes](../../../apps/erllama/scripts/patches/experimental-glm-k3-serving.patch)

The next serving test is the two-layer pilot through erllama's normal HTTP endpoint, including a checkpoint restore. The full comparison additionally needs all 42 packs, fixed-history and cancellation checks, and matched four-user runs. No task score or serving speed can be inferred from these replay counts. The separate downstream task cases, scorer and tolerances for chat, code, multilingual and long context are still missing. [Window and qualification procedure](window/)
