# Two-layer K3 through the GLM HTTP server

On two GB10s, the normal server generated four concurrent replies with K3 routed gate/up weights at layers 18 and 43. All four requests returned HTTP 200 and 16 visible tokens each. Rank 0 verified 34 guesses and accepted 28. Each rank recorded 1,350 layer reductions and 15 forwards through each K3 layer. Every decode used its local K3 device plugin. [Measurements](measurements.json)

| Check | Result |
| --- | --- |
| Direct decodes of 1, 4 and 8 rows | Three calls and 13 rows per layer per rank, finite target logits, zero invalid routes |
| Four cold HTTP requests | 64 visible tokens, zero reasoning bytes, 174 input rows on each K3 layer per rank |
| First cache turn | 24 prompt tokens, 32 generated, 14 of 16 guesses accepted |
| Second cache turn | 56-token prefix restored across both ranks in 1.092 s, 32 generated, 9 of 21 guesses accepted |

Both cache turns reported identical speculative counts at the HTTP and native interfaces. A successful group unpack requires the local restore and a successful acknowledgement from the follower. The stock and pilot cache keys shared the model fingerprint and used distinct context hashes. The linked binary, pack identities and prior replay fingerprints are in the [graph replay report](../2026-12-04-k3-serving/).

The first four-request HTTP leg took **17.34 s on K3** and **3.27 s on the same-window Q4_K control**. Each arm ran once from a fresh group. This measures cold request cost including any first-use setup. A warmed run is needed to separate that cost from decode time.

The timed four-user protocol uses all 42 routed layers and 250 generated tokens per user. This short pilot establishes integration only. The standing measured four-user throughput is 48.44 tokens/s for Q4_K and 42.23 for NVFP4 in the same window. TensorFold MTP measured 60.81 tokens/s in an earlier window. The separate K4 and K3 eight-row replay results already use identical captured inputs. K4 is the four-bit expert-width comparison. [Matched serving report](https://github.com/benoitc/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md) · [Expert replay measurements](../2026-12-03-expert-formats/)

## Restoration and evidence

The first service restart saw 33.4 GiB available on the follower. The deployment requires 100 GiB. All four test phases had passed and the window controller recorded exit 1. After memory was released, the original start script restored DFlash2, four streams and a 12 GiB cache. The deployed command matched its pre-window value. At 09:12 UTC a real request returned “Mars” and both hosts had zero benchmark ranks. The controller now waits for memory on both hosts before starting the deployment.

Both hosts verified the original results and the separate recovery archive in `~/erllama-tp/results/k3-serving-http-pilot-b/`. The original failure and the successful recovery have separate SHA-256 receipts in the measurements.
