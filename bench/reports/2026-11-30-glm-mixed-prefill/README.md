# One-pass GLM prefill for four unequal prompts

The experimental path reduced median time to first visible HTTP text from 885 to 444 ms on two GB10s. All four prompts kept their original token IDs, positions and sequence assignments. The prototype missed the exact greedy-continuation requirement and the 400 ms first-text target. Keep stock serving.

| Four concurrent requests | Stock | Mixed single pass |
|---|---:|---:|
| Target forwards on the fixed original batch | 4 | 1 |
| In-graph reductions on each rank | 360 | 90 |
| Warmed rank call returning four sampled IDs (one observation) | 869 ms | 388 ms |
| Median first visible HTTP text across 12 requests | 884.6 ms | 443.6 ms |
| First visible text, fastest–slowest request | 863.6–1042.1 ms | 440.7–445.7 ms |
| Requests receiving first visible text within 400 ms | 0/12 | 0/12 |

The rank replay used the four recorded prompts in fixed order, with lengths 27, 23, 30 and 24. The HTTP client sent the original four messages to a fresh server in each window, which chose its own admission order. Both modes used GLM-5.3-Flash Q4_K over NCCL/RoCE, one MTP guess, early streaming, four slots, two rollback snapshots, unified KV and a cold prompt path. Each HTTP measurement followed a warm-up. All 24 timed requests returned HTTP 200, 32 tokens, visible text, active draft rounds and zero reasoning bytes or cache hits. Stock and candidate ran in successive windows. The shortened replies measure first text. [Request timings](http.csv)

## How the prototype works

The hybrid memory allocator accepts a cold batch of contiguous, unshared, zero-based sequence runs that fit together in a microbatch. Attention, its indexer, FFN and MoE operate on the original packed tokens. Only the intermediate KDA activations are left-padded to equal widths. Each sequence starts from empty convolution and DeltaNet state. The graph removes the temporary columns before returning the activations to the residual stream. Per-sequence position accounting uses the real widths. Graph reuse is disabled for this experimental layout. The benchmark confirms one forward using the 90 in-graph reductions on **each** GPU.

## Correctness

Four out of four first token IDs matched stock. The checkpoint parser found exactly the original attention and indexer positions for each request on both ranks. Forced MTP acceptance and rejection passed in the same batch. The rejected sequence's correction matched its ordinary decode. The four-request checkpoint regression resumed at round six. With and without pending rollback, every restored share reproduced its saved state, and the continuation checks passed.

The stock repeat reproduced 1,000 of 1,000 greedy decisions and all eight serialized recurrent-section digests. With the mixed graph, all eight digests differed from stock. Across 250 decisions per request, **972 of 1,000** matched stock. Every step after the first used the same four reference input IDs regardless of the candidate predictions. Thus a changed prediction could not cascade into a different subsequent input. The sequences differed at 10, 6, 6 and 6 decisions, first diverging at decisions 28, 15, 45 and 50. [Changed decisions](fixed-input-differences.csv)

## First differing activation

On the request whose greedy output first changed at decision 15, the earliest measured difference was in **layer zero’s KDA beta gate**, which controls the recurrent state update. Both ranks agreed on where the difference began.

The instrumented run replayed all four original prompts and captured 17 activations for the 23 real token positions of request 1. Rows were aligned by sequence and original token position after skipping that sequence’s seven temporary leading columns in the mixed KDA batch. Two stock and two mixed runs used the same trace build. Each mode reproduced every captured byte on both ranks. All four first sampled IDs and the 360 versus 90 reductions per rank matched the uninstrumented runs.

| Layer-zero activation | Changed values on rank 0 | Changed values on rank 1 | Largest absolute difference across ranks |
|---|---:|---:|---:|
| Embedding through normalized KDA input, including real rows after padding | 0 | 0 | 0 |
| Query projection, Q/K/V conv outputs, decay gate | 0 | 0 | 0 |
| Beta gate after sigmoid | 143 | 118 | 1.19 × 10⁻⁷ |
| Recurrent scan output | 29,103 | 27,089 | 1.86 × 10⁻⁹ |
| Layer output after the feed-forward block | 47,388 | 47,388 | 2.28 × 10⁻⁴ |

The matched rows rule out a shift of the real token inputs at the layer-zero padding boundary for this request. The beta capture includes both the projection and the sigmoid. The trace cannot separate those operations or establish how much of the later token drift originates at this gate. [Rank 0 measurements](layer-zero-rank-0.json) · [Rank 1 measurements](layer-zero-rank-1.json)

Both hosts retain the raw activations, comparison script and run inputs in `~/erllama-tp/results/2026-11-30-glm-layertrace/`. The diagnostic build and instrumentation script are in `~/erllama-tp/trace-mixed-30/`. An initial probe used a copy operation unsupported on sharded tensors and stopped before collecting activations. The successful runs used a contiguous copy.

## Does replacing layer-zero beta recover stock output?

**No.** Substituting stock beta on both GPUs at all 104 real prompt positions gave 969 of 1,000 stock greedy decisions. All eight recurrent-state digests still differed. Every arm used identical input token IDs at each continuation step.

| Direct CUDA replay | Greedy decisions matching stock | Recurrent digests matching stock (4 requests × 2 ranks) |
|---|---:|---:|
| Stock | 1,000/1,000 | 8/8 |
| Mixed single pass | 972/1,000 | 0/8 |
| Mixed, writing its own beta back | 972/1,000 | 0/8 |
| Mixed, writing stock beta back | 969/1,000 | 0/8 |

The control runs reproduced their respective uninstrumented decisions and state digests exactly. Rewriting the mixed gate with its own values also preserved all 1,000 decisions and eight digests. The diagnostic kept the original ggml graph, read the CUDA sigmoid input and output, then replaced only the real rows of layer zero on each rank during prefill. CUDA graph capture was disabled in all four arms for the readbacks. After each write the probe verified the full tensor on the device, including the untouched padding. Stock made 360 reductions per rank and each mixed arm made 90. These diagnostic timings are unsuitable for a serving speed comparison.

The beta projection already differed **before** the sigmoid for all 104 token positions on each GPU. The largest input difference across the four prompts was 0.00168. The previous trace's 1.19 × 10⁻⁷ maximum was measured **after** the sigmoid, on request 1 alone. After substitution every real beta value was byte-identical to stock on both GPUs. Replacing beta changed 33 greedy decisions relative to ordinary mixed prefill and left 31 decisions different from stock. This establishes that the gate influences output and that a gate-only fix is insufficient. [Per-rank activations and decision comparisons](beta-replay.json)

A separate graph-level probe recorded downstream activations. After beta replacement, layer zero’s recurrent scan matched stock at 69 of 104 positions. The 35 positions still different on both ranks were request 0 positions 23–26, request 2 positions 23–29 and all 24 positions of request 3. Request 1 matched across all 23 positions. This probe altered its own stock baseline at 24 of 1,000 decisions. Its downstream captures describe the instrumented graph. The table uses the independently validated CUDA replay.

Keep the one-pass path experimental. There is no evidence that changing the sigmoid alone would restore parity.

On each GB10, the native replay and graph-probe archives are under `~/erllama-tp/results/2026-11-30-glm-beta-native/` and `~/erllama-tp/results/2026-11-30-glm-betatest/`. The diagnostic build scripts are in `~/erllama-tp/beta-native-30/` and `~/erllama-tp/beta-test-30/`.

## Request 0 at position 23

With stock layer-zero beta substituted, **the recurrent state entering position 23 was byte-identical on both ranks**. The normalized query and key and the value supplied to the scan already differed at that token. Stock ended one pass at position 22 and started the next with position 23. Mixed processed both positions in one pass. All five scan inputs and the live scan output at position 22 matched.

| Position 23, stock versus mixed with stock beta | Changed values on rank 0 | Changed values on rank 1 | Largest absolute difference |
|---|---:|---:|---:|
| Incoming state (524,288 floats per rank) | 0 | 0 | 0 |
| Query (4,096 floats per rank) | 4,096 | 4,094 | 1.48 × 10⁻⁴ |
| Key (4,096 floats per rank) | 4,092 | 4,090 | 6.31 × 10⁻⁵ |
| Value (4,096 floats per rank) | 4,081 | 4,089 | 7.72 × 10⁻⁶ |
| Decay and beta gates | 0 | 0 | 0 |
| Live scan output (4,096 floats per rank) | 4,096 | 4,096 | 3.07 × 10⁻⁷ |

Stock read back the exact state it had stored after position 22. To inspect the mixed state inside the running pass, the probe replayed the same CUDA scan kernel with the same tensors, strides and sequence count, stopping after position 23 and reading its penultimate snapshot. The replay produced byte-identical live outputs at both positions. Without the beta substitution, the mixed incoming state already differed at position 23. These conclusions apply to the layer-zero DeltaNet state. The upstream causal convolution has its own history.

Stock, mixed and mixed with stock beta each reproduced all 1,000 greedy decisions and all eight state digests from its corresponding earlier run. The group performed 360 reductions per rank on stock and 90 in each mixed arm. [Data and controls for both GPUs](position-23.json)

For a further exactness investigation, trace the raw Q/K/V projections and the short convolution history used at position 23, then compare the convolution outputs before Q/K normalization. This separates a projection whose result varies with batch shape from a change in convolution inputs across the pass boundary. The prototype remains experimental. Raw captures and the runner are in `~/erllama-tp/results/2026-11-30-glm-position23/` on both GB10s.

## Reproduction

The worktree is based on main at 5a88c61. On each host, the benchmark replaced four translation units in the tested early-stream hardware build, reusing its original CUDA archive and MTP object. The rank VMs and serving node were pinned to four logical CPUs from startup. To select the mixed path, set ERLLAMA_GLM_MIXED_PREFILL=1 in the OS environment before starting the ranks. A switch set later with Erlang os:putenv did not reach native getenv on this OTP build. All legs from that initial window were stock. The comparison uses the three explicitly labelled off legs and the three verified startup-enabled legs.

The two host archives under ~/erllama-tp/results/ are 2026-11-30-glm-mixed-prefill (control) and 2026-11-30-glm-mixed-active (candidate). They contain the runner, original token IDs, fixed-input decisions, per-rank digests, regression output, HTTP records, controller and restoration logs. The two-core native build and patch are under ~/erllama-tp/mixed-prefill-30 on both hosts.
