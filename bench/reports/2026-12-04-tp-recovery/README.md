# Two-host split-context recovery

Both hardware regressions passed on two GB10 hosts with NCCL over RoCE. The controller used the Erlang library, Common Test cases and native wrapper from commit `fb339df8a60326fbbb339171a3b39dc105163fa1`. The two hosts loaded identical runtime artifacts. The vendored llama.cpp sources matched the existing v1.1.0 CUDA build byte for byte.

| Model | Operation | Observed result |
|---|---|---|
| TinyLlama 1.1B, two ranks | Run two consecutive prompts that exceed the 256-token context, then repeat the original short prompt. | Both long prompts returned `{error, {decode_failed, 1}}`. The same group served the original greedy tokens again. Every follower reported zero stale or duplicate commands. |
| GLM-5.3-Flash UD-IQ2_XXS, two ranks, paired Q8_0 head loaded | Prefill eight tokens without rollback snapshots, request a partial trim, clear the sequence and repeat the original prompt. | The trim returned `{error, unpack_failed}`. The group stayed up and the next greedy completion reproduced the original tokens. |

The window lasted 3 minutes 10 seconds, including service restoration. TensorFold resumed with DFlash2, four streams and 12 GiB of prompt cache. It answered “Mars”. Both hosts had zero benchmark ranks after the run. The two cases measure recovery correctness. They provide no throughput measurement.

Both hosts hold the raw Common Test and service logs in `~/erllama-tp/results/2026-12-04-tp-recovery-fb339df-a/results.tgz`. All 84 manifest entries verified. [Results and build hashes](results.json) · [TinyLlama case log](recover_full_context.log) · [GLM case log](refused_trim_keeps_group.log)
