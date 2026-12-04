# Acceptance rule for the dense-Q4_K candidate

Agreed 2026-11-24, before any document of the set was scored.

Set: `apps/erllama/test/erllama_tp_mtp_SUITE_data/quality_set.json`,
sha256 `6fa7e227d33c555782ba222a89f061d4299d9a95126ce7316096bca0d75678e0`,
with the scoring spans of `erllama_tp_quality` and
`erllama_tp_mtp_SUITE:quality_set` as committed in c3eace9.

Baseline: `glm53-flash-q4k/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf`.
Candidate: `glm53-dense-q4k/GLM-5.3-Flash-Q4_K-dense.gguf`
(sha256 `1bf6bec8703cf51c0dc3407ddd369e75538fa0269fb26bbcbdfa5a9300abae2c`).

Per document: candidate mean NLL minus baseline mean NLL (nats a scored
token) on identical tokens. The candidate passes when both hold:

1. For each of chat, code, multilingual and long, the upper endpoint of
   the paired two-sided 95% t-interval across documents is at most
   +0.02 nats/token.
2. The overall point estimate, the four workload means weighted
   equally, is at most +0.01 nats/token.

A workload whose mean is small but whose interval crosses +0.02 means the
evidence was insufficient to qualify the candidate; the original GGUF
then stays the serving default.

Computed by `scripts/glm_quality/compare.py BASE CAND 0.02 0.01`.

## Result (2026-11-24, scored after the rule was committed)

```
workload       docs   tokens   base NLL   cand NLL  mean diff               95% CI
chat             16     8380     2.4524     2.5043    +0.0402  [ -0.0097,  +0.0901]
code             16    20480     0.8272     0.8333    +0.0061  [ +0.0003,  +0.0119]
long              8    16384     1.8321     1.8396    +0.0075  [ +0.0004,  +0.0145]
multilingual     16    11963     1.9325     1.9404    +0.0086  [ +0.0023,  +0.0148]
overall (workloads weighted equally): mean diff +0.0156 nats
```

FAIL: chat's upper bound (+0.0901) exceeds +0.02 and the overall
estimate (+0.0156) exceeds +0.01. The original GGUF stays the default.

The separate downstream pilot uses model-generated answers for 16 fixed tasks. Its proposed tolerances require a release-owner freeze. [Downstream task protocol](tasks/README.md)
