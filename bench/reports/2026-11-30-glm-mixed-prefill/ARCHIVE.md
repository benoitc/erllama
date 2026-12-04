# Reproducing the November 30 source snapshot

This branch holds the original six-file GLM mixed-prefill change against erllama `5a88c6147890a5f14421c961ba3cfe7bcf428443`, which vendors llama.cpp v1.0.0. The option is `ERLLAMA_GLM_MIXED_PREFILL=1`. Its first-text measurements and fixed-input disagreements are recorded in the [pilot report](README.md).

Both GB10s hold a copy of the exact source diff and all 18 original report files under `~/erllama-tp/results/2026-12-04-mixed-prefill-source/`. The SHA-256 of `mixed-prefill.tgz` is `1ce8cf29e536273071ad3b08eaee82fb3bebe9ae28f3392ce87e6caf9f70f584`. Each host verified the archive and all 21 content checksums. The enclosed `source.json` includes the SHA-256 of each patched source file so a restoration can be checked against the original working copy.

The separate v1.1.0 trial compared mixed and stock on that newer pin. It matched 978 of 1,000 fixed-input decisions. [v1.1.0 trial](https://github.com/erllama/erllama/blob/174491c400aa6b744f12087a4104a140af53059e/bench/reports/2026-11-30-glm-v110/README.md)

The [v1.1.0 overlay](glm-mixed-prefill-v110.patch) is the copy used by the trial harness. Both GB10 copies have SHA-256 `c6da337012ebd4066b2b687190a97f84169187e313b18430cfe92b82701cf91d`. Its paths are relative to the vendored llama.cpp root.
