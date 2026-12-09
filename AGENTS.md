# Agents

Instructions for AI coding agents working on this project. Human
contributors start with [CONTRIBUTING.md](CONTRIBUTING.md); the mental
model of the code is in [internals/overview.md](internals/overview.md).

## Project Overview

erllama is a native Erlang/OTP wrapper around llama.cpp providing
OpenAI-compatible inference with full supervision and a tiered KV
cache. Requires Erlang/OTP 28 or 29 (CI builds and tests both; the build uses
`warnings_as_errors`, so code must compile cleanly on both) and rebar3
3.25+.

A rebar3 umbrella. Run every rebar3 command from the repository root.

```
apps/erllama/          the library (published to Hex)
  src/                 Erlang sources (erllama_*, erllama_cache_*, erllama_nif)
  include/             Shared headers (erllama_cache.hrl)
  c_src/               C sources for the single NIF (erllama_nif.so)
  test/                eunit, PropEr and Common Test suites
  priv/                Build artefact: erllama_nif.so
  config/              sys.config for `rebar3 shell`
  rebar.config         NIF build hooks, Hex and ex_doc config
apps/erllama_server/   the server release and the CLI
                       (erllama_server_cli, built as the `erllama` escript)
apps/erllama_wasi_nn/  wasi:nn backend for erlang_wasm (one module, no
                       process); depends on erlang_wasm by git, so it is
                       not published to Hex
config/                release sys.config and vm.args.src
rel/erllama            CLI launcher copied into the release's bin/
scripts/               check_library_package.sh: erllama standalone from Hex
guides/, internals/    documentation: the library's HexDocs carry guides/
                       and internals/; guides/server/ and
                       internals/server-design.md go with erllama_server
rebar.config           shared tooling: plugins, profiles, fmt, dialyzer,
                       the release and the CLI escript
```

The KV cache is logically a subsystem (its own supervisor, modules
prefixed `erllama_cache_*`) but lives in the same OTP application as
the rest of erllama. There is one NIF (`erllama_nif`) that holds the
entire native surface: the cache pipeline, the llama.cpp model,
context, sampler and decode wrappers, multimodal, speculative decoding
and MTP, and tensor parallelism.

Authoritative behaviour is encoded in the test suites under `test/`
(EUnit, PropEr, and Common Test) and the module docstrings. The
public-API tables are in `apps/erllama/README.md`, the configuration
reference in `guides/configuration.md`.

## Required Checks

Every change must be formatted and pass all checks before committing:

```bash
rebar3 fmt          # Auto-format (always run first)
rebar3 compile      # Must compile cleanly (warnings_as_errors)
rebar3 eunit        # Unit tests
rebar3 proper       # Property tests
rebar3 ct           # Common Test suites
rebar3 lint         # Elvis linter
rebar3 dialyzer     # Type checking
rebar3 xref         # Cross-reference analysis
```

## Build & Development Commands

```bash
rebar3 compile                                    # Build
rebar3 shell                                      # Boot the app
rebar3 eunit                                      # All EUnit tests
rebar3 eunit --module=erllama_cache_kvc_tests     # Specific test module
rebar3 proper                                     # All PropEr property-based tests
rebar3 ct --suite=erllama_SUITE                   # Specific Common Test suite
rebar3 fmt                                        # Auto-format (erlfmt)
rebar3 fmt --check                                # Format check, no writes
rebar3 lint                                       # Elvis linter
rebar3 dialyzer                                   # Type checking
rebar3 xref                                       # Cross-reference
rebar3 ex_doc                                     # Generate docs
```

## Architecture

### Cache subsystem (`erllama_cache_*` modules)

```
erllama_sup                        (src/erllama_sup.erl)
├── erllama_cache_sup              (src/erllama_cache_sup.erl)
│   ├── erllama_cache_meta_srv     sole writer for meta + LRU + reservations
│   ├── erllama_cache_ram          RAM tier (ETS slab store, byte budget)
│   ├── erllama_cache_writer       save orchestration, file-tier writer slots
│   ├── erllama_cache_tier_sup     one erllama_cache_disk_srv per disk or
│   │                              ram_file root (simple_one_for_one)
│   └── erllama_cache_tiers_boot   starts the tiers from the `tiers` env
├── erllama_registry               model id registry
├── erllama_inflight               streaming refs, model state, abort handles
├── erllama_chat_cache             per-model chat template handles
├── erllama_log                    native llama.cpp logs into logger
├── erllama_model_sup              one erllama_model per loaded model
│                                  (temporary: a crashed model is not restarted)
└── erllama_scheduler              memory-pressure cache eviction
```

Public API lives in `erllama_cache.erl` (a stateless facade). Hot-path
read lookups go through ETS directly. Writes (claim, release, evict,
save announce) go through `erllama_cache_meta_srv` via
`gen_server:call`.

### Save pipeline correctness invariants (do not change without review)

- Cache hits are byte-exact by construction. The cache key is SHA-256
  over model fingerprint, quant byte, ctx hash (with the vendored
  llama.cpp tag, state-seq version and the context's KV layout
  options folded in, see `with_kv_format/2` in `erllama_cache_key`
  and `kv_format/1` in `erllama_model_llama`), and the **rendered
  prompt bytes** (`detokenize(tokens)`, ds4-style), not the token-id
  list, so a prompt that retokenises across turns still hits. The
  exact tokens travel in the checkpoint payload for KV resume.
  Approximate / semantic match is **not** allowed at this layer; the
  longest-byte-prefix lookup is still an exact SHA-256 match.
- A save's payload is read from a paused live `llama_context*`. The
  context worker pauses decode for the pack window; no off-thread
  reads of the live context occur.
- Disk publication is via `link(2)` (atomic create-if-not-exists),
  preceded by a meta-server reservation and a `check_reservation`
  immediately before link to defeat stale-writer races. EEXIST is
  validated and either adopted or replaced under the current
  reservation; never silently skipped.
- Disk reads use plain `file:read_file/1` into a fresh BEAM heap
  binary. mmap is deliberately avoided: the process already mmaps
  multi-GB GGUF weights, so a second mapping per cache restore
  doubles the VM footprint, and a region binary surviving the NIF
  call would expose the BEAM to SIGBUS from any external truncation.

### Multi-turn warmth

v1 has no semantic candidate proposer. Multi-turn warmth is exact and
deterministic: the session layer holds the previous turn's cache key
in its state and passes it as `parent_key` on the next request. The
cache uses `lookup_exact_or_wait/2` (default 500 ms) to wait for an
in-flight finish save to publish before falling through to cold.

The canonical pattern is **claim, unpack, checkin** (in that order):
the holder is released before generation, so the slab returns to
`refcount=0` and is evictable while the user reads the streamed
response.

### Test Organization

- `apps/<app>/test/<mod>_tests.erl`: EUnit unit tests
- `apps/<app>/test/prop_<mod>.erl`: PropEr property-based tests
- `apps/<app>/test/<feature>_SUITE.erl`: Common Test suites

### Real-model CT suite

`erllama_real_model_SUITE` exercises the llama.cpp backend against a
real GGUF file. Disabled unless `LLAMA_TEST_MODEL` points at a valid
model:

```bash
LLAMA_TEST_MODEL=/path/to/tinyllama-1.1b-q4_k_m.gguf rebar3 ct \
    --dir apps/erllama/test --suite erllama_real_model_SUITE
```

Without the env var the suite skips so default `rebar3 ct` runs stay
green on CI without model files. The other opt-in suites (tensor
parallelism, MTP, vision, model families) and their env vars and
hosts are listed in
[internals/hardware-suites.md](internals/hardware-suites.md).

## Linting Notes

Elvis rules are configured in `elvis.config`. The set is intentionally
lean at v0; per-module ignores will be added as the codebase grows.
The atom naming regex allows `_SUITE` suffix for CT suites:
`^[a-z](_?[a-zA-Z0-9]+)*(_SUITE)?$`. Max line length is 120.

## Coding conventions

- Default to writing no comments. Only annotate non-obvious *why* (a
  hidden constraint, an invariant, a workaround). Don't restate what
  the code does.
- Erlang/OTP idioms: `gen_statem`, `gen_server`, `supervisor`, `ETS`.
  No magic, no DSL wrappers.
- ETS reads are hot-path; ETS writes are funnelled through one owner
  process per table.
- NIFs run on dirty schedulers (CPU or IO as appropriate), except a
  few cheap or latency-critical ones (`kv_format`, the native log
  receiver, `request_abort`, `tp_bootstrap_reply`). The cache path
  does no file I/O in a NIF: framing and validation live in Erlang code
  that calls a small set of pure-data NIFs (`kv_pack`, `kv_unpack`,
  `crc32c`). Model and projector loads do read files natively.
- Configuration validation runs at supervisor `init/1`; misconfig is
  a hard `start_link` error, not a runtime warning.

## What to avoid

- No `iolist_to_binary` flattening of multi-GB payloads. Use iolists
  for `prim_file:write` (arity 2).
- No `ets:select_replace/2` on the hot path; the meta server is the
  arbitration authority.
- No silent EEXIST handling on link; always validate-and-adopt or
  replace.
- No reliance on `enif_resource_refcount`; use the two-resource
  lifetime pattern (handle resource holding a mapping resource via
  `enif_keep_resource`).
- No semantic candidate proposer in v1 (deferred to v2).
- No KV state compression in v1 (TurboQuant is unproven for that;
  generic lz4/zstd is a future option).

## When in doubt

Re-read the test suite for the area you're touching: every
non-obvious invariant in the cache publish protocol, the
reservation state machine, the warm-restore logits primer, and the
NIF safety wrappers has a dedicated case. Surface tension with
existing tests to the human reviewer before changing the
behaviour.
