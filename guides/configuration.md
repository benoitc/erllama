# Configuration reference

erllama configuration lives in two places: the OTP application
environment (`sys.config`; `apps/erllama/config/sys.config` is the
example used by `rebar3 shell`) and the per-model option map
passed to `erllama:load_model/1,2`. This page is the full set.

## Application environment

Every key with its default; all of them are declared in
`src/erllama.app.src` (`apps/erllama/src/erllama.app.src` in this
repository).

```erlang
{erllama, [
  %% --------------- Cache tiers -----------------------------------
  %% Extra tiers started with the application (the RAM tier is always on).
  {tiers, [
    #{name => kv_disk, backend => disk,     root => "/var/lib/erllama/kvc"},
    #{name => kv_shm,  backend => ram_file, root => "/dev/shm/erllama"}
  ]},
  %% Byte budget of the RAM tier: bytes, {fraction, F} of system memory, or 0.
  {ram_tier_budget, {fraction, 0.25}},

  %% --------------- Save-policy gates -----------------------------
  {min_tokens,             512},
  {cold_min_tokens,        512},
  {cold_max_tokens,      30000},
  {continued_interval,    2048},
  {boundary_trim_tokens,    32},
  {boundary_align_tokens, 2048},

  %% --------------- Cache flow tunables ---------------------------
  {evict_save_timeout_ms,  30000},
  {session_resume_wait_ms,   500},
  {fingerprint_mode, gguf_chunked},   %% gguf_chunked | safe | fast_unsafe
  %% {writer_max_concurrent,   9},   %% default: 2 * schedulers + 1

  %% --------------- Chat -------------------------------------------
  {chat_cache_size, 64},              %% per-model template cache (LRU)
  %% {thinking_signing_key, <<"...">>},

  %% --------------- Observability ----------------------------------
  {middleware, []},                   %% see guides/middleware.md

  %% --------------- Cache eviction scheduler ----------------------
  {scheduler, #{
    enabled         => false,
    pressure_source => noop,          %% noop | system | nvidia_smi | {module, M}
    interval_ms     => 5000,
    high_watermark  => 0.85,
    low_watermark   => 0.75,
    min_evict_bytes => 1048576,
    evict_tiers     => [ram, ram_file],
    unload_models_under_pressure => false,
    model_evictor   => undefined     %% module exporting evict_one/0
  }}
]}.
```

### `tiers`

Each entry is `#{name := atom(), backend := disk | ram_file, root :=
string()}`; the directory is created if missing and the tier is
registered under `name`, supervised by erllama. Models reference it
with `tier_srv => name` and `tier => backend`. The same can be done at
runtime with `erllama_cache:add_tier/1`; `erllama_cache:list_tiers/0`
shows what is running.

### `ram_tier_budget`

How much memory the RAM tier may hold. Models on the default `tier =>
ram` save there, so this is what bounds the cache when you configure
no other tier.

- `{fraction, F}` (default `{fraction, 0.25}`): `F` of the total
  system memory, read at startup. Without os_mon's memory data it
  falls back to `F` of 4 GiB.
- A byte count, for a fixed budget.
- `0`: RAM saves are off; requests on the `ram` tier always run cold.

When a save would exceed the budget, the least recently and least
often used RAM rows are evicted first. A save larger than the whole
budget, or one that cannot fit because every row is in use, is
dropped and counted in `saves_dropped`. An invalid value stops the
application at startup.

### Save-policy gates

See the [caching guide](caching.md#save-policy-gates) for what each
threshold does. All are overridable per-model via the `policy` map.

### `evict_save_timeout_ms`

How long synchronous `evict` and `shutdown` saves wait for the
writer to finish before giving up. Defaults to 30 s. Bump for
8B-class models on slow disks.

### `session_resume_wait_ms`

When a `parent_key` is supplied and the cache sees a matching
in-flight finish save, it waits up to this long for the save to
publish before falling through to a cold prefill. 500 ms is enough
for SSD-backed deployments; bump if you observe back-to-back
multi-turn cold misses on slow storage.

### `fingerprint_mode`

How a model's fingerprint is derived from its GGUF file when the load
config has no `fingerprint` (default `gguf_chunked`):

- `gguf_chunked`: file size plus the first 64 MiB and the last 4 MiB.
  Constant cost.
- `safe`: SHA-256 of the whole file, about half a second per GB.
- `fast_unsafe`: absolute path, size and modification time.

See [Loading a model](loading.md#fingerprint_mode) for when to pick
which.

### `writer_max_concurrent`

Upper bound on cache saves written concurrently. Defaults to twice
the number of schedulers plus one.

### `cache_prefix_index`

Controls how the cache finds the longest rendered-byte prefix. The default
`lengths` hashes candidate prefix lengths. Set `{cache_prefix_index, radix}`
in the `erllama` application environment before starting the cache to index
rendered bytes separately for each model, quantization and context. This spends
additional memory on prompt bytes and tree nodes. It can reduce the cost of
misses when many checkpoint lengths are present. A hit still requires an exact
SHA-256 key and an available checkpoint.

### `chat_cache_size`

Number of per-model chat template handles kept in the LRU used by
`chat/3` and `chat_apply/3`. One entry per loaded model is enough;
the default 64 only matters with many models.

### `thinking_signing_key`

Binary key used to sign the signature attached to `{thinking_end,
Sig}` events so a client cannot forge a thinking block on a later
turn. Unset or `<<>>` disables signing.

### `native_log_level`

Forward llama.cpp / ggml native log lines into Erlang's `logger`
under the domain `[erllama, native]`. One of `none | error | warning
| info | debug`; default `warning` (quiet). `info` surfaces the full
model-load banner. Read once at application start by the
`erllama_log` receiver.

```erlang
application:set_env(erllama, native_log_level, info).
```

### `middleware`

Global middleware chain applied to every API call; see the
[middleware guide](middleware.md).

### `scheduler`

Configures the cache eviction scheduler (`erllama_scheduler`), which
evicts cache rows under memory pressure. See the [caching guide](caching.md#memory-pressure-driven-eviction).
`model_evictor` must name a loadable module exporting `evict_one/0`
(the `erllama_model_evictor` behaviour).

## Per-model options

Passed to `erllama:load_model/1,2`:

```erlang
#{
  backend           => erllama_model_llama,
  model_path        => "/path/to/x.gguf",
  model_opts        => #{n_gpu_layers => 99},
  context_opts      => #{
    n_ctx           => 4096,
    n_batch         => 512,
    n_seq_max       => 1,        %% > 1 lets the request scheduler batch requests
    flash_attn      => auto,     %% auto | boolean() | enabled | disabled
    type_k          => f16,      %% KV type for keys: auto | f16 | f32 | bf16
                                 %% | q4_0 | q5_0 | q5_1 | q8_0 | f8_e4m3
    type_v          => f16,      %% KV type for values, same set
    moe_cache_size  => 0,        %% device cache (bytes) for host-resident
                                 %% MoE experts; 0 disables [experimental]
    moe_cache_cpu_share => 0.0,  %% share of cache misses run on the CPU
    decode_budget_ms => 30000    %% per-step decode budget; 0 disables
  },
  fingerprint       => <<32 bytes>>,
  fingerprint_mode  => safe,
  quant_type        => q4_k_m,
  quant_bits        => 4,
  ctx_params_hash   => <<32 bytes>>,
  context_size      => 4096,
  tier_srv          => my_disk,
  tier              => disk,
  policy            => #{
    min_tokens             => 256,
    cold_min_tokens        => 256,
    cold_max_tokens        => 8192,
    continued_interval     => 256,
    boundary_trim_tokens   => 32,
    boundary_align_tokens  => 256,
    session_resume_wait_ms => 500,
    prefill_chunk_size     => 1024   %% per-tick prefill slice cap
  }
}
```

### `prefill_chunk_size`

Per-tick prefill slice cap. Default `max(64, n_batch div 4)`; pass
`infinity` to disable. Lives in the `policy` map for parity with
the save-policy gates but does not gate saving: it caps how many
tokens a single prefill row contributes to one `step_tick`, so a
long prompt is sliced across multiple ticks and concurrent decoders
keep making progress between chunks.

### `n_seq_max`

Maximum concurrent sequences. Belongs under `context_opts`, not the
`policy` map: it is a context shape, not a save-policy gate.
Default `1` (one request at a time). Set higher to let the request
scheduler co-batch several requests in one decode.

When `n_seq_max` is too low for the concurrent-session count, an
admission with no free seq blocks by default. Pass
`on_full => error` on `complete/3` / `stream/3` to fail fast with
`{error, seq_capacity}` instead, and size capacity up front with
`available_seqs` / `n_seq_max` from `model_info/1`.

### `decode_budget_ms`

Per-step wall-clock budget for a single `llama_decode`. Default
`30000`; `0` disables. A decode that exceeds it is aborted via the
context's ggml abort callback and returns `{error, decode_timeout}`,
so a wedged decode can never block the model process indefinitely.
The engine recovers in place (recreates the context, model stays
loaded) rather than cold-reloading. Recovery drops only the live
in-context KV cells and sticky-session pins; the tiered cache
(RAM/disk rows) persists, so a subsequent request still reuses
cached prefixes through the normal warm-restore lookup rather than
starting fully cold. The same callback honours `erllama:cancel/1`,
which interrupts an in-flight decode and surfaces
`{error, decode_aborted}`. A legitimate step is sub-second on a
loaded model, so the default only trips on a genuine wedge; lower it
if you want a tighter bound.

See [loading a model](loading.md) for the per-field walkthrough.

## Sampling reference

Per-request option keys mirroring the llama.cpp sampler surface.
Every key is optional; a stage is only added to the chain when its
key departs from the neutral default, so an empty option map is pure
greedy decoding.

| Key | Default | Stage |
|---|---|---|
| `temperature` | 0.0 | 0 or absent = greedy terminal; > 0 = temperature scaling + seeded sampling (`dist`). |
| `seed` | 0 | RNG seed for the sampling terminal (no-op under greedy). |
| `top_k` | off | Keep the k most likely tokens. |
| `top_p` | 1.0 | Nucleus sampling (< 1.0 enables). |
| `min_p` | 0.0 | Minimum relative probability (> 0 enables). |
| `typical_p` | 1.0 | Locally typical sampling (< 1.0 enables). |
| `top_n_sigma` | off | Keep tokens within n standard deviations of the max logit (> 0 enables). |
| `xtc_probability` / `xtc_threshold` | 0.0 / 0.1 | XTC: with probability p, cut the most-likely tokens above the threshold. |
| `dynatemp_range` / `dynatemp_exponent` | 0.0 / 1.0 | Dynamic temperature (entropy-scaled) around `temperature`. |
| `min_keep` | 1 | Floor on candidates kept by top_p / min_p / typical_p / xtc. |
| `repetition_penalty` | 1.0 | Classic repetition penalty (with `penalty_last_n`, default 64). |
| `frequency_penalty` / `presence_penalty` | 0.0 | OpenAI-style penalties, same window. |
| `dry_multiplier` | 0.0 | DRY anti-repetition (> 0 enables) with `dry_base` 1.75, `dry_allowed_length` 2, `dry_penalty_last_n` 64, `dry_sequence_breakers` (default `["\n", ":", "\"", "*"]`). |
| `mirostat` | 0 | `1` or `2` replaces every truncation stage with the mirostat controller (`mirostat_tau` 5.0, `mirostat_eta` 0.1) on top of `temperature`. |
| `logit_bias` | [] | `[{TokenId, Bias}]` added to the logits before anything else. |
| `ignore_eos` | false | Bias every end-of-generation token to -inf (generation runs to `response_tokens`). |
| `infill` | false | llama.cpp's FIM-oriented final filter; combine with the `fim_*` ids from `erllama:vocab_info/1`. |
| `grammar` (+ lazy keys) | off | GBNF constraint; see the tool-calls guide. |
| `logprobs` | 0 | 1..32: report each token's full-vocab logprob and top-N alternatives as `{logprobs, _}` stream events / the `logprobs` result key. Computed on the raw model distribution, before any sampler stage. |

Chain order (llama.cpp's): grammar -> logit_bias -> penalties -> dry
-> top_n_sigma -> top_k -> typical_p -> top_p -> min_p -> xtc ->
infill -> temperature -> dist. With `mirostat => 1 | 2` the middle
stages are skipped entirely, as upstream does.

## Speculation

The per-request `speculative` option enables draft-model-free ngram
speculation (see [generating text](generation.md#speculative-decoding)
for usage). It is a decode strategy, not a sampler stage: output is
unchanged, only latency improves. `speculative => #{type => mtp,
n_max => 2}` drafts with an MTP head instead (experimental): load the
head with the model as `draft_model` (a GGUF path) and, optionally,
`draft_model_opts` (its load options; `load_mtp => true` is always
set).

For DeepSeek V4 Flash 0731, set `draft_model` to its matching, standalone
DSpark GGUF. In the server's tensor-parallel model entry, set
`group.draft_model` to a local path on rank 0. If the head shares its
embedding and output tensors with the target, assemble the standalone file
from the repository root before loading it:

```sh
python3 bench/reports/2026-11-25-deepseek-dspark/probe/weights.py head.gguf target.gguf head-standalone.gguf
```

Prefix checkpoints carry the target KV and the head's per-sequence state.
Changing the head starts a separate cache namespace. A lone greedy request with thinking off
can then draft up to two guesses per round. Set `speculative => false`
on a request to decode ordinarily, or `#{type => dspark, n_max => 1}`
to cap the round at one guess. Concurrent requests share ordinary decode
steps. A remaining eligible request can draft again once it is alone.
The target verifies the guesses in a batch. In the two-GB10 trial, both
cold replies diverged from ordinary one-token greedy decoding. Use
`speculative => false` when you need the ordinary decode path.

| Key | Default | Meaning |
|---|---|---|
| `n_match` | 24 | Ngram only. Token window hashed for the lookup. Smaller windows draft more but mispredict more. |
| `n_max` | 64 (ngram), 2 (MTP) | Cap on drafted tokens per verify tick (also bounded by `n_batch` and the remaining `response_tokens`). MTP accepts at most 16. |
| `n_min` | 48 | Ngram only. Drafts shorter than this are discarded rather than verified. |

The MTP map takes only `type` and `n_max`; any other key, or an
`n_max` above 16, fails the request with
`{error, {invalid_option, speculative, _}}`.

The speculator is one shared table per model, sized 16 MiB,
created on the first speculative request and reused while requests
carry the same config.

Speculation is silently skipped, with the request decoding
normally, when:

- the request drafts with ngram and other requests are active on the
  same model (it resumes when the request is alone again);
- the model family is recurrent or hybrid (their memories refuse
  the partial KV rollback a draft miss needs), unless the request
  drafts with MTP and the context keeps `n_rs_seq >= n_max`
  recurrent-state snapshots;
- the request drafts with MTP and does not sample greedily
  (`temperature` above 0, or a `grammar`);
- the request sets `thinking => enabled` or `logprobs`;
- the backend does not support it (the stub does; a llama model
  with thinking markers configured does not).

### MTP rounds with several requests

MTP drafting goes on while other requests are active: one decode a
tick verifies every request's next token together with the guesses of
those that draft. A tick runs this way only when all of these hold;
otherwise it runs the ordinary co-batched step, with no drafts, for
every request:

- between 2 and 16 requests are active on the model;
- every active request is decoding: none is still reading its prompt,
  none has media still to prefill, none asks for `logprobs`;
- at least one request drafts.

The draft of each request shrinks to
`min(n_max, n_batch div N - 1)` tokens, where `N` is the number of
active requests, so the shared decode fits in one batch; with no room
for one guess, the tick runs the ordinary step. A request that cannot
draft (not greedy) joins with no guess and the others keep drafting.

### Speculation stats

Requests that enabled the option report
`speculative => #{drafted => N, accepted => N, rounds => N}` on the
result / done stats either way (`rounds`: the ticks it drafted in), so
you can see whether drafts are landing.

## Inspecting effective config

```erlang
1> application:get_env(erllama, scheduler).
{ok, #{enabled => true, ...}}

2> erllama_scheduler:status().
#{enabled => true, pressure_source => system, ...}

3> erllama_cache:info().
#{tiers => [#{name => erllama_cache_ram, backend => ram, ...}, ...],
  entries => 12,
  bytes => #{ram => 12582912, ram_file => 0, disk => 805306368}}

4> erllama:model_info(<<"chat">>).
{ok, #{id => <<"chat">>, status => idle, context_size => 8192,
       quant_type => q4_k_m, tier => disk, n_seq_max => 4, ...}}
```
