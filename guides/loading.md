# Loading a model

erllama serves one or more loaded models concurrently. Each loaded
model is a supervised `gen_statem` that owns a single
`llama_context*`, sits behind a registered name, and shares the
process-wide KV cache with every other model.

This guide walks through the load call and every option that
matters in practice.

## The minimal call

```erlang
1> {ok, _}  = application:ensure_all_started(erllama).
2> {ok, Bin} = file:read_file("/srv/models/tinyllama-1.1b-chat.Q4_K_M.gguf").
3> {ok, M} = erllama:load_model(#{
       model_path  => "/srv/models/tinyllama-1.1b-chat.Q4_K_M.gguf",
       fingerprint => crypto:hash(sha256, Bin)
   }).
{ok, <<"erllama_model_2375">>}
```

That is enough to run a completion. erllama fills in the cache
parameters from the application defaults; with no `tier`/`tier_srv`
override the model writes to the RAM tier (the only one started by
default).

`M` is a binary model id. Use it for every subsequent call:
`erllama:complete(M, ...)`, `erllama:unload(M)`, etc. Pick the id
yourself with `model_id => <<"chat">>` in the map or with
`load_model/2`.

The config is validated before the model process starts:

```erlang
4> erllama:load_model(#{}).
{error, {missing_config, model_path}}
5> erllama:load_model(#{model_path => "/no/such.gguf"}).
{error, {invalid_config, model_path, "/no/such.gguf"}}
6> erllama:load_model(#{model_path => Path, context_opts => #{n_ctxx => 1}}).
{error, {unknown_option, {context_opts, n_ctxx}}}
```

## The full option map

```erlang
#{
  model_id          => <<"chat">>,
  backend           => erllama_model_llama,
  model_path        => "/srv/models/llama-3.1-8b-instruct.Q4_K_M.gguf",
  model_opts        => #{n_gpu_layers => 99, use_mmap => true},
  context_opts      => #{n_ctx => 8192, n_batch => 4096, n_threads => 8},
  fingerprint       => Fp,
  fingerprint_mode  => safe,
  quant_type        => q4_k_m,
  quant_bits        => 4,
  ctx_params_hash   => HashOfCtxParams,
  context_size      => 8192,
  tier_srv          => my_disk,
  tier              => disk,
  policy            => #{ ... },
  early_stream_token => false,
  thinking_markers  => #{start => <<"<think>">>, 'end' => <<"</think>">>}
}
```

### `backend`

Module implementing the `erllama_model_backend` behaviour. Two
shipped today:

- `erllama_model_llama` (default): the llama.cpp backend.
- `erllama_model_stub`: a deterministic backend with no NIF and no
  GGUF, for testing your own code against the API. It needs no
  `model_path`.

### `model_path`

Absolute path to a GGUF file. The model layer hands it to llama.cpp
verbatim; relative paths work too but are resolved against the BEAM's
current working directory, which is rarely what you want under a
release.

### `model_opts`

Pass-through to `llama_model_default_params()`. The fields that
matter day-to-day:

| Key | Default | Notes |
|---|---|---|
| `n_gpu_layers` | 0 | Number of transformer layers offloaded to GPU. Set high enough to cover the model on Metal/CUDA boxes. 99 effectively means "all". |
| `split_mode` | `layer` | Multi-GPU split policy. `none` keeps the model on `main_gpu`, `layer` slices by layer range, `row` slices each tensor row-wise (deprecated upstream), `tensor` splits individual tensors (experimental upstream; needs flash attention and `f16`/`bf16`/`f32` KV types, llama.cpp rejects the context otherwise). A bad atom raises `badarg`. |
| `main_gpu` | 0 | GPU index when `split_mode = none`, or the device that holds non-split tensors otherwise. |
| `tensor_split` | `[]` | Per-device proportions when splitting. Up to 16 floats (the vendored llama.cpp's `llama_max_devices()`); shorter lists zero-fill. |
| `load_mode` | `auto` | How weights are brought in: `auto` (llama.cpp picks), `none` (read into RAM), `mmap`, `mlock`, `mmap_mlock`, `direct_io`. |
| `use_mmap` | true | Sugar for `load_mode`: with `use_mlock` they map onto `mmap`, `mlock`, `mmap_mlock` or `none`. Ignored when `load_mode` is set. |
| `use_mlock` | false | `mlock(2)` the model pages so they are never paged out; see `use_mmap`. |
| `vocab_only` | false | Open the file but skip weight loading. Tokenizer-only mode. |
| `devices` | all | Explicit offload devices: a list of device-name binaries from `erllama:list_devices/0` (`[<<"MTL0">>]`, `[<<"CUDA0">>, <<"CUDA1">>]`), or `none` for zero offload. Unknown names return `{error, {unknown_device, Name}}`; the CPU device is rejected (use `none`). |
| `cpu_moe` | off | MoE expert tensors to CPU: `true` keeps all expert FFN tensors in host memory (frees most of the VRAM a MoE model needs), `N` moves only the first N blocks. No-op on dense models. |
| `tensor_buft_overrides` | [] | `[{RegexBin, cpu \| DeviceNameBin}]`: place tensors whose names match the regex on the CPU buffer or a named device's buffer. First match wins; up to 4096 entries. `cpu_moe` is sugar over this. |
| `fit` | off | Auto-fit: `true` or `#{margin_mib => M \| [M0, M1, ...], n_ctx => auto, min_ctx => N}`. See below. |

### Devices, MoE offload and auto-fit

Discover what the machine has before choosing:

```erlang
{ok, Devs} = erllama:list_devices(),
[#{name := <<"MTL0">>, type := gpu, free_b := Free} | _] =
    [D || D <- Devs, maps:get(type, D) =/= cpu].
```

Each entry carries `name`, `description`, `type`
(`cpu | gpu | igpu | accel | meta`), `free_b` / `total_b`,
`device_id` (PCI id, `undefined` when the backend reports none) and
a `caps` map. The `name` binaries are what `devices` and
`tensor_buft_overrides` accept.

Pin a model to specific devices, or run a MoE model with its expert
tensors in host memory:

```erlang
{ok, M} = erllama:load_model(<<"big-moe">>, #{
    model_path => Path,
    model_opts => #{devices => [<<"CUDA0">>], cpu_moe => true}
}).
```

With the experts in host memory, `moe_cache_size` in `context_opts`
keeps the recently used ones in a device buffer of that many bytes,
split across devices like the layers. `moe_cache_cpu_share` (0.0 to
1.0, default 0) computes that share of the cache misses on the CPU
instead of uploading the experts. Both are experimental in llama.cpp.
The cache needs a MoE model, a GPU backend and room for the experts
of one token; otherwise the load fails with `{error, context_failed}`.

```erlang
{ok, M} = erllama:load_model(<<"big-moe">>, #{
    model_path => Path,
    model_opts => #{devices => [<<"MTL0">>], cpu_moe => true},
    context_opts => #{moe_cache_size => 8 * 1024 * 1024 * 1024}
}).
```

`fit => true` measures the model against the free memory on each
device (leaving a 1 GiB margin by default, `margin_mib` to change
it) and picks `n_gpu_layers`, the multi-GPU `tensor_split`, and
partial-layer overrides automatically. It only touches parameters
you left at their defaults, so it is rejected up front when combined
with `n_gpu_layers`, `tensor_split`, `cpu_moe`,
`tensor_buft_overrides`, `vocab_only`, or `split_mode` `tensor` /
`row`. With `n_ctx => auto` the fit also chooses the context size
(never below `min_ctx`, default 4096) instead of measuring against
`context_opts.n_ctx`. The chosen values are reported on
`erllama:model_info/1` under `fit`:

```erlang
{ok, M2} = erllama:load_model(<<"fitted">>, #{
    model_path => Path,
    model_opts => #{fit => #{margin_mib => 2048}}
}),
#{fit := #{fit := ok, n_gpu_layers := NGL}} = erllama:model_info(M2).
```

A fit that finds no fitting allocation reports `fit => failed` and
the load proceeds with llama.cpp's defaults (upstream behavior).
Note `cpu_moe` and manual overrides make `vram_estimate_b`
(`model_info/1`) overstate: the estimate is layer-based and does not
subtract tensors moved to host memory.

### `context_opts`

Pass-through to `llama_context_default_params()`.

| Key | Default | Notes |
|---|---|---|
| `n_ctx` | 2048 | Maximum context length the model will accept. Caching is keyed on this. Setting it higher than the model trained on will silently degrade quality past the training horizon. |
| `n_batch` | 512 | Maximum tokens fed to a single `llama_decode` call. Bigger values prefill faster but use more VRAM/RAM. 4096 is a sane upper bound for 8B-class models on a 24 GB GPU. |
| `n_ubatch` | n_batch | Micro-batch size. Usually leave equal to `n_batch`. |
| `n_seq_max` | 1 | Maximum concurrent sequences. The default keeps single-tenant behaviour bit-for-bit; set `> 1` to opt into the multi-tenant scheduler so up to N requests prefill and decode concurrently through one `llama_decode` per tick. Capped at 256. |
| `n_rs_seq` | 0 (1 on recurrent/hybrid) | Recurrent-state rollback snapshots per sequence; only meaningful on recurrent / hybrid models (see Model families below). erllama defaults it to 1 for those families so warm cache hits work where the arch supports rollback; llama.cpp clamps it to 0 elsewhere. |
| `n_threads` | hw_concurrency | CPU threads for prompt eval. |
| `n_threads_batch` | n_threads | CPU threads for batch eval. |
| `flash_attn` | `auto` | `true` enables, `false` disables, `auto` lets llama.cpp decide based on the build and model. |
| `type_k` | `f16` | KV cache element type for keys. One of `f16`, `f32`, `bf16`, `q4_0`, `q5_0`, `q5_1`, `q8_0`. Quantised KV trades a bit of quality for roughly 2x cache footprint reduction. |
| `type_v` | `f16` | KV cache element type for values. Same atom set as `type_k`. |
| `kv_unified` | false | Share one KV buffer across sequences. erllama sets it for `n_seq_max > 1` so every sequence can use the full context. |
| `embeddings` | false | Open the context in embeddings mode, for a dedicated embedding model. A generation model can still call `embed/2` and `embed_batch/2` while idle; see [embeddings](embeddings.md). |
| `offload_kqv` | true | Keep the KV cache on the GPU when layers are offloaded. |
| `decode_budget_ms` | 30000 | Bound on one `llama_decode` call; a stalled decode fails the request with `decode_timeout` instead of hanging the model. |

### `fingerprint`

A 32-byte value that identifies the model file. Every cache key
includes it, so a hit is bound to the GGUF that produced it; if you
replace the model on disk, old cache rows are no longer addressable
and age out through eviction.

You normally leave it out: erllama derives it from the file at load
time, as set by `fingerprint_mode`. Pass it yourself when you already
know the file's hash, for example from your model registry:

```erlang
{ok, Bin} = file:read_file(Path),
Fp = crypto:hash(sha256, Bin).   %% the same value `safe` derives
```

### `fingerprint_mode`

How the fingerprint is derived when you don't pass `fingerprint`:

- `gguf_chunked` (default): SHA-256 of the file size, the first
  64 MiB (GGUF header, metadata, start of the weights) and the last
  4 MiB. Takes a few tens of milliseconds whatever the file size.
- `safe`: SHA-256 of the whole file, about half a second per GB.
  Equal to `crypto:hash(sha256, FileBytes)`.
- `fast_unsafe`: SHA-256 of the absolute path, size and modification
  time. No read at all; a file replaced in place with the same size
  and time keeps its fingerprint.

When you pass `fingerprint`, the mode is only recorded in each cache
file.

### `quant_type` and `quant_bits`

Identifies the quantisation byte-for-byte. Two models with the same
weights but different quant schemes have different cache rows.

You can leave both out with the llama.cpp backend: they are read from
the model file (`q4_k_m` and 4 for a Q4_K_M GGUF, for example) and
reported by `erllama:model_info/1`. A `quant_type` you pass wins over
the detected one.

### `ctx_params_hash`

A SHA-256 over the parts of `context_opts` that change KV layout -
typically `(n_ctx, n_batch)`. erllama treats two contexts with
different params as different cache namespaces.

```erlang
CtxHash = crypto:hash(sha256, term_to_binary({Nctx, Nbatch})).
```

With the llama.cpp backend you don't need to cover the KV layout
yourself: the llama.cpp build and the `type_k`, `type_v`,
`flash_attn`, `n_seq_max` and `kv_unified` context options are mixed
into your hash.

### `context_size`

Plain integer copy of `n_ctx`. The cache uses it for bounds checks.

### `tier_srv` and `tier`

Where saves go. The RAM tier (`erllama_cache_ram`, `tier => ram`) is
always on and is the default. For `ram_file` or `disk`, add a tier and
reference it by name:

```erlang
ok = erllama_cache:add_tier(#{name => my_disk, backend => disk,
                              root => "/var/lib/erllama/kvc"}),
{ok, M} = erllama:load_model(Config#{tier_srv => my_disk, tier => disk}).
```

Tiers can also be declared once in the application environment
(`tiers`, see the [configuration guide](configuration.md)) so they
start with the application. `load_model` checks that `tier_srv` is
running and that `tier` matches its backend, so a mismatch fails at
load time (`{error, {invalid_config, tier, disk}}`), not at the first
save.

For production deployments use the disk tier: it survives restarts
and is the cheapest place to keep warm state.

### `policy`

Optional per-model overrides of the cache save-policy gates. Any
keys you omit fall back to the application defaults declared in
`erllama.app.src` (`min_tokens`, `cold_min_tokens`,
`cold_max_tokens`, `continued_interval`, `boundary_trim_tokens`,
`boundary_align_tokens`, `session_resume_wait_ms`). See the
[caching guide](caching.md) for what each gate means. Pass an empty
map (or omit the key entirely) to use the defaults.

### `thinking_markers`

`#{start => binary(), 'end' => binary()}`: the byte markers that open
and close an extended-thinking block for models that emit one (for
example `<think>` / `</think>`). With markers set and `thinking =>
enabled` on the request, the text between them arrives as
`{thinking, Bin}` stream events instead of `{token, Bin}`. A llama
model with markers set does not run speculative decoding.

### `early_stream_token`

`true` samples the first token as soon as the last prompt slice is
ready, on the local llama.cpp and tensor-parallel backends, for
ordinary and MTP text streams. The next tick commits it to KV. The
default is `false`. See [streaming](generation.md#streaming) for what
a cancel between those ticks reports.

### `chat_template`

Jinja source (binary) used by `chat/3` and `chat_apply/3` instead of the
template stored in the GGUF. Use it for files that ship an outdated
template; llama.cpp keeps corrected ones under `models/templates/` in its
repository.

```erlang
{ok, Tmpl} = file:read_file("Qwen-Qwen2.5-7B-Instruct.jinja"),
{ok, M} = erllama:load_model(#{model_path => Path, chat_template => Tmpl}).
```

### `mmproj_path` and `mmproj_opts`

Multimodal projector GGUF for vision / audio input (libmtmd). The
projector is the companion `mmproj-*.gguf` shipped alongside
vision/audio models; with it loaded, chat messages accept image and
audio content parts and `stream/complete` accept the `media` option.
`mmproj_opts` tunes it: `use_gpu` (default true), `n_threads`,
`image_min_tokens`, `image_max_tokens`. `model_info/1` reports the
modalities under `mmproj`. See [multimodal](multimodal.md).

### `draft_model` and `draft_model_opts`

A GGUF path to a multi-token-prediction (MTP) head, for
`speculative => #{type => mtp}` requests (experimental), or to a
DSpark draft model, which drafts for eligible requests by default (see
[configuration](configuration.md#speculation)). The llama
backend loads it with every layer on the GPU (`n_gpu_layers => -1`
unless `draft_model_opts` says otherwise; `load_mtp => true` is always
set). If the head fails to load, the whole load fails.
See [speculative decoding](generation.md#drafting-with-an-mtp-head-experimental).

```erlang
{ok, M} = erllama:load_model(<<"glm">>, #{
    model_path => "GLM-5.3-Flash-Q4_K-00001-of-00002.gguf",
    draft_model => "mtp-GLM-5.3-Flash-Q8_0.gguf",
    context_opts => #{n_ctx => 4096, n_rs_seq => 2}
}).
```

### Split models (`tp_*`)

To split one model over several machines, you load it with
`backend => erllama_model_tp` and the `tp_worker`, `tp_followers`,
`tp_call_timeout` and `tp_kv_timeout` keys (experimental). See
[tensor parallelism](tensor-parallel.md) for building, forming the
ranks and loading.

### `model_id`

Explicit id for `load_model/1`; the same as calling `load_model/2`.
Loading an id that is in use returns `{error, already_loaded}`.

## Model families

`load_model` probes the GGUF once and reports what it found through
`model_info/1`: `arch` (the `general.architecture` string),
`n_ctx_train`, `n_params`, `n_embd`, `n_layer`, `n_swa`, `recurrent`
and `hybrid`. Use it when you need to know what kind of model you are
serving:

```erlang
{ok, Info} = erllama:model_info(M),
#{arch := Arch, recurrent := Recurrent} = Info.
```

What the family means for erllama:

- **Dense attention** (llama, qwen2, gemma, ...): every feature works
  as documented, including all warm-cache paths. Models with
  sliding-window attention layers (`n_swa > 0`, e.g. Gemma 3) behave
  the same.
- **Recurrent and hybrid** (mamba, rwkv, jamba, granite-hybrid,
  qwen3-next, lfm2, ...): part or all of the context lives in a
  compressed recurrent state instead of per-token KV cells, and that
  state cannot be partially rewound on most archs. Cache saves,
  restores and suffix prefills all work; the one operation that can
  fail is the exact-hit primer (dropping the last restored token to
  regenerate logits). Where the arch supports recurrent-state
  rollback, `n_rs_seq => 1` (the erllama default for these families)
  makes it succeed; elsewhere the engine falls back to a cold prefill
  and bumps the `restore_failed` counter, so results stay correct at
  the cost of the one reuse. Partial hits (extended prompts, the
  common agent case) stay warm on every family.
- **Encoder-decoder and diffusion** (T5, diffusion LMs): rejected at
  load with `{error, {unsupported_model, encoder_decoder | diffusion}}`;
  they need inference modes the engine does not drive.

## Load progress

Loading blocks for the duration of the GGUF read. Pass a pid to get
progress while it runs:

```erlang
{ok, M} = erllama:load_model(#{model_path => Path, progress_to => self()}),
%% receives {erllama_load_progress, ModelId, Progress} messages:
%% floats in [0.0, 1.0], non-decreasing, throttled to whole-percent
%% steps, ending with exactly 1.0.
```

The stub backend sends no progress messages.

## Forking a session

`erllama:fork_session/3` copies a sticky session's live KV into a new
session, so two branches share the prefill. See
[sessions](sessions.md) for the steps and the limits.

## Loading multiple models

`load_model/2` takes an explicit binary id and is idempotent against
`{already_started, _}`: calling it twice with the same id returns
`{error, already_loaded}` the second time. To run two distinct models
concurrently:

```erlang
{ok, _} = erllama:load_model(<<"tiny">>, TinyConfig).
{ok, _} = erllama:load_model(<<"big">>,  BigConfig).
{ok, #{reply := R}}  = erllama:complete(<<"tiny">>, <<"hello">>).
{ok, #{reply := R2}} = erllama:complete(<<"big">>,  <<"hello">>).
```

Both share one `erllama_cache` instance; cache rows are scoped by
fingerprint, so they never collide.

## Unloading

```erlang
ok = erllama:unload(M).
```

Saves the live context of every in-flight request (a `shutdown`
save, capped by `evict_save_timeout_ms`), then stops the model and
frees its context; those requests fail. Completed turns are already
saved by their `finish` saves. Stopping the erllama application does
the same for every loaded model.

## Common pitfalls

- **Passing the same fingerprint for two models.** The fingerprint is
  the cache namespace, so two models given the same value share cache
  rows. Leave it out and erllama derives a distinct one per file.
- **Changing the KV layout.** The cache key covers `ctx_params_hash`
  plus the context options that change the KV layout (`type_k`,
  `type_v`, `flash_attn`, `n_seq_max`, `kv_unified`). Change one of
  those and every cached prefix starts cold once. `n_ctx` alone does
  not change the key: a saved prefix restores into a larger context.
