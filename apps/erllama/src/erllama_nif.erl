%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% @doc
%% Single NIF entry module for erllama.
%%
%% v0.2 surface (post step 2b):
%%
%%   crc32c/1            CRC32C of an iodata, dirty CPU.
%%   fsync_dir/1         dir fsync (dirty IO).
%%   load_model/2        path + opts -> {ok, ModelRef} | {error, _}.
%%   free_model/1        eager release; resource also freed on GC.
%%   new_context/2       model + opts -> {ok, CtxRef} | {error, _}.
%%   free_context/1      eager release; resource also freed on GC.
%%   tokenize/3          model + text + opts -> [token_id()].
%%   kv_pack/3           ctx + tokens + n_tokens -> binary().
%%                       (Tokens/NTokens are informational; the in-
%%                       memory llama API saves whatever is currently
%%                       in the context's seq_id=0 KV cache. The model
%%                       layer prefills exactly the desired prefix
%%                       before calling.)
%%   kv_unpack/3         ctx + binary + seq_id -> ok | {error, _}.
%% @end
-module(erllama_nif).
-moduledoc false.

-export([
    crc32c/1,
    fsync_dir/1,
    load_model/2,
    free_model/1,
    new_context/2,
    free_context/1,
    request_abort/1,
    tokenize/3,
    detokenize/2,
    detokenize/3,
    prefill/2,
    decode_one/1,
    step/2,
    kv_format/0,
    kv_pack/3,
    kv_pack/4,
    kv_unpack/3,
    kv_seq_rm/4,
    kv_seq_cp/3,
    set_log_receiver/2,
    clear_log_receiver/0,
    apply_chat_template/2,
    embed/2,
    set_grammar/2,
    configure_sampler/2,
    clear_sampler/1,
    adapter_load/2,
    adapter_free/1,
    set_adapters/2,
    sampler_new/2,
    sampler_free/1,
    vram_info/0,
    list_devices/0,
    model_size/1,
    model_n_layer/1,
    model_family/1,
    vocab_info/1,
    grammar_cache_stats/1,
    forward_with_argmax/2,
    spec_new/1,
    spec_begin/3,
    spec_draft/4,
    spec_accept/3,
    spec_free/1,
    spec_step/4,
    draft_variant/1,
    mtp_new/3,
    mtp_step/5,
    mtp_step_counted/5,
    mtp_step_batch/4,
    mtp_stats/1,
    mtp_free/1,
    mtp_trace/2,
    mtmd_init/3,
    mtmd_free/1,
    mtmd_caps/1,
    mtmd_caps_file/1,
    media_prefill/6,
    chat_templates_init/2,
    chat_templates_apply/2,
    chat_parse/3,
    tp_caps/0,
    tp_open/5,
    tp_bootstrap_reply/3,
    tp_matvec/5,
    tp_reduce/2,
    tp_close/1,
    tp_bootstrap_selftest/5,
    tp_stats/1,
    tp_profile/2,
    tp_timings/2,
    tp_logits/2,
    tp_decode/2,
    tp_decode_seq/4,
    tp_nll/4,
    kv_seq_pos_max/2,
    ctx_diag/2,
    tp_follow/2,
    tp_send/2,
    tp_kv_pack/2,
    tp_kv_unpack/3
]).

-export_type([tp_rank_ref/0, tp_bridge_ref/0]).
-type tp_rank_ref() :: reference().
-type tp_bridge_ref() :: reference().

-export_type([chat_templates_ref/0, chat_params_ref/0]).
-type chat_templates_ref() :: reference().
-type chat_params_ref() :: reference().

-export_type([spec_ref/0, mtp_ref/0]).
-type spec_ref() :: reference().
-type mtp_ref() :: reference().

-export_type([mtmd_ref/0]).
-type mtmd_ref() :: reference().

-export_type([adapter_ref/0, sampler_ref/0]).

-on_load(init/0).

-export_type([model_ref/0, context_ref/0, token_id/0]).

-type model_ref() :: reference().
-type context_ref() :: reference().
-type adapter_ref() :: reference().
-type sampler_ref() :: reference().
-type token_id() :: integer().

-spec init() -> ok | {error, term()}.
init() ->
    PrivDir =
        case code:priv_dir(erllama) of
            {error, bad_name} ->
                EbinDir = filename:dirname(code:which(?MODULE)),
                filename:join(filename:dirname(EbinDir), "priv");
            Dir ->
                Dir
        end,
    SoName = filename:join(PrivDir, "erllama_nif"),
    erlang:load_nif(SoName, 0).

%% =============================================================================
%% Public API
%% =============================================================================

-spec crc32c(iodata()) -> non_neg_integer().
crc32c(Data) -> nif_crc32c(Data).

-spec fsync_dir(iodata()) -> ok | {error, atom()}.
fsync_dir(Path) -> nif_fsync_dir(Path).

-doc """
Load a GGUF model.

Recognised keys in `Opts` (all optional; defaults come from
`llama_model_default_params()`):

- `n_gpu_layers :: integer()`: number of layers offloaded to GPU.
- `main_gpu :: non_neg_integer()`: GPU index when `split_mode = none`.
- `split_mode :: none | layer | row | tensor`: how to split a model
  across multiple GPUs. Atom mapping: `none -> LLAMA_SPLIT_MODE_NONE`,
  `layer -> LLAMA_SPLIT_MODE_LAYER`, `row -> LLAMA_SPLIT_MODE_ROW`
  (deprecated upstream), `tensor -> LLAMA_SPLIT_MODE_TENSOR`
  (experimental upstream; needs flash attention and f16/bf16/f32 KV
  types, llama.cpp rejects the context otherwise).
- `tensor_split :: [float()]`: per-device proportions when splitting.
  Up to `llama_max_devices()` entries (16 in the vendored llama.cpp);
  shorter lists zero-fill the tail.
- `use_mmap, use_mlock, vocab_only :: boolean()`,
  `load_mode :: auto | none | mmap | mlock | mmap_mlock | direct_io`
  (the two booleans map onto it when it is absent).

A bad atom for `split_mode`, or a non-numeric entry in
`tensor_split`, raises `badarg`.
""".
-spec load_model(iodata(), map()) ->
    {ok, model_ref()} | {ok, model_ref(), map()} | {error, term()}.
load_model(Path, Opts) when is_map(Opts) -> nif_load_model(Path, Opts).

%% All registered backend devices with names, memory, and caps. The
%% `name` binaries are what `model_opts.devices` and the device side
%% of `tensor_buft_overrides` accept.
-spec list_devices() -> {ok, [map()]} | {error, atom()}.
list_devices() -> nif_list_devices().

-spec free_model(model_ref()) -> ok.
free_model(Model) -> nif_free_model(Model).

-doc """
Build a new inference context against a loaded model.

Recognised keys in `Opts` (all optional; defaults come from
`llama_context_default_params()`):

- `n_ctx, n_batch, n_ubatch, n_seq_max :: pos_integer()`.
- `n_rs_seq :: non_neg_integer()`: recurrent-state rollback
  snapshots per sequence (recurrent / hybrid archs only; default 0
  = no rollback; experimental upstream). With `1`, archs that
  support recurrent-state rollback accept the single-token partial
  `kv_seq_rm/4` the warm-restore primer issues.
- `n_threads, n_threads_batch :: pos_integer()`.
- `embeddings, offload_kqv :: boolean()`.
- `flash_attn :: boolean() | auto`: `true` enables, `false`
  disables, `auto` lets llama.cpp decide based on the build and
  model. Maps to `enum llama_flash_attn_type`.
- `type_k, type_v :: f16 | f32 | bf16 | q4_0 | q5_0 | q5_1 | q8_0`:
  KV cache element type for keys and values. Maps to
  `GGML_TYPE_*`.
- `decode_budget_ms :: non_neg_integer()`: per-step wall-clock
  budget (default 30000; 0 disables). A `decode`/`step`/`embed` call
  that exceeds it is aborted via the context's ggml abort callback
  and returns `{error, decode_timeout}` instead of blocking
  indefinitely. The same callback honours `request_abort/1`, which
  returns `{error, decode_aborted}`.

A bad atom for any of `flash_attn`, `type_k`, or `type_v` raises
`badarg`.
""".
-spec new_context(model_ref(), map()) -> {ok, context_ref()} | {error, atom()}.
new_context(Model, Opts) when is_map(Opts) -> nif_new_context(Model, Opts).

-spec free_context(context_ref()) -> ok.
free_context(Ctx) -> nif_free_context(Ctx).

%% Request that the in-flight decode on this context abort. Sets an
%% atomic flag the per-context abort callback checks during compute;
%% the running `llama_decode` returns early and the owning NIF maps it
%% to `{error, decode_aborted}`. Runs on a regular scheduler and never
%% locks the context mutex, so it stays callable while a decode is
%% wedged holding that mutex. No-op effect if no decode is running
%% (the flag is cleared before the next decode).
-spec request_abort(context_ref()) -> ok | {error, atom()}.
request_abort(Ctx) -> nif_request_abort(Ctx).

-spec tokenize(model_ref(), iodata(), map()) -> [token_id()] | {error, atom()}.
tokenize(Model, Text, Opts) when is_map(Opts) -> nif_tokenize(Model, Text, Opts).

-spec detokenize(model_ref(), [token_id()]) -> binary() | {error, atom()}.
detokenize(Model, Tokens) -> nif_detokenize(Model, Tokens).

%% Options-aware detokenize backed by `llama_detokenize`:
%% `remove_special` strips a leading BOS / trailing EOS when the model
%% is configured to add them; `unparse_special` renders special /
%% control tokens into the output (the arity-2 form drops them). The
%% arity-2 form keeps its own per-token code path: the cache byte-keys
%% are computed over its output and must stay byte-identical.
-spec detokenize(model_ref(), [token_id()], map()) ->
    binary() | {error, atom()}.
detokenize(Model, Tokens, Opts) when is_map(Opts) ->
    nif_detokenize(Model, Tokens, Opts).

-spec prefill(context_ref(), [token_id()]) -> ok | {error, term()}.
prefill(Ctx, Tokens) -> nif_prefill(Ctx, Tokens).

-spec decode_one(context_ref()) ->
    {ok, token_id()} | {eog, token_id()} | {error, term()}.
decode_one(Ctx) -> nif_decode_one(Ctx).

-doc """
Multi-sequence batched decode.

Each tick is exactly one `llama_decode` call that mixes prefill and
decode rows freely (SARATHI-style co-batching). The order matters:
prefill rows decode their slice without sampling and leave logits
on the last slice token for the NEXT tick to sample from. Decode
rows sample from the previous tick's logits BEFORE the new batch
is built, so the token returned to the caller is the same token
that lands in KV by the time the call returns. A final
`{prefill, Tokens, SamplerRef}` samples the new logits and returns
the token without ingesting it. Ingest it once on the next tick using
`{prefill, [Token]}` before saving any checkpoint that includes it.

Each `SeqId` must be `0 <= SeqId < n_seq_max` of the context, as for
every function here taking a sequence id; another id is a bad argument.
Each `SamplerRef` must have been built via `sampler_new/2` against
this same `CtxRef`.

Errors:
- `{error, no_logits}`: a decode row's seq has `last_logits_idx =
  -1`, i.e. no prefill has run for that seq since the context was
  built or since the last `kv_unpack` / `kv_seq_rm`. The caller
  must issue a prefill row for that seq first.
- `{error, batch_overflow}`: the total slice length exceeds the
  context's `n_batch`. A budget-aware request scheduler should shrink the
  prefill slices and retry.
- `{error, released}`: the context or one of the samplers has
  been explicitly freed.
- `{error, exception}`: `llama_decode` or `llama_sampler_sample`
  threw across the C ABI; the context's `decode_ready` flag is
  cleared and the gen_statem owning it is expected to stop.
- `{error, decode_timeout}`: the decode exceeded the context's
  `decode_budget_ms` and was aborted. The engine recovers the
  context in place rather than stopping.
- `{error, decode_aborted}`: an external `request_abort/1` fired
  during the decode (e.g. a `cancel/1` mid-decode). Same in-place
  recovery as `decode_timeout`.
- `{error, {decode_failed, Rc}}`: `llama_decode` returned a
  non-zero code `Rc` for a non-timeout, non-abort reason.

Logprobs: a sampler built with `logprobs => N` (N > 0) turns its
decode results into 4-tuples `{token, Token, Eog, {SampledLogprob,
[{TokenId, Logprob}, ...]}}`: the sampled token's full-vocab
log-softmax logprob plus the top-N ids/logprobs, descending.
""".
-spec step(
    context_ref(),
    [
        {
            non_neg_integer(),
            {prefill, [token_id()]}
            | {prefill, [token_id()], sampler_ref()}
            | {decode, sampler_ref()}
        }
    ]
) ->
    {ok, [
        {
            non_neg_integer(),
            prefilled
            | {token, token_id(), 0 | 1}
            | {token, token_id(), 0 | 1, {float(), [{token_id(), float()}]}}
        }
    ]}
    | {error, atom() | {decode_failed, integer()}}.
step(Ctx, Ops) when is_list(Ops) -> nif_step(Ctx, Ops).

%% Identifier of the KV state layout kv_pack produces: the vendored
%% llama.cpp tag and its state-seq format version, for example
%% `<<"llama.cpp/v1.1.0/seq-v4">>'.
-spec kv_format() -> binary().
kv_format() -> nif_kv_format().

-spec kv_pack(context_ref(), [token_id()], non_neg_integer()) ->
    binary() | {error, atom()}.
kv_pack(Ctx, Tokens, NTokens) -> nif_kv_pack(Ctx, Tokens, NTokens).

%% Seq-aware kv_pack. Extract the KV state for a specific seq_id.
%% Used by multi-sequence batching (v0.2+); existing v0.1 callers
%% stay on the 3-arity which defaults to seq_id=0.
-spec kv_pack(context_ref(), [token_id()], non_neg_integer(), non_neg_integer()) ->
    binary() | {error, atom()}.
kv_pack(Ctx, Tokens, NTokens, SeqId) when is_integer(SeqId), SeqId >= 0 ->
    nif_kv_pack(Ctx, Tokens, NTokens, SeqId).

-spec kv_unpack(context_ref(), binary(), non_neg_integer()) ->
    ok | {error, atom()}.
kv_unpack(Ctx, Bin, SeqId) -> nif_kv_unpack(Ctx, Bin, SeqId).

%% Remove KV cells in [P0, P1) from sequence SeqId. Use P1 = -1 for
%% "to infinity". Required after kv_unpack to drop the last cell so
%% the corresponding token can be re-prefilled to regenerate logits.
-spec kv_seq_rm(context_ref(), integer(), integer(), integer()) ->
    ok | {error, atom()}.
kv_seq_rm(Ctx, SeqId, P0, P1) -> nif_kv_seq_rm(Ctx, SeqId, P0, P1).

%% Copy the FULL sequence SrcSeq into DstSeq (session fork). The
%% underlying llama_memory_seq_cp is void with several silent no-op
%% paths, so the NIF verifies pos_max(dst) == pos_max(src) and maps a
%% mismatch to `{error, seq_cp_failed}` (destination wiped). The copy
%% carries no logits: the destination must prefill a suffix before it
%% can sample, exactly like a freshly kv_unpack'ed seq.
-spec kv_seq_cp(context_ref(), non_neg_integer(), non_neg_integer()) ->
    ok | {error, atom()}.
kv_seq_cp(Ctx, SrcSeq, DstSeq) -> nif_kv_seq_cp(Ctx, SrcSeq, DstSeq).

%% Register `Pid` to receive forwarded native llama.cpp / ggml log
%% lines as `{llama_log, LevelInt, TextBin}` messages (ggml levels:
%% debug 1, info 2, warn 3, error 4; CONT fragments are dropped in
%% C). Used by the `erllama_log` server; one receiver per node.
-spec set_log_receiver(pid(), 1..4) -> ok.
set_log_receiver(Pid, MinLevel) when
    is_pid(Pid), is_integer(MinLevel), MinLevel >= 1, MinLevel =< 4
->
    nif_set_log_receiver(Pid, MinLevel).

-spec clear_log_receiver() -> ok.
clear_log_receiver() ->
    nif_clear_log_receiver().

%% Render a normalised chat request through the model's chat template
%% (read from GGUF metadata) and tokenise the result. Request is a map
%% with `messages`, optional `system`, optional `tools`. Returns a
%% list of token ids on success.
-spec apply_chat_template(model_ref(), map()) ->
    {ok, [token_id()]} | {error, atom()}.
apply_chat_template(Model, Request) when is_map(Request) ->
    nif_apply_chat_template(Model, Request).

%% Decode a token list and read the per-sequence pooled embedding
%% vector. The tokens are decoded alone on sequence 0 from position 0,
%% so sequence 0 must be empty (`{error, busy}` otherwise); their cells
%% are removed afterwards and the context's `embeddings` option is
%% restored. Every sequence must decode again before it samples.
-spec embed(context_ref(), [token_id()]) ->
    {ok, [float()]} | {error, atom()}.
embed(Ctx, Tokens) when is_list(Tokens) ->
    nif_embed(Ctx, Tokens).

%% Install a GBNF grammar on the context's sampler. Subsequent
%% `decode_one/1` calls sample only tokens that keep the output on a
%% valid grammar path. Use `clear_sampler/1` to drop the grammar
%% (returns the context to greedy sampling on the next decode).
%%
%% Equivalent to `configure_sampler(Ctx, #{grammar => Grammar})`.
-spec set_grammar(context_ref(), binary()) -> ok | {error, atom()}.
set_grammar(Ctx, Grammar) when is_binary(Grammar) ->
    nif_set_grammar(Ctx, Grammar).

%% Build the sampler chain in one shot from a config map. Recognised
%% keys (all optional):
%%
%%   grammar             :: binary()           %% GBNF source
%%   repetition_penalty  :: float()            %% > 1.0 penalises repeats
%%   top_k               :: non_neg_integer()
%%   top_p               :: float()            %% (0, 1]
%%   min_p               :: float()            %% (0, 1]
%%   temperature         :: float()            %% 0.0 == greedy
%%   seed                :: non_neg_integer()  %% honoured only with temperature > 0
%%
%% Stages are appended in a deterministic order:
%% grammar -> repetition_penalty -> top_k -> top_p -> min_p ->
%% (temperature > 0 ? temp -> dist(seed) : greedy).
%%
%% Replaces any previously configured chain on the context atomically.
-spec configure_sampler(context_ref(), map()) -> ok | {error, atom()}.
configure_sampler(Ctx, Cfg) when is_map(Cfg) ->
    nif_configure_sampler(Ctx, Cfg).

-spec clear_sampler(context_ref()) -> ok.
clear_sampler(Ctx) ->
    nif_clear_sampler(Ctx).

%% Load a LoRA adapter from a GGUF file. Bound to the model: the
%% adapter is freed when the model is, or earlier on
%% `adapter_free/1`. The model is keep-referenced by the adapter
%% resource so `free_model/1` returns `{ok, deferred}` until all
%% attached adapters are dropped.
-spec adapter_load(model_ref(), iodata()) ->
    {ok, adapter_ref()} | {error, atom()}.
adapter_load(Model, Path) ->
    nif_adapter_load(Model, Path).

%% Explicit free. Idempotent: a second call returns
%% `{error, released}`. The implicit destructor handles the case
%% where the user drops the reference without calling free.
-spec adapter_free(adapter_ref()) -> ok | {error, atom()}.
adapter_free(Adapter) ->
    nif_adapter_free(Adapter).

%% Install a list of {adapter_ref(), Scale} pairs on the context.
%% Replaces any previously installed set; passing [] detaches
%% everything.
-spec set_adapters(context_ref(), [{adapter_ref(), float()}]) ->
    ok | {error, atom()}.
set_adapters(Ctx, Adapters) when is_list(Adapters) ->
    nif_set_adapters(Ctx, Adapters).

%% Build a standalone sampler chain from the same config map
%% configure_sampler/2 accepts. Holds a keep-reference on the
%% context so the context stays alive at least as long as the
%% sampler. v0.1 callers don't need this - it's the building block
%% for multi-seq batching coming in v0.2 (one sampler per request).
-spec sampler_new(context_ref(), map()) ->
    {ok, sampler_ref()} | {error, atom()}.
sampler_new(Ctx, Cfg) when is_map(Cfg) ->
    nif_sampler_new(Ctx, Cfg).

%% Explicit free. Idempotent: a second call returns
%% `{error, released}`. The implicit destructor handles unfreed
%% samplers when the resource is garbage-collected.
-spec sampler_free(sampler_ref()) -> ok | {error, atom()}.
sampler_free(Sampler) ->
    nif_sampler_free(Sampler).

%% Walk every loaded ggml backend and sum free / total memory across
%% non-CPU devices (GPU, integrated GPU, accelerator). Returns
%% `{error, no_gpu}` on a CPU-only build (no faked numbers). Used by
%% the cluster scheduler for bin-packing model placement.
-spec vram_info() ->
    {ok, #{
        total_b := non_neg_integer(),
        free_b := non_neg_integer(),
        used_b := non_neg_integer()
    }}
    | {error, atom()}.
vram_info() ->
    nif_vram_info().

%% Total byte size of the loaded model on disk. Used to derive
%% vram_estimate_b for list_models metadata. 0 on exception.
-spec model_size(model_ref()) -> non_neg_integer() | {error, atom()}.
model_size(Model) ->
    nif_model_size(Model).

%% Total layer count of the loaded model. Used together with
%% n_gpu_layers to compute the offload fraction for vram_estimate_b.
-spec model_n_layer(model_ref()) -> non_neg_integer() | {error, atom()}.
model_n_layer(Model) ->
    nif_model_n_layer(Model).

%% Family / GGUF metadata probe over the loaded model. One read-only
%% pass; the model layer calls it once at load time to pick its
%% cache-restore strategy and to surface the family in model_info/1.
%% `arch` / `name` come from GGUF metadata (`general.architecture` /
%% `general.name`; empty binary when the key is missing), `desc` is
%% llama.cpp's one-line description, `ftype` is the raw `llama_ftype`
%% enum value (-1 when unavailable). `n_swa` > 0 means sliding-window
%% attention layers are present (iSWA cache).
-spec model_family(model_ref()) ->
    #{
        arch := binary(),
        name := binary(),
        desc := binary(),
        n_ctx_train := integer(),
        n_params := non_neg_integer(),
        n_embd := integer(),
        n_layer := integer(),
        n_head := integer(),
        n_swa := integer(),
        recurrent := boolean(),
        hybrid := boolean(),
        diffusion := boolean(),
        has_encoder := boolean(),
        has_decoder := boolean(),
        ftype := integer()
    }
    | {error, atom()}.
model_family(Model) ->
    nif_model_family(Model).

%% Vocab / special-token probe over the loaded model. Token keys are
%% integers, or `undefined` when the model has no such token (the
%% llama getters return LLAMA_TOKEN_NULL). The fim_* tokens are the
%% fill-in-the-middle markers used for infill prompts
%% (fim_pre ++ Prefix ++ fim_suf ++ Suffix ++ fim_mid).
-spec vocab_info(model_ref()) ->
    #{
        n_vocab := integer(),
        add_bos := boolean(),
        add_eos := boolean(),
        bos := token_id() | undefined,
        eos := token_id() | undefined,
        eot := token_id() | undefined,
        sep := token_id() | undefined,
        nl := token_id() | undefined,
        pad := token_id() | undefined,
        mask := token_id() | undefined,
        fim_pre := token_id() | undefined,
        fim_suf := token_id() | undefined,
        fim_mid := token_id() | undefined,
        fim_pad := token_id() | undefined,
        fim_rep := token_id() | undefined,
        fim_sep := token_id() | undefined
    }
    | {error, atom()}.
vocab_info(Model) ->
    nif_vocab_info(Model).

%% Per-context grammar-cache stats. Advisory metric to confirm the
%% compiled-grammar cache is taking effect: a client that resends the same
%% tool grammar each turn should accrue hits after the first request.
-spec grammar_cache_stats(context_ref()) ->
    #{hits => non_neg_integer(), misses => non_neg_integer()}.
grammar_cache_stats(Ctx) ->
    nif_grammar_cache_stats(Ctx).

%% Per-position argmax over the model vocab. Decodes `Tokens` with
%% logits flagged on every position, then returns the argmax id at
%% each position (mapped to the atom `eos` for end-of-generation
%% tokens). Used by erllama:verify/4 for speculative-decoding
%% candidate verification.
%%
%% Mutates KV state: after return, the context's seq_id=0 KV cells
%% extend by length(Tokens). Callers that need to roll back must
%% snapshot (KV length, decode_ready, last token) before the call
%% and restore via kv_seq_rm + a re-prefill of the last pre-call
%% token.
-spec forward_with_argmax(context_ref(), [token_id()]) ->
    {ok, [token_id() | eos]} | {error, atom()}.
forward_with_argmax(Ctx, Tokens) when is_list(Tokens) ->
    nif_forward_with_argmax(Ctx, Tokens).

%% Draft-model-free ngram speculator (llama.cpp common_speculative,
%% NGRAM_MOD). The speculator is independent from any context: it
%% only ever sees token ids. Cfg keys: n_match | n_max | n_min
%% (upstream defaults 24/64/48) and n_seq (sequence slots, default 1).
-spec spec_new(map()) -> {ok, spec_ref()} | {error, atom()}.
spec_new(Cfg) when is_map(Cfg) ->
    nif_spec_new(Cfg).

%% Start a generation on SeqId: folds the full prompt into the ngram
%% table and resets the per-seq draft state. The shared table itself
%% survives across begins (cross-request ngram reuse).
-spec spec_begin(spec_ref(), non_neg_integer(), [token_id()]) ->
    ok | {error, atom()}.
spec_begin(Spec, SeqId, PromptTokens) when is_list(PromptTokens) ->
    nif_spec_begin(Spec, SeqId, PromptTokens).

%% Produce a draft continuation after IdLast. Delta is the committed
%% tokens since the previous spec_begin/spec_draft call, EXCLUDING
%% IdLast (the shim keeps committed[0..K-2]; IdLast is
%% committed[K-1]). Returns {ok, []} when nothing useful is found.
-spec spec_draft(spec_ref(), non_neg_integer(), token_id(), [token_id()]) ->
    {ok, [token_id()]} | {error, atom()}.
spec_draft(Spec, SeqId, IdLast, Delta) when is_list(Delta) ->
    nif_spec_draft(Spec, SeqId, IdLast, Delta).

%% Report how many tokens of the last draft the target accepted.
%% Must be at most the length of the last draft; consuming resets
%% the guard, so call exactly once per non-empty draft.
-spec spec_accept(spec_ref(), non_neg_integer(), non_neg_integer()) ->
    ok | {error, atom()}.
spec_accept(Spec, SeqId, NAcc) ->
    nif_spec_accept(Spec, SeqId, NAcc).

-spec spec_free(spec_ref()) -> ok | {error, released}.
spec_free(Spec) ->
    nif_spec_free(Spec).

%% One speculative verify tick for SeqId (see nif_spec_step in
%% c_src/erllama_nif_decode.c). Commits between 1 and
%% length(Draft)+1 tokens to KV and returns them; NAcc counts the
%% matched draft tokens for spec_accept feedback. The caller must be
%% the sole active request on the context.
-spec spec_step(context_ref(), sampler_ref(), non_neg_integer(), [token_id()]) ->
    {ok, {spec, [token_id()], 0 | 1, non_neg_integer()}} | {error, term()}.
spec_step(Ctx, Sampler, SeqId, Draft) when is_list(Draft), Draft =/= [] ->
    nif_spec_step(Ctx, Sampler, SeqId, Draft).

-spec draft_variant(model_ref()) -> mtp | dspark | none | {error, released}.
draft_variant(Model) -> nif_draft_variant(Model).

%% Attach the loaded draft head to this context. MTP reads nextn embeddings,
%% DSpark reads the target layers identified in the draft GGUF.
-spec mtp_new(context_ref(), model_ref(), map()) -> {ok, mtp_ref()} | {error, term()}.
mtp_new(Ctx, DraftModel, Opts) when is_map(Opts) -> nif_mtp_new(Ctx, DraftModel, Opts).

%% One MTP round on `SeqId': sample the next token, draft up to
%% `MaxDraft' after it, verify them in one decode and drop the rejected
%% ones. Returns the tokens now in the KV (the sampled one and the
%% accepted drafts) and how many drafts were accepted. Needs a greedy
%% sampler (`{error, not_greedy}' otherwise).
-spec mtp_step(context_ref(), sampler_ref(), mtp_ref(), non_neg_integer(), non_neg_integer()) ->
    {ok, {spec, [token_id()], 0 | 1, non_neg_integer()}} | {error, term()}.
mtp_step(Ctx, Sampler, Mtp, SeqId, MaxDraft) ->
    case mtp_step_counted(Ctx, Sampler, Mtp, SeqId, MaxDraft) of
        {ok, {spec, Tokens, Eog, Accepted, _}} -> {ok, {spec, Tokens, Eog, Accepted}};
        {error, _} = E -> E
    end.

-spec mtp_step_counted(
    context_ref(), sampler_ref(), mtp_ref(), non_neg_integer(), non_neg_integer()
) ->
    {ok, {spec, [token_id()], 0 | 1, non_neg_integer(), non_neg_integer()}} | {error, term()}.
mtp_step_counted(Ctx, Sampler, Mtp, SeqId, MaxDraft) ->
    nif_mtp_step(Ctx, Sampler, Mtp, SeqId, MaxDraft).

%% One mtp_step/5 round for several sequences in one verify batch. Each
%% item is `{Sampler, SeqId, Drafts}': `auto' (up to MaxDraft),
%% `{auto, Cap}', `[]' (the next token alone, any sampler) or a list of
%% tokens to verify (tests). An optional fourth item field supplies the token
%% already sampled at prefill. The call must hold every sequence that
%% needs a token: one it leaves out answers `{error, stale_logits}' on
%% its next sample. Each item has its own sequence and its own sampler
%% (badarg otherwise). A sequence that drafts needs a greedy sampler
%% (`{error, {not_greedy, Seq}}'), and no item may ask for logprobs
%% (`{error, {not_supported, Seq}}'); both refusals come before any
%% sampling or decode. Returns `{Seq, Committed, Eog, NAcc, NDrafted}'
%% per item (NDrafted: the guesses verified for it) and the round's
%% draft, verify and rollback microseconds.
-spec mtp_step_batch(
    context_ref(),
    mtp_ref(),
    [erllama_model_backend:mtp_batch_item(sampler_ref())],
    non_neg_integer()
) ->
    {ok, [{non_neg_integer(), [token_id()], 0 | 1, non_neg_integer(), non_neg_integer()}], map()}
    | {error, term()}.
mtp_step_batch(Ctx, Mtp, Items, MaxDraft) when is_list(Items) ->
    nif_mtp_step_batch(Ctx, Mtp, Items, MaxDraft).

%% Rounds, drafted and accepted tokens, and the microseconds spent
%% drafting, verifying and rolling back.
-spec mtp_stats(mtp_ref()) -> #{atom() => non_neg_integer()} | {error, released}.
mtp_stats(Mtp) -> nif_mtp_stats(Mtp).

-spec mtp_free(mtp_ref()) -> ok | {error, released}.
mtp_free(Mtp) -> nif_mtp_free(Mtp).

%% Tests: record every round from `on' (the batch, the drafts kept and
%% the top 8 logits of each row), stop with `off', or `read' the rounds
%% recorded as `#{pos, tokens, n_acc, rows => [[{Id, Logit}]]}'.
-spec mtp_trace(mtp_ref(), on | off | read) -> ok | [map()] | {error, term()}.
mtp_trace(Mtp, Op) -> nif_mtp_trace(Mtp, Op).

%% Multimodal projector (libmtmd): load an mmproj GGUF against a
%% loaded text model. Opts: use_gpu (default true), n_threads,
%% image_min_tokens, image_max_tokens.
-spec mtmd_init(model_ref(), iodata(), map()) ->
    {ok, mtmd_ref()} | {error, atom()}.
mtmd_init(Model, Path, Opts) when is_map(Opts) ->
    nif_mtmd_init(Model, Path, Opts).

-spec mtmd_free(mtmd_ref()) -> ok | {error, released}.
mtmd_free(Mtmd) ->
    nif_mtmd_free(Mtmd).

%% Modalities of a live projector: #{vision, audio,
%% audio_sample_rate (when audio), marker}.
-spec mtmd_caps(mtmd_ref()) -> {ok, map()} | {error, atom()}.
mtmd_caps(Mtmd) ->
    nif_mtmd_caps(Mtmd).

%% Capability probe from the mmproj file alone (no GPU commit).
-spec mtmd_caps_file(iodata()) -> {ok, map()} | {error, atom()}.
mtmd_caps_file(Path) ->
    nif_mtmd_caps_file(Path).

%% Whole-prompt multimodal prefill: evaluates the rendered prompt
%% (one media marker per item) plus the decoded media into the
%% sequence; on success the seq is decode-ready with logits on the
%% final prompt position. NPos is KV positions consumed (differs
%% from NTokens on M-RoPE models). The per-step decode deadline is
%% disabled for the call; request_abort/1 still interrupts it.
-spec media_prefill(
    context_ref(),
    mtmd_ref(),
    iodata(),
    [{image | audio, binary()}],
    non_neg_integer(),
    map()
) ->
    {ok, NTokens :: non_neg_integer(), NPos :: non_neg_integer()}
    | {error, atom()}.
media_prefill(Ctx, Mtmd, Prompt, Media, SeqId, Opts) when
    is_list(Media), is_map(Opts)
->
    nif_media_prefill(Ctx, Mtmd, Prompt, Media, SeqId, Opts).

%% Initialise a llama.cpp `common_chat_templates_ptr' from a loaded
%% model. The TemplateOverride is either the chat-template binary to
%% use (overriding the GGUF's default) or the atom `undefined' to use
%% the model's own template. Returned ref is the input to
%% `chat_templates_apply/2'.
-spec chat_templates_init(model_ref() | {binary(), binary()}, binary() | undefined) ->
    {ok, chat_templates_ref()} | {error, term()}.
chat_templates_init(Model, TemplateOverride) ->
    nif_chat_templates_init(Model, TemplateOverride).

%% Apply a tools-set + chat inputs to a templates_ref. Returns the
%% synthesised parser params ref and a render map: `prompt` plus the
%% constraint set the template pass produced (`grammar`,
%% `grammar_lazy`, `trigger_patterns` (regex, ready for the lazy
%% sampler), `trigger_tokens`, `additional_stops`,
%% `generation_prompt`, `supports_thinking`, `thinking_start_tag`,
%% `thinking_end_tags`, `format`). Recognised input keys: `messages`
%% (required, JSON binary), `tools` (JSON binary), `tool_choice`
%% (`auto | required | none`), `parallel_tool_calls`, `json_schema`
%% (JSON binary), `enable_thinking`, `reasoning_format`
%% (`none | deepseek`), `continue_final_message`
%% (`none | auto | content | reasoning`).
-spec chat_templates_apply(chat_templates_ref(), map()) ->
    {ok, chat_params_ref(), map()} | {error, term()}.
chat_templates_apply(Templates, Inputs) when is_map(Inputs) ->
    nif_chat_templates_apply(Templates, Inputs).

%% Parse a model output string into a structured assistant message
%% via llama.cpp's autoparser. `IsPartial' = true accepts streaming
%% prefixes. `Params' comes from `chat_templates_apply/2' for the same
%% request.
-spec chat_parse(chat_params_ref(), binary(), boolean()) ->
    {ok, map()} | {error, term()}.
chat_parse(Params, Input, IsPartial) when
    is_binary(Input), is_boolean(IsPartial)
->
    nif_chat_parse(Params, Input, IsPartial).

%% =============================================================================
%% NIF stubs (replaced at on_load time)
%% =============================================================================

nif_crc32c(_Data) -> erlang:nif_error(nif_not_loaded).
nif_fsync_dir(_Path) -> erlang:nif_error(nif_not_loaded).
nif_load_model(_Path, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_list_devices() -> erlang:nif_error(nif_not_loaded).
nif_free_model(_Model) -> erlang:nif_error(nif_not_loaded).
nif_new_context(_Model, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_free_context(_Ctx) -> erlang:nif_error(nif_not_loaded).
nif_request_abort(_Ctx) -> erlang:nif_error(nif_not_loaded).
nif_tokenize(_Model, _Text, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_detokenize(_Model, _Tokens) -> erlang:nif_error(nif_not_loaded).
nif_detokenize(_Model, _Tokens, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_prefill(_Ctx, _Tokens) -> erlang:nif_error(nif_not_loaded).
nif_decode_one(_Ctx) -> erlang:nif_error(nif_not_loaded).
nif_step(_Ctx, _Ops) -> erlang:nif_error(nif_not_loaded).
nif_kv_format() -> erlang:nif_error(nif_not_loaded).
nif_kv_pack(_Ctx, _Tokens, _NTokens) -> erlang:nif_error(nif_not_loaded).
nif_kv_pack(_Ctx, _Tokens, _NTokens, _SeqId) -> erlang:nif_error(nif_not_loaded).
nif_kv_unpack(_Ctx, _Bin, _SeqId) -> erlang:nif_error(nif_not_loaded).
nif_kv_seq_rm(_Ctx, _SeqId, _P0, _P1) -> erlang:nif_error(nif_not_loaded).
nif_kv_seq_cp(_Ctx, _SrcSeq, _DstSeq) -> erlang:nif_error(nif_not_loaded).
nif_set_log_receiver(_Pid, _MinLevel) -> erlang:nif_error(nif_not_loaded).
nif_clear_log_receiver() -> erlang:nif_error(nif_not_loaded).
nif_apply_chat_template(_Model, _Request) -> erlang:nif_error(nif_not_loaded).
nif_embed(_Ctx, _Tokens) -> erlang:nif_error(nif_not_loaded).
nif_set_grammar(_Ctx, _Grammar) -> erlang:nif_error(nif_not_loaded).
nif_configure_sampler(_Ctx, _Cfg) -> erlang:nif_error(nif_not_loaded).
nif_clear_sampler(_Ctx) -> erlang:nif_error(nif_not_loaded).
nif_adapter_load(_Model, _Path) -> erlang:nif_error(nif_not_loaded).
nif_adapter_free(_Adapter) -> erlang:nif_error(nif_not_loaded).
nif_set_adapters(_Ctx, _Adapters) -> erlang:nif_error(nif_not_loaded).
nif_sampler_new(_Ctx, _Cfg) -> erlang:nif_error(nif_not_loaded).
nif_sampler_free(_Sampler) -> erlang:nif_error(nif_not_loaded).
nif_vram_info() -> erlang:nif_error(nif_not_loaded).
nif_model_size(_Model) -> erlang:nif_error(nif_not_loaded).
nif_model_n_layer(_Model) -> erlang:nif_error(nif_not_loaded).
nif_model_family(_Model) -> erlang:nif_error(nif_not_loaded).
nif_vocab_info(_Model) -> erlang:nif_error(nif_not_loaded).
nif_grammar_cache_stats(_Ctx) -> erlang:nif_error(nif_not_loaded).
nif_forward_with_argmax(_Ctx, _Tokens) -> erlang:nif_error(nif_not_loaded).
nif_spec_new(_Cfg) -> erlang:nif_error(nif_not_loaded).
nif_spec_begin(_Spec, _SeqId, _Tokens) -> erlang:nif_error(nif_not_loaded).
nif_spec_draft(_Spec, _SeqId, _IdLast, _Delta) -> erlang:nif_error(nif_not_loaded).
nif_spec_accept(_Spec, _SeqId, _N) -> erlang:nif_error(nif_not_loaded).
nif_spec_free(_Spec) -> erlang:nif_error(nif_not_loaded).
nif_spec_step(_Ctx, _Sampler, _SeqId, _Draft) -> erlang:nif_error(nif_not_loaded).
nif_draft_variant(_Model) -> erlang:nif_error(nif_not_loaded).
nif_mtp_new(_Ctx, _Model, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_mtp_step(_Ctx, _Sampler, _Mtp, _SeqId, _MaxDraft) -> erlang:nif_error(nif_not_loaded).
nif_mtp_step_batch(_Ctx, _Mtp, _Items, _MaxDraft) -> erlang:nif_error(nif_not_loaded).
nif_mtp_stats(_Mtp) -> erlang:nif_error(nif_not_loaded).
nif_mtp_free(_Mtp) -> erlang:nif_error(nif_not_loaded).
nif_mtp_trace(_Mtp, _Op) -> erlang:nif_error(nif_not_loaded).
nif_mtmd_init(_Model, _Path, _Opts) -> erlang:nif_error(nif_not_loaded).
nif_mtmd_free(_Mtmd) -> erlang:nif_error(nif_not_loaded).
nif_mtmd_caps(_Mtmd) -> erlang:nif_error(nif_not_loaded).
nif_mtmd_caps_file(_Path) -> erlang:nif_error(nif_not_loaded).
nif_media_prefill(_Ctx, _Mtmd, _Prompt, _Media, _SeqId, _Opts) ->
    erlang:nif_error(nif_not_loaded).
nif_chat_templates_init(_Model, _Override) -> erlang:nif_error(nif_not_loaded).
nif_chat_templates_apply(_Templates, _Inputs) -> erlang:nif_error(nif_not_loaded).
nif_chat_parse(_Params, _Input, _IsPartial) -> erlang:nif_error(nif_not_loaded).

%% =============================================================================
%% Tensor parallelism (experimental, rank-local; see erllama_tp)
%% =============================================================================

-spec tp_caps() -> {ok, map()} | {error, atom()}.
tp_caps() -> nif_tp_caps().

-spec tp_open(non_neg_integer(), non_neg_integer(), pos_integer(), pid(), non_neg_integer()) ->
    {ok, tp_rank_ref()} | {error, atom()}.
tp_open(Gpu, Rank, World, Agent, TimeoutMs) -> nif_tp_open(Gpu, Rank, World, Agent, TimeoutMs).

-spec tp_bootstrap_reply(tp_bridge_ref(), pos_integer(), binary() | error) -> ok | {error, stale}.
tp_bootstrap_reply(Bridge, Round, Reply) -> nif_tp_bootstrap_reply(Bridge, Round, Reply).

-spec tp_matvec(tp_rank_ref(), pos_integer(), pos_integer(), binary(), binary()) ->
    {ok, binary(), binary()} | {error, atom()}.
tp_matvec(Rank, Rows, Cols, W, X) -> nif_tp_matvec(Rank, Rows, Cols, W, X).

-spec tp_reduce(tp_rank_ref(), binary()) -> {ok, binary()} | {error, atom()}.
tp_reduce(Rank, F32) -> nif_tp_reduce(Rank, F32).

-spec tp_close(tp_rank_ref()) -> ok.
tp_close(Rank) -> nif_tp_close(Rank).

-spec tp_bootstrap_selftest(pos_integer(), binary(), pos_integer(), pid(), non_neg_integer()) ->
    {ok, [binary()]} | {error, atom()}.
tp_bootstrap_selftest(World, Payload, Rounds, Agent, TimeoutMs) ->
    nif_tp_bootstrap_selftest(World, Payload, Rounds, Agent, TimeoutMs).

nif_tp_caps() -> erlang:nif_error(nif_not_loaded).
nif_tp_open(_Gpu, _Rank, _World, _Agent, _TimeoutMs) -> erlang:nif_error(nif_not_loaded).
nif_tp_bootstrap_reply(_Bridge, _Round, _Reply) -> erlang:nif_error(nif_not_loaded).
nif_tp_matvec(_Rank, _Rows, _Cols, _W, _X) -> erlang:nif_error(nif_not_loaded).
nif_tp_reduce(_Rank, _F32) -> erlang:nif_error(nif_not_loaded).
nif_tp_close(_Rank) -> erlang:nif_error(nif_not_loaded).
nif_tp_bootstrap_selftest(_World, _Payload, _Rounds, _Agent, _TimeoutMs) ->
    erlang:nif_error(nif_not_loaded).

-spec tp_stats(tp_rank_ref()) -> {ok, map()}.
tp_stats(Rank) -> nif_tp_stats(Rank).

%% Profiling: wait for the compute before each of the model's in-graph
%% reductions and for the reduction, adding both up (`compute_us',
%% `reduce_us' and `profiled' in tp_stats/1). It slows the step down.
%% `skip' (every rank at once, timing only) skips the reductions: the
%% results are wrong.
-spec tp_profile(tp_rank_ref(), boolean() | skip) -> ok | {error, not_loaded}.
tp_profile(Rank, On) when is_boolean(On); On =:= skip -> nif_tp_profile(Rank, On).

%% The stage times of this rank's last 4096 forwards, oldest first, how
%% many older ones were overwritten (`dropped'), and this host's realtime
%% clock minus its monotonic clock (`realtime_offset', to compare ranks
%% on different hosts); `true' empties the record. Each record holds
%% `index' (numbered alike on every rank), `rows', `reductions' (the
%% forward's in-graph reductions) and monotonic clock readings in
%% nanoseconds, 0 for a stage not reached: `cmd' (rank 0: before sending
%% the batch; the other ranks: the batch reached the NIF), `decode',
%% `first_reduce' (the first in-graph reduction was issued), `decoded',
%% `logits' and `done' (the logits sum over the ranks). The sum is split
%% into `logits_copy_ns', `logits_sum_ns' and `logits_back_ns', added
%% over its `logits_chunks', and `logits_mode' says how it ran
%% (`in_place' or `staged').
-spec tp_timings(tp_rank_ref(), boolean()) ->
    {ok, #{
        records := [#{atom() => integer() | atom()}],
        dropped := non_neg_integer(),
        realtime_offset := integer()
    }}.
tp_timings(Rank, Clear) when is_boolean(Clear) -> nif_tp_timings(Rank, Clear).

%% Where this rank sums a decode's logits over the group: `staged'
%% (the default) through a device copy, or `in_place' in the context's
%% output buffer when that buffer is page-locked (checked on every
%% decode; other decodes are staged). Both give the same bits, and the
%% ranks need not agree. `{error, not_pinned}' when the build or the
%% device cannot lock host memory.
-spec tp_logits(tp_rank_ref(), in_place | staged) -> ok | {error, not_pinned}.
tp_logits(Rank, Mode) when Mode =:= in_place; Mode =:= staged -> nif_tp_logits(Rank, Mode).

-spec tp_decode(context_ref(), [token_id()]) -> {ok, binary()} | {error, atom()}.
tp_decode(Ctx, Tokens) -> nif_tp_decode(Ctx, Tokens).

nif_tp_stats(_Rank) -> erlang:nif_error(nif_not_loaded).
nif_tp_profile(_Rank, _On) -> erlang:nif_error(nif_not_loaded).
nif_tp_timings(_Rank, _Clear) -> erlang:nif_error(nif_not_loaded).
nif_tp_logits(_Rank, _Mode) -> erlang:nif_error(nif_not_loaded).
nif_tp_decode(_Ctx, _Tokens) -> erlang:nif_error(nif_not_loaded).

%% tp_decode/2 on sequence `Seq', with the logits of every row (`true')
%% or of the last one, summed over the group; and the microseconds the
%% decode took on this rank, then the logits reduction.
-spec tp_decode_seq(context_ref(), non_neg_integer(), [token_id()], boolean()) ->
    {ok, binary(), non_neg_integer(), non_neg_integer()} | {error, atom()}.
tp_decode_seq(Ctx, Seq, Tokens, All) -> nif_tp_decode_seq(Ctx, Seq, Tokens, All).

nif_tp_decode_seq(_Ctx, _Seq, _Tokens, _All) -> erlang:nif_error(nif_not_loaded).

%% Quality measurement: decode `Tokens' after what `Seq' holds and score
%% row i against `Targets'[i] (the token that follows it; -1 skips it):
%% each row's negative log-likelihood (native doubles, 0.0 when skipped)
%% and whether the target was the argmax (one byte a row: 1, 0, or 255
%% when skipped). Every rank of a split model makes the same call.
-spec tp_nll(context_ref(), non_neg_integer(), [token_id()], [integer()]) ->
    {ok, binary(), binary()} | {error, atom()}.
tp_nll(Ctx, Seq, Tokens, Targets) when length(Tokens) =:= length(Targets) ->
    nif_tp_nll(Ctx, Seq, Tokens, Targets).

nif_tp_nll(_Ctx, _Seq, _Tokens, _Targets) -> erlang:nif_error(nif_not_loaded).

%% The highest position sequence `Seq' holds, -1 when empty.
-spec kv_seq_pos_max(context_ref(), non_neg_integer()) -> integer() | {error, atom()}.
kv_seq_pos_max(Ctx, Seq) -> nif_kv_seq_pos_max(Ctx, Seq).

nif_kv_seq_pos_max(_Ctx, _Seq) -> erlang:nif_error(nif_not_loaded).

%% Diagnostics of a context opened with `diag_inputs => true': `arm'
%% records the input tensors of the next decodes' graphs, `read' returns
%% them as `{Name, Type, [Ne0, Ne1, Ne2, Ne3]}' and disarms. `perf'
%% (any context): llama.cpp's graph reuse and reallocation counters.
%% `nextn1' / `nextn0' (any context, profiling): turn on or off the
%% nextn embeddings an MTP drafter reads. `moe_on' then `moe_rd' (with
%% `diag_inputs'): the experts each MoE layer's rows selected in the last
%% decode, as `{Layer, Tokens, K, Distinct}'; recording runs the step in
%% pieces, so it is not for timing.
-spec ctx_diag(context_ref(), arm | read | perf | nextn1 | nextn0 | moe_on | moe_rd) ->
    ok | list() | map() | {error, atom()}.
ctx_diag(Ctx, Op) -> nif_ctx_diag(Ctx, Op).

nif_ctx_diag(_Ctx, _Op) -> erlang:nif_error(nif_not_loaded).

-spec tp_follow(context_ref(), tuple()) -> ok | {error, atom()}.
tp_follow(Ctx, Cmd) -> nif_tp_follow(Ctx, Cmd).

nif_tp_follow(_Ctx, _Cmd) -> erlang:nif_error(nif_not_loaded).

%% On the serving rank of a split model: put `Cmd' in the stream the
%% other ranks follow, after every batch decoded so far.
-spec tp_send(context_ref(), term()) -> ok | {error, atom()}.
tp_send(Ctx, Cmd) -> nif_tp_send(Ctx, Cmd).

%% This rank's share of a split model's KV for `SeqId', and its restore.
-spec tp_kv_pack(context_ref(), non_neg_integer()) -> binary() | {error, atom()}.
tp_kv_pack(Ctx, SeqId) -> nif_tp_kv_pack(Ctx, SeqId).

-spec tp_kv_unpack(context_ref(), binary(), non_neg_integer()) -> ok | {error, atom()}.
tp_kv_unpack(Ctx, Bin, SeqId) -> nif_tp_kv_unpack(Ctx, Bin, SeqId).

nif_tp_send(_Ctx, _Cmd) -> erlang:nif_error(nif_not_loaded).
nif_tp_kv_pack(_Ctx, _SeqId) -> erlang:nif_error(nif_not_loaded).
nif_tp_kv_unpack(_Ctx, _Bin, _SeqId) -> erlang:nif_error(nif_not_loaded).
