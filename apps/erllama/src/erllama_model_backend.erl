%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_model_backend).
-moduledoc """
Behaviour describing the operations the `erllama_model` gen_statem
needs from a backing inference engine.

Four backends ship with erllama:

- `erllama_model_llama`: llama.cpp through the NIF.
- `erllama_model_tp`: a model split over a group of ranks on other
  hosts (see the tensor-parallel guide).
- `erllama_model_mlx`: greedy Qwen text decoding through an optional MLX-LM helper on Apple Silicon.
- `erllama_model_stub`: deterministic stubs, for tests that have no
  GGUF on disk.

Only `init/1`, `terminate/1`, `tokenize/2`, `detokenize/2`,
`kv_pack/2` and `kv_unpack/2` are needed for the model to load; every
other callback is optional, and each says what the model does without
it. A backend that generates text also needs `step/2`,
`sampler_new/2` and `sampler_free/1`. `prefill/2` and `decode_one/2`
are part of the original single-sequence surface and are not called by
the model any more.
""".

-type state() :: term().

-export_type([mtp_batch_item/1]).
-type mtp_drafts() :: auto | {auto, non_neg_integer()} | [erllama:token_id()].
-type mtp_batch_item(Sampler) ::
    {Sampler, seq_id(), mtp_drafts()} | {Sampler, seq_id(), mtp_drafts(), erllama:token_id()}.

-callback init(Config :: map()) -> {ok, state()} | {error, term()}.

-callback terminate(state()) -> ok.

-callback tokenize(state(), Text :: binary()) ->
    [erllama:token_id()] | {error, term()}.

-callback detokenize(state(), [erllama:token_id()]) ->
    binary() | {error, term()}.

%% Optional: detokenize with special-token rendering options
%% (`remove_special`, `unparse_special`). Backends without it fall
%% back to detokenize/2, ignoring the options.
-callback detokenize(state(), [erllama:token_id()], map()) ->
    binary() | {error, term()}.

%% Optional: special / FIM vocab token map (see
%% `erllama_nif:vocab_info/1`). Backends without a real vocabulary
%% omit it; the engine then returns `{error, not_supported}`.
-callback vocab_info(state()) -> {ok, map()} | {error, term()}.

%% Optional. A copy of the state that tokenize/2,3, detokenize/2,3
%% and get_model_ref/1 can be called with from any process, while the
%% model process runs step/2. With it, callers tokenise and render
%% chat templates without waiting for the model's decode step.
%% Backends without it keep those calls in the model process.
-callback shared_state(state()) -> state().

-callback prefill(state(), [erllama:token_id()]) -> ok | {error, term()}.

-callback decode_one(state(), ContextTokens :: [erllama:token_id()]) ->
    {ok, erllama:token_id()}
    | {eog, erllama:token_id()}
    | {error, term()}.

-callback kv_pack(state(), Tokens :: [erllama:token_id()]) ->
    binary() | {error, term()}.

-callback kv_unpack(state(), Bin :: binary()) -> ok | {error, term()}.

%% Optional seq-aware variants. Used by the request scheduler
%% to thread per-request seq_ids through the same pack/unpack/cell-
%% removal flow the single-seq paths already use. Backends that have
%% not been ported keep the single-seq callbacks above and `seq_id =
%% 0` is implied everywhere.
-callback kv_pack(state(), Tokens :: [erllama:token_id()], seq_id()) ->
    binary() | {error, term()}.

-callback kv_unpack(state(), Bin :: binary(), seq_id()) -> ok | {error, term()}.

%% Optional. Free all KV cells of a given seq_id and drop any
%% per-seq tracking inside the backend. Called by the request scheduler on
%% request finish (success, error, or cancel) before the seq_id is
%% returned to the idle pool.
-callback seq_rm(state(), seq_id()) -> ok | {error, term()}.

%% Optional. Copy the FULL KV state of SrcSeq into DstSeq (session
%% fork). The copy carries no logits: the destination behaves like a
%% freshly restored seq and must prefill a suffix before sampling.
-callback seq_cp(state(), SrcSeq :: seq_id(), DstSeq :: seq_id()) ->
    ok | {error, term()}.

%% Optional. Drop the last KV cell of the active sequence so the
%% caller can re-prefill the corresponding token to regenerate logits
%% after a kv_unpack. Backends that don't carry a real KV cache (the
%% stub) can omit this; `erllama_model` checks `is_exported/3` and
%% skips the primer when absent.
%% Clear seq 0 of the context KV cache, resetting `n_past` to 0 so the
%% next prefill begins at position 0. Without this, a cold prefill on a
%% context that already served a previous request would auto-position
%% the new tokens after the residual KV cells from the prior call,
%% producing different output for the same prompt + seed.
-callback seq_clear(state()) -> ok | {error, term()}.

-callback seq_rm_last(state(), NTokens :: pos_integer()) ->
    ok | {error, term()}.

%% Optional. Drop the last KV cell of a specific seq_id. Seq-aware
%% counterpart to seq_rm_last/2.
-callback seq_rm_last(state(), seq_id(), NTokens :: pos_integer()) ->
    ok | {error, term()}.

%% Optional. Drive one batched-decode tick across a set of in-flight
%% sequences. Each op is `{prefill, [Token]}` to push the slice into
%% KV (no sampling) or `{decode, sampler_ref()}` to sample one token
%% from the prior tick's logits and decode it. Returns one result per
%% op in input order.
-callback step(state(), [{seq_id(), step_op()}]) ->
    {ok, [{seq_id(), step_result()}]} | {error, term()}.

%% Optional. Build a per-request sampler chain from the same config
%% map `configure_sampler/2` accepts. Returns an opaque handle the
%% request scheduler hands to `step/2` as the decode-row sampler. The chain
%% lives until `sampler_free/1` (or the backend's terminate/1).
-callback sampler_new(state(), sampler_opts()) ->
    {ok, sampler_ref()} | {error, term()}.

%% Optional. Release a sampler chain previously built via
%% `sampler_new/2`. Idempotent: a double-free returns `ok` or a
%% backend-defined `{error, released}`.
-callback sampler_free(sampler_ref()) -> ok | {error, term()}.

%% Optional. Render a normalised chat request through the model's
%% chat template and tokenise in one step. The Request map carries
%% `messages`, `system`, and `tools` (any may be undefined or
%% missing). Backends that don't support chat templating can omit
%% this; callers will get `{error, not_supported}` from the public
%% API.
-callback apply_chat_template(state(), Request :: chat_request()) ->
    {ok, [erllama:token_id()]} | {error, term()}.

%% Optional. Compute an embedding vector for the given prompt tokens.
%% Backends that don't support embeddings can omit this.
-callback embed(state(), [erllama:token_id()]) ->
    {ok, [float()]} | {error, term()}.

%% Optional. Configure the per-request sampler with a GBNF grammar.
%% Equivalent to `configure_sampler(state(), #{grammar => Grammar})`.
%% Kept for backwards compatibility; new code should call
%% `configure_sampler/2`.
-callback set_grammar(state(), Grammar :: binary() | undefined) ->
    {ok, state()} | {error, term()}.

%% Optional. Configure the per-request sampler from a config map.
%% Called by `erllama_model` immediately before the first decode_one
%% of an inference; the chain is reset to greedy on
%% `clear_sampler/1`. Backends that ignore sampling can omit it.
%%
%% Recognised keys (all optional): `grammar`, `repetition_penalty`,
%% `top_k`, `top_p`, `min_p`, `temperature`, `seed`. See
%% `erllama_nif:configure_sampler/2` for the precise semantics.
-callback configure_sampler(state(), sampler_opts()) ->
    {ok, state()} | {error, term()}.

-callback clear_sampler(state()) -> {ok, state()} | {error, term()}.

%% Optional LoRA support. `load_adapter/2` returns an opaque handle
%% identifying the adapter; the handle is passed back to
%% `set_adapter_scale/3` and `unload_adapter/2`. `apply_adapters/2`
%% installs the current attachment set on the underlying context;
%% the model layer calls it whenever the attachment set or any scale
%% changes. The Adapters argument is a list of
%% `{Handle, Scale :: float()}` tuples; an empty list detaches
%% everything. Backends without LoRA support can omit the entire
%% group; the model layer returns `{error, not_supported}` to the
%% public API.
-callback load_adapter(state(), Path :: iodata()) ->
    {ok, term(), state()} | {error, term()}.
-callback unload_adapter(state(), Handle :: term()) ->
    {ok, state()} | {error, term()}.
-callback apply_adapters(state(), [{term(), float()}]) ->
    {ok, state()} | {error, term()}.

%% Backend-specific metadata used by erllama_model:list_models/0
%% beyond what the gen_statem already tracks. The default backend
%% (erllama_model_llama) returns model byte size, total layer
%% count, the n_gpu_layers value the user passed at load time, and
%% the model-family map probed at load (arch, n_ctx_train, n_params,
%% recurrent, hybrid, ...). erllama_model uses these to compute
%% `vram_estimate_b` and to extend `model_info/1` with the family
%% keys. `kv_format` names the layout of the backend's kv_pack
%% payload; erllama_model folds it into the cache key so rows saved
%% under another layout are never restored. `fingerprint` is the model
%% fingerprint the backend derived from its model file, used when the
%% load config gives none.
-callback extra_metadata(state()) ->
    #{
        model_size_bytes => non_neg_integer(),
        total_layers => non_neg_integer(),
        n_gpu_layers => integer(),
        family => map(),
        kv_format => binary(),
        fingerprint => <<_:256>>
    }.

%% Speculative-decoding verifier. Runs PrefixTokens ++ Candidates
%% (truncated to K) through the model with per-position argmax,
%% returns the longest accepted prefix and the model's own next
%% token after it. Mutates and restores the context's KV cells +
%% logits buffer + decode_ready flag so the caller's pre-call view
%% is preserved.
-callback verify(
    state(),
    PrefixTokens :: [erllama:token_id()],
    Candidates :: [erllama:token_id()],
    K :: pos_integer()
) ->
    {ok, AcceptedCount :: non_neg_integer(), NextToken :: erllama:token_id() | eos,
        NewState :: state()}
    | {error, term()}.

%% Draft-model-free ngram speculation (llama.cpp common_speculative,
%% NGRAM_MOD). The request scheduler creates one speculator per model
%% (spec_new), announces each speculative request's prompt
%% (spec_begin), asks for a draft each solo decode tick (spec_draft:
%% Delta = committed tokens since the previous call excluding IdLast,
%% which is the last committed token), verifies drafts through
%% spec_step (one tick: sample, batched verify decode, rollback of
%% rejected cells, correction/bonus decode; returns the committed
%% tokens, the eog flag of the last one, and the accepted-draft
%% count), and feeds acceptance back (spec_accept). spec_supported/1
%% lets a backend veto speculation (the llama backend does when
%% thinking markers are configured: spec_step bypasses marker
%% mapping).
-callback spec_supported(state()) -> boolean().

-callback spec_new(state(), map()) -> {ok, SpecRef :: term()} | {error, term()}.

-callback spec_begin(state(), SpecRef :: term(), seq_id(), [erllama:token_id()]) ->
    ok | {error, term()}.

-callback spec_draft(
    state(),
    SpecRef :: term(),
    seq_id(),
    IdLast :: erllama:token_id(),
    Delta :: [erllama:token_id()]
) ->
    {ok, [erllama:token_id()]} | {error, term()}.

-callback spec_accept(state(), SpecRef :: term(), seq_id(), non_neg_integer()) ->
    ok | {error, term()}.

-callback spec_free(state(), SpecRef :: term()) -> ok | {error, term()}.

-callback spec_step(
    state(), sampler_ref(), seq_id(), [erllama:token_id()] | {mtp | dspark, term(), pos_integer()}
) ->
    {ok, {spec, [erllama:token_id()], 0 | 1, non_neg_integer(), non_neg_integer()}}
    | {ok, {spec, Committed :: [erllama:token_id()], Eog :: 0 | 1, NAcc :: non_neg_integer()}}
    | {error, term()}.

%% Optional. How many drafted tokens a speculative round can take back
%% on this context: `infinity` for attention-only models, the number of
%% recurrent-state snapshots (`n_rs_seq`) for recurrent and hybrid
%% ones. Without it, a recurrent or hybrid model does not draft.
-callback spec_rollback(state()) -> non_neg_integer() | infinity.

%% Optional. One MTP round for several sequences in one verify decode
%% (see `erllama_nif:mtp_step_batch/4`). Each item is `{Sampler, Seq,
%% Drafts}` with Drafts `auto`, `{auto, Cap}`, `[]` or a forced list.
%% A fourth field carries the first token already sampled at prefill.
%% The round must hold every sequence waiting for a token. A refusal
%% before any decode names its sequence: `{not_greedy, Seq}` (a drafting
%% sampler that is not greedy) or `{not_supported, Seq}` (logprobs).
%% Without it, several MTP requests decode on the ordinary co-batched
%% step and draft only while alone.
-callback mtp_step_batch(
    state(),
    SpecRef :: term(),
    [mtp_batch_item(sampler_ref())],
    MaxDraft :: non_neg_integer()
) ->
    {ok,
        [
            {
                seq_id(),
                Committed :: [erllama:token_id()],
                Eog :: 0 | 1,
                NAcc :: non_neg_integer(),
                NDrafted :: non_neg_integer()
            }
        ],
        Times :: map()}
    | {error, {not_greedy | not_supported, seq_id()} | term()}.

%% Optional. The model handle the chat-template engine is built from
%% (`erllama_chat_cache:get_or_init/4`), used by `erllama:chat/3` and
%% `erllama:chat_apply/3`. Without it, those calls answer
%% `{error, chat_not_supported}`.
-callback get_model_ref(state()) -> term().

%% A backend that loads a standalone Jinja template can use the common chat parser.
-callback chat_templates(state()) -> {ok, erllama_chat:templates_ref()} | {error, term()}.

%% Multimodal (libmtmd) support. media_caps/1 reports the loaded
%% projector's modalities (`undefined` when the model has none);
%% media_prefill/4 evaluates a whole rendered prompt (text plus one
%% media marker per item) into the sequence in one call, leaving the
%% sequence decode-ready with logits on the final position. NPos is
%% KV positions consumed (differs from NTokens on M-RoPE models).
%% The request scheduler only calls it when the request is the sole active
%% one; media requests bypass the KV cache entirely.
-callback media_caps(state()) -> #{vision := boolean(), audio := boolean()} | undefined.

-callback media_prefill(
    state(),
    Prompt :: binary(),
    Media :: [{image | audio, binary()}],
    Opts :: #{seq_id := seq_id(), add_special := boolean()}
) ->
    {ok, NTokens :: non_neg_integer(), NPos :: non_neg_integer()}
    | {error, term()}.

%% Recreate the inference context in place after a wedged/aborted
%% decode, keeping the model loaded. Drops all live KV state; the
%% caller resets its per-seq bookkeeping and the next admission is
%% cold. Returns the backend state holding the fresh context.
-callback reset_context(state()) -> {ok, state()} | {error, term()}.

%% Opaque handle the engine can hand to `erllama_nif:request_abort/1`
%% to interrupt an in-flight decode from outside the owning process.
%% `undefined` when the backend has no interruptible context (e.g.
%% the stub), in which case the engine relies on the per-step budget
%% alone.
-callback abort_handle(state()) -> {ok, term()} | undefined.

-optional_callbacks([
    shared_state/1,
    detokenize/3,
    vocab_info/1,
    kv_pack/3,
    kv_unpack/3,
    seq_cp/3,
    seq_rm/2,
    seq_clear/1,
    seq_rm_last/2,
    seq_rm_last/3,
    step/2,
    sampler_new/2,
    sampler_free/1,
    apply_chat_template/2,
    embed/2,
    set_grammar/2,
    configure_sampler/2,
    clear_sampler/1,
    load_adapter/2,
    unload_adapter/2,
    apply_adapters/2,
    extra_metadata/1,
    verify/4,
    spec_supported/1,
    spec_new/2,
    spec_begin/4,
    spec_draft/5,
    spec_accept/4,
    spec_free/2,
    spec_step/4,
    spec_rollback/1,
    mtp_step_batch/4,
    chat_templates/1,
    get_model_ref/1,
    media_caps/1,
    media_prefill/4,
    thinking_signature/3,
    reset_context/1,
    abort_handle/1
]).

-type sampler_opts() :: #{
    grammar => binary(),
    grammar_lazy => boolean(),
    trigger_patterns => [binary()],
    trigger_tokens => [erllama:token_id()],
    grammar_prefill => binary(),
    repetition_penalty => float(),
    frequency_penalty => float(),
    presence_penalty => float(),
    penalty_last_n => integer(),
    top_k => non_neg_integer(),
    top_p => float(),
    min_p => float(),
    typical_p => float(),
    top_n_sigma => float(),
    xtc_probability => float(),
    xtc_threshold => float(),
    dynatemp_range => float(),
    dynatemp_exponent => float(),
    min_keep => pos_integer(),
    dry_multiplier => float(),
    dry_base => float(),
    dry_allowed_length => integer(),
    dry_penalty_last_n => integer(),
    dry_sequence_breakers => [binary()],
    mirostat => 0 | 1 | 2,
    mirostat_tau => float(),
    mirostat_eta => float(),
    logit_bias => [{erllama:token_id(), number()}],
    ignore_eos => boolean(),
    infill => boolean(),
    logprobs => non_neg_integer(),
    temperature => float(),
    seed => non_neg_integer()
}.

-type seq_id() :: non_neg_integer().
-type sampler_ref() :: term().
-type step_op() ::
    {prefill, [erllama:token_id()]}
    | {prefill, [erllama:token_id()], sampler_ref()}
    | {decode, sampler_ref()}.
-type step_result() ::
    prefilled
    | {token, erllama:token_id(), 0 | 1}
    %% Logprobs variant, produced when the request's sampler was
    %% built with `logprobs => N` (N > 0): the sampled token's
    %% full-vocab logprob plus the top-N `{TokenId, Logprob}` pairs,
    %% descending.
    | {token, erllama:token_id(), 0 | 1, {float(), [{erllama:token_id(), float()}]}}
    %% Thinking-phase token: the request scheduler detokenises and emits
    %% {erllama, Ref, {thinking, Bin}} instead of a plain
    %% text fragment. Backends without extended-thinking support
    %% never emit this variant.
    | {thinking_token, erllama:token_id()}
    %% Marker that the thinking phase has closed for this decode row.
    %% The request scheduler resolves a signature via thinking_signature/1
    %% (or `<<>>` when the callback is not exported) and sends
    %% {erllama, Ref, {thinking_end, Sig}} before any subsequent token.
    | thinking_end.

-export_type([sampler_opts/0, seq_id/0, sampler_ref/0, step_op/0, step_result/0]).

%% Optional. Returns the integrity signature for the most recently
%% closed thinking block on the given sequence. Called by the
%% request scheduler once it sees `thinking_end` in a step result, before
%% emitting the corresponding `erllama_thinking_end` message.
%% `Bytes` is the detokenised concatenation of the thinking-phase
%% tokens the request scheduler observed for this block; backends that sign
%% the produced text (e.g. an HMAC for tamper detection across
%% turns) can use it directly. The binary returned is opaque to the
%% request scheduler and forwarded verbatim to the caller; `<<>>` means "no
%% signature available" and tells the downstream to omit
%% `signature_delta` from its wire output.
-callback thinking_signature(state(), seq_id(), Bytes :: binary()) -> binary().

-type chat_request() :: #{
    messages := [chat_message()],
    system => binary() | undefined,
    tools => [chat_tool()] | undefined
}.

-type chat_message() :: #{
    role := binary(),
    content := binary() | [map()]
}.

-type chat_tool() :: #{
    name := binary(),
    description => binary(),
    schema => map()
}.

-export_type([chat_request/0, chat_message/0, chat_tool/0]).

-export_type([state/0]).
