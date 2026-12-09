%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_model).
-moduledoc false.
%% Per-model gen_statem that drives the request flow and wires the
%% cache subsystem into the model lifecycle.
%%
%% ## State machine
%%
%% ```
%%   ┌──── admit (idle_seq_ids non-empty)
%%   │     ┌──── admit (queues in pending when idle_seq_ids empty)
%%   │     │     ┌──── cast tick (self)
%%   ▼     ▼     │
%%  idle ──────▶ running ─────┐
%%   ▲                        │
%%   └────── all reqs finished (req_table = #{} AND pending = [])
%% ```
%%
%% Two states only:
%%
%% - `idle/3`: `req_table` is empty AND `pending` is empty. Accepts
%%   admit events (complete, prefill_only, infer) and transitions to
%%   `running`. Verifies and other read-only ops are allowed.
%% - `running/3`: one or more `#req{}` are in flight. Accepts further
%%   admit events (allocate seq_id from `idle_seq_ids` or enqueue in
%%   `pending`), cancel casts, and the internal `tick` cast. Verify
%%   is refused with `{error, busy}` because it mutates the context.
%%
%% ## Per-request lifecycle
%%
%% ```
%%   admit                  step_tick                step_tick               finish_req
%%   ─────▶ req_table       ──────▶ prefilling       ──────▶ decoding        ────────▶
%%          (new #req,              (prefill_cursor          (prefill_cursor
%%           seq_id popped           non-empty,              undefined,
%%           from                    backend:step             backend:step
%%           idle_seq_ids,           pushes slice             samples one
%%           sampler built,          to KV)                   token + decodes)
%%           warm/cold path
%%           chosen)
%% ```
%%
%% Each `#req` records its own `seq_id`, sampler_ref, prompt_tokens,
%% context_tokens, prefill_cursor, generated, response_target,
%% cache_hit_kind, and finishing flag. The `req_table` map is keyed
%% by seq_id.
%%
%% ## step_tick driver
%%
%% Every tick (one llama_decode call) builds a co-batched op list:
%%
%%   - For each `#req` with `prefill_cursor =/= undefined`, append
%%     `{seq_id, {prefill, Slice}}`.
%%   - For each `#req` with `prefill_cursor =:= undefined` and a
%%     sampler_ref, append `{seq_id, {decode, sampler_ref}}`.
%%
%% The op list is bounded by `total_batch_budget` (`context_opts.n_batch`):
%% decode rows are kept whole, prefill rows are sliced head-first
%% until the sum fits. The NIF returns `{seq_id, prefilled}` or
%% `{seq_id, {token, T, EogFlag}}` per row; results land back in the
%% respective `#req`. Reqs that reach `response_target` tokens, an
%% eog flag, or a cancel get `finishing = true` and finalise in the
%% post-step finisher walk (`finish_marked_reqs/2`).
%%
%% ## Per-tick batch budget
%%
%% `step_tick/1` enforces total tokens ≤ `total_batch_budget` (mirrors
%% `context_opts.n_batch`, default 512). If `total_batch_budget` is
%% smaller than the number of in-flight decoders, the gen_statem
%% crashes deliberately so the operator fixes `n_batch` /
%% `n_seq_max`. Models are temporary children of erllama_model_sup:
%% a crashed model stays down until it is loaded again. Otherwise prefill rows are sliced
%% head-first to fit; truncated tails resume next tick.
%%
%% ## Chunked prefill
%%
%% Each prefill row is additionally capped by the `prefill_chunk_size`
%% policy knob (default `max(64, n_batch div 4)`, or `infinity` to
%% disable). The effective slice per prefill row is
%% `min(length(remaining), prefill_chunk_size, available_budget)`. A
%% long prompt is therefore sliced across several ticks even when the
%% batch budget alone would have accommodated it in one, leaving room
%% for concurrent decoders to make progress between chunks.
%%
%% ## Cache save reasons
%%
%% - **cold**: fired right after a fresh prompt's prefill completes,
%%   before any decoding. Saves the trimmed prefix the policy
%%   produces from `cold_save_split/2`. Per-#req: each new admit
%%   fires its own cold save at most once.
%% - **continued**: fired every `continued_interval` tokens during
%%   decode. Per-#req, gated on the request's `last_save_at`.
%% - **finish**: fired when the request finishes (success, length
%%   limit, eog, or cancel). Saves the full context_tokens.
%% - **evict** / **shutdown**: fired by external triggers and walks
%%   every in-flight #req, firing one save per non-empty
%%   context_tokens.
%%
%% All saves go through `fire_save_if/5` which calls
%% `backend:kv_pack/3` against the request's seq_id and hands the
%% binary off to `erllama_cache_writer`.
%%
%% ## Concurrency contract
%%
%% The gen_statem is the sole writer of the context's KV cells: every
%% `backend:step/2` and `kv_pack` / `kv_unpack` / `seq_rm` call runs
%% inside a state callback, so the AGENTS.md paused-context invariant
%% holds: `kv_pack` only runs between ticks when no `llama_decode`
%% is in flight. Default `n_seq_max => 1` collapses this to the v0.2
%% single-tenant flow bit-identically; opting in via
%% `context_opts.n_seq_max > 1` lets up to N requests run
%% concurrently through one decode call per tick.
%%
%% ## Where things are
%%
%% Sections, in file order (search for the banner title):
%%
%% - Public API: the calls erllama.erl makes, and test getters.
%% - gen_statem callbacks, then the idle and running states.
%% - Admission, sequences and sessions: `admit/2', `start_request/4',
%%   the `setup_*' functions. Invariant: a seq_id is either in
%%   `idle_seq_ids', owned by exactly one #req, or pinned to a session.
%% - Common event handler: calls valid in every state (chat, adapters,
%%   model_info, embeddings).
%% - Tick driver: `step_tick/1'. Order within a tick: cancellations,
%%   then a sole-active media prefill, then a sole-active speculative
%%   round, then a batched MTP round, else the co-batched step.
%% - Multimodal requests, ngram speculation, MTP rounds for several
%%   requests, then speculation: committing drafted tokens.
%% - Tick: building the batch and applying its results.
%% - Streaming and thinking output; terminal checks and saves;
%%   finishing and failing requests (recovery lives here too:
%%   `fail_all_requests/2', and `recover_in_place/2' above).
%% - Request helpers; cache integration (lookup chain and save meta);
%%   backend dispatch.
-behaviour(gen_statem).

-include("erllama_cache.hrl").

-export([
    start_link/2,
    call/2,
    call/3,
    stop/1,
    complete/2,
    complete/3,
    prefill_only/2,
    prefill_only/3,
    infer/4,
    continue/3,
    cancel/1,
    end_session/2,
    fork_session/3,
    reset_session/2,
    status/1,
    evict/1,
    shutdown/1,
    model_info/1,
    tokenize/2,
    tokenize/3,
    detokenize/2,
    detokenize/3,
    vocab_info/1,
    apply_chat_template/2,
    chat_apply/2,
    chat_purge/1,
    embed/2,
    embed_batch/2,
    load_adapter/2,
    unload_adapter/2,
    set_adapter_scale/3,
    list_adapters/1,
    get_backend_state/1,
    get_last_sampler_cfg/1,
    get_request_sampler_ref/1,
    get_policy/1,
    cache_key_meta/1,
    verify/4
]).

-export_type([
    model/0,
    model_info/0,
    stats/0,
    completion_result/0,
    prefill_result/0,
    cache_hit_kind/0,
    finish_reason/0,
    infer_params/0
]).

-type model() :: erllama_registry:model_id() | pid().
-type model_info() :: erllama:model_info().

-type cache_hit_kind() :: erllama:cache_hit_kind().

-type pending_request() ::
    {complete, gen_statem:from(), binary(), map()}
    | {prefill_only, gen_statem:from(), [non_neg_integer()], map()}
    | {infer, gen_statem:from(), [non_neg_integer()], map(), pid()}
    | {continue, gen_statem:from(), [non_neg_integer()], map()}.
-type finish_reason() :: erllama:finish_reason().
-type stats() :: erllama:stats().

%% Reply shape for `complete/2,3`.
-type completion_result() :: erllama:completion_result().

%% Reply shape for `prefill_only/2`.
-type prefill_result() :: erllama:prefill_result().

%% Optional fields the caller may set on `infer/4`. The same fields
%% are honoured by `complete/3` Opts and `continue/3`. The sampler
%% chain is rebuilt per-request: grammar -> repetition_penalty ->
%% top_k -> top_p -> min_p -> (temperature > 0 ? temp -> dist(seed) :
%% greedy). A binary `grammar` constrains every sampled token of the
%% turn; with `grammar_lazy => true` it activates only once one of
%% `trigger_patterns` matches the output so far (or a
%% `trigger_tokens` id is sampled) - the shape `erllama_chat` uses
%% for template-synthesized tool-call grammars. A non-lazy grammar
%% with `grammar_prefill` first accepts those (already-prompted)
%% tokens so template grammars that cover the assistant header work.
%% `stop_sequences` is a list of binaries; generation halts on the
%% first occurrence (by list order) of any element in the
%% accumulated detokenized output. The match is trimmed from the
%% streamed text and the matched value is reported as
%% `stop_sequence` in the result map / stats.
-type infer_params() :: #{
    response_tokens => pos_integer(),
    parent_key => term(),
    temperature => float(),
    top_p => float(),
    top_k => pos_integer(),
    min_p => float(),
    repetition_penalty => float(),
    seed => non_neg_integer(),
    stop_sequences => [binary()],
    grammar => binary(),
    %% Opt-in extended thinking. When `enabled`, a thinking-capable
    %% backend may emit `{thinking_token, _}` step results that the
    %% scheduler forwards to the streaming caller as
    %% `{erllama, Ref, {thinking, Bin}}`. When the
    %% thinking phase closes the scheduler emits a single
    %% `{erllama, Ref, {thinking_end, Sig}}` before any non-thinking
    %% token. Defaults to `disabled`; backends without thinking
    %% support ignore the flag entirely.
    thinking => enabled | disabled,
    %% Caller-side cap on the thinking phase. Once the scheduler has
    %% forwarded this many `{thinking_delta, _}` payloads for the
    %% request, it synthesises the `erllama_thinking_end` close
    %% early and re-routes any further `{thinking_token, _}` step
    %% results through the normal token pipeline so generation
    %% progresses. Non-positive values and a missing key both mean
    %% "no cap". Only meaningful with `thinking => enabled`.
    thinking_budget_tokens => pos_integer(),
    %% Sticky-seq opt-in. Any term identifies a conversation; the
    %% same value on successive `complete/3` / `infer/4` /
    %% `prefill_only/3` requests pins the underlying `seq_id`'s KV
    %% cells across requests so the next turn truncates-and-
    %% prefills in place instead of warm-restoring from disk. End
    %% the session explicitly with `end_session/2` (or let the
    %% gen_statem terminate). The HTTP server's conversation id is
    %% the natural value; nothing here is HTTP-specific.
    session_id => term(),
    _ => _
}.

-export([
    init/1,
    callback_mode/0,
    terminate/3
]).

%% State callbacks
-export([idle/3, running/3]).

%% Exported for unit tests (pure cold-ladder segmentation).
-ifdef(TEST).
-export([build_cold_ladder/3]).
-endif.

%% Per-request state. The scheduler holds one #req per in-flight
%% request, indexed by seq_id in #data.req_table. With the default
%% `n_seq_max => 1` exactly one request runs at a time; with
%% n_seq_max > 1 the scheduler co-batches multiple in-flight reqs
%% into one llama_decode tick.
%% Default cap on generated tokens for complete/infer/continue.
-define(DEFAULT_RESPONSE_TOKENS, 64).
%% The most requests one MTP round verifies (ERLLAMA_MTP_MAX_SEQS in
%% c_src/erllama_nif_mtp.c).
-define(MTP_BATCH_MAX, 16).

-record(req, {
    seq_id :: non_neg_integer(),
    mode :: standard | streaming | prefill_only,
    caller :: gen_statem:from() | undefined,
    caller_pid :: pid() | undefined,
    request_ref :: reference() | undefined,
    cancel_pending = false :: boolean(),
    prompt_tokens :: [non_neg_integer()],
    %% Tokens already pushed into KV for this request (warm prefix
    %% from cache + every prefill slice + every decoded token).
    context_tokens :: [non_neg_integer()],
    response_target :: non_neg_integer(),
    generated :: [non_neg_integer()],
    last_save_at :: non_neg_integer(),
    %% Tokens still to push through prefill. `undefined` means the
    %% request is decode-ready. A non-empty list means step_tick
    %% will continue prefilling these on the next tick.
    prefill_cursor = undefined :: [non_neg_integer()] | undefined,
    %% effective_fp snapshot captured at admission so a mid-request
    %% adapter mutation cannot shift the cache identity for this
    %% in-flight request.
    request_fp :: <<_:256>> | undefined,
    cache_hit_kind = cold :: cache_hit_kind(),
    cache_hit_prefix_len = 0 :: non_neg_integer(),
    prefill_started_at :: integer() | undefined,
    generation_started_at :: integer() | undefined,
    %% Per-request sampler chain handle. `undefined` for prefill_only.
    sampler_ref :: term() | undefined,
    pending_first :: {non_neg_integer(), 0 | 1} | undefined,
    last_sampler_cfg = undefined :: map() | undefined,
    %% Tokens to prefill AFTER the next cold save fires. Cold-save
    %% policy splits the prompt into a trimmed prefix (which lands
    %% as the cold save) and a remainder. The trimmed prefix goes
    %% Cold-prefill checkpoint ladder: the prompt is split into prefill
    %% segments; the first goes into prefill_cursor and this field holds
    %% the segments still to prefill. Each time the cursor drains to a
    %% (non-final) segment boundary, maybe_fire_cold_save/2 fires a cold
    %% save and rotates the next segment in. The final segment is a
    %% non-saving remainder, so cold saves = length(initial segments) - 1.
    %% `undefined` when no cold ladder is pending (prefill_only mode or
    %% warm-restore path); `[]` once the final remainder is reached.
    %% Each pending entry is `{ReasonForPrecedingBoundary, Segment}`: the
    %% reason is for the save that fires WHEN THAT ENTRY REACHES THE HEAD
    %% (the prior segment just finished; context_tokens is exactly that
    %% boundary). The segment starting at the verified static-prefix
    %% boundary is tagged `agent_prefix`; every other boundary is `cold`.
    cold_save_segments =
        undefined :: undefined | [{erllama_cache_kvc:save_reason(), [non_neg_integer()]}],
    %% Set when this request has emitted its final result. The next
    %% step_tick iteration drops it from req_table; deferring the
    %% removal lets the tick walk results without mid-iteration
    %% mutation of req_table.
    finishing = false :: boolean(),
    %% Caller-supplied stop strings; first-match-wins by list order.
    %% Empty disables the scanner.
    stop_sequences = [] :: [binary()],
    %% binary:compile_pattern/1 result for stop_sequences. `undefined`
    %% when stop_sequences = [].
    stop_pattern = undefined :: binary:cp() | undefined,
    %% Max byte length across stop_sequences. Used to decide how many
    %% trailing bytes of detokenized output to hold back in
    %% pending_text so a stop string spanning a chunk boundary is
    %% still detected.
    stop_max_len = 0 :: non_neg_integer(),
    %% Detokenized bytes not yet flushed to the caller. Suffix of the
    %% generated text that may be the prefix of a future stop match.
    pending_text = <<>> :: binary(),
    %% Matched stop string once a hit fires; `undefined` otherwise.
    %% Drives the finish_reason classifier and the `stop_sequence`
    %% key on the result / stats map.
    matched_stop = undefined :: binary() | undefined,
    %% Per-token logprobs maps, newest first, accumulated for
    %% standard-mode requests when the `logprobs` option is set
    %% (streaming requests get them as events instead). Reversed
    %% into the result's `logprobs` key at finish.
    logprobs_acc = [] :: [map()],
    %% Per-request thinking opt-in. The scheduler treats any
    %% `{thinking_token, _}` step result on a request with
    %% `thinking = disabled` as a backend bug (stray thinking
    %% output not opted in by the caller).
    thinking = disabled :: enabled | disabled,
    %% Running concat of detokenized thinking-phase bytes. Passed
    %% to the backend's `thinking_signature/3` so it can sign the
    %% observed text directly (e.g. via HMAC). Reset to <<>> on
    %% each thinking_end so a second thinking block on the same
    %% request gets its own signature input.
    thinking_bytes = <<>> :: binary(),
    %% Set when the request was already failed with an
    %% `erllama_error` (e.g. backend contract violation). The
    %% finish path skips the `erllama_done` send in that case so
    %% the caller doesn't see both.
    errored = undefined :: term() | undefined,
    %% Anthropic-style cache delta: tokens this request added to
    %% cache that weren't already there. Tracks the largest save
    %% contribution above the warm prefix seen during the request
    %% lifetime. Combined with `cache_hit_prefix_len` (which is the
    %% read side) it powers the `cache_delta` map surfaced on
    %% `completion_result()`, `stats()`, and `prefill_result()`.
    cache_delta_created = 0 :: non_neg_integer(),
    %% Sticky-seq session identifier. When set, `finish_req` skips
    %% the usual `release_seq` so the seq_id's KV cells stay live
    %% for the next request on the same session. `undefined` means
    %% the request is one-shot; the seq returns to the idle pool
    %% on finish as before.
    session_id = undefined :: term() | undefined,
    %% Caller-side thinking-phase cap (`undefined` means no cap).
    %% Counted in delivered `{thinking_delta, _}` payloads, not raw
    %% thinking_token step results, so an empty detokenisation does
    %% not consume the budget.
    thinking_budget = undefined :: pos_integer() | undefined,
    %% Number of `{thinking_delta, _}` payloads delivered so far for
    %% this request. Compared against `thinking_budget` after each
    %% emit; on overflow the scheduler synthesises the
    %% `erllama_thinking_end` close immediately.
    thinking_count = 0 :: non_neg_integer(),
    %% Verified static-prefix (end-of-tools) boundary from the server:
    %% the token offset where the cold path forces an `agent_prefix`
    %% checkpoint. The head's rendered byte length (for the warm re-pin
    %% byte compare) is derived from this offset engine-side, where the
    %% prompt tokens already live. `undefined` when the server supplied
    %% no verified boundary.
    prefix_checkpoint_len = undefined :: non_neg_integer() | undefined,
    %% Set after the budget-triggered `thinking_end`. Any further
    %% `{thinking_token, _}` step result is treated as a normal
    %% `{token, _, 0}` for the rest of the request so generation
    %% progresses without surfacing further `thinking_delta`s.
    thinking_capped = false :: boolean(),
    %% Ngram speculation. `spec` holds the normalized per-request
    %% config (#{n_match, n_max, n_min}) or `undefined` when the
    %% option is off or one of the admission gates disabled it
    %% (recurrent/hybrid family, thinking, logprobs, backend veto).
    spec = undefined :: map() | undefined,
    %% Prompt length at admission; base for indexing `generated`
    %% when computing the delta shipped to the speculator.
    spec_prompt_len = 0 :: non_neg_integer(),
    %% Committed-token index already shipped to the speculator
    %% (the shim's prompt vector holds committed[0..spec_cursor-1]).
    spec_cursor = 0 :: non_neg_integer(),
    %% Stats: draft tokens offered to / accepted by spec_step.
    spec_drafted = 0 :: non_neg_integer(),
    spec_accepted = 0 :: non_neg_integer(),
    %% MTP rounds this request drafted in (alone or with others).
    spec_rounds = 0 :: non_neg_integer(),
    %% True while a speculative round's tokens are committed one by one:
    %% continued saves wait for the end of the round.
    in_spec_round = false :: boolean(),
    %% True when the trim back to context_tokens after a stop inside a
    %% round failed: the KV holds more than the tokens, so the request
    %% neither saves nor pins it.
    kv_untrimmed = false :: boolean(),
    %% False once the backend refused this request's sampler in a
    %% batched MTP round even without guesses (`not_supported'): the
    %% request then keeps every later tick on the ordinary step.
    mtp_batch = true :: boolean(),
    %% Multimodal request state. `media` holds the decoded-input
    %% list ([{image | audio, Bytes}]); `media_prompt` the rendered
    %% prompt binary (media requests carry no token list - the
    %% whole prompt is evaluated by the backend's media_prefill).
    %% `media_state` pending -> done gates op building: a pending
    %% media request emits no step ops and prefills only as the
    %% sole active request. Media requests bypass the KV cache
    %% entirely (no lookup, no saves).
    media = undefined :: [{image | audio, binary()}] | undefined,
    media_prompt = undefined :: binary() | undefined,
    media_add_special = true :: boolean(),
    media_state = undefined :: undefined | pending | done,
    media_n_tokens = 0 :: non_neg_integer(),
    media_n_pos = 0 :: non_neg_integer()
}).

-record(data, {
    rank_monitors = #{} :: map(),
    model_id :: binary(),
    tier_srv :: atom(),
    tier :: ram | disk | ram_file,
    %% Base model fingerprint; constant for the life of the model.
    fingerprint :: <<_:256>>,
    fingerprint_mode :: safe | gguf_chunked | fast_unsafe,
    quant_type :: erllama_cache_key:quant_type(),
    quant_bits :: non_neg_integer(),
    %% Configured hash with the backend's kv_format folded in
    %% (erllama_cache_key:with_kv_format/2).
    ctx_params_hash :: <<_:256>>,
    context_size :: non_neg_integer(),
    policy :: erllama_cache_policy:config(),
    %% Inference backend: erllama_model_stub | erllama_model_llama.
    backend :: module(),
    backend_state :: term(),
    early_stream = false :: boolean(),
    %% Captured at init for list_models metadata.
    loaded_at_monotonic :: integer(),
    %% Best-effort VRAM footprint of the loaded model, in bytes.
    %% 0 when no GPU layers are offloaded or when the backend does
    %% not report enough metadata to derive it.
    vram_estimate_b = 0 :: non_neg_integer(),
    %% Family / GGUF metadata reported by the backend's
    %% extra_metadata/1 under the `family` key (arch, n_ctx_train,
    %% n_params, recurrent, hybrid, ...). Empty for backends that
    %% do not report it (stub).
    family = #{} :: map(),
    %% Auto-fit result reported by the backend at load
    %% (#{fit => ok | failed, n_gpu_layers, n_ctx, ...});
    %% `undefined` when the fit option was off. Surfaced in
    %% model_info/1 under `fit`.
    fit_info = undefined :: map() | undefined,
    %% Multimodal projector modalities reported by the backend at
    %% load (#{vision, audio}); `undefined` when the model has no
    %% mmproj. Gates media-bearing requests at admission.
    media_caps = undefined :: map() | undefined,
    %% Optional chat template source overriding the one in the GGUF
    %% (load config `chat_template'); `undefined' uses the model's own.
    chat_template = undefined :: binary() | undefined,
    %% Attached LoRA adapters. Each entry holds the backend's opaque
    %% handle, the file sha256 (for cache-key derivation), and the
    %% current scale. effective_fp = sha256(fingerprint || sorted
    %% pairs of sha+scale). Recomputed on every attachment change.
    adapters = [] :: [#{handle := term(), sha := <<_:256>>, scale := float()}],
    effective_fp :: <<_:256>>,
    %% In-flight requests indexed by seq_id. Empty when the model
    %% is idle.
    req_table = #{} :: #{non_neg_integer() => #req{}},
    %% Free list of seq_ids available for admission. Initialised to
    %% [0, 1, ..., n_seq_max - 1] at init/1; head-pop on admit,
    %% head-push on finish.
    idle_seq_ids = [0] :: [non_neg_integer()],
    %% Total seq_ids available; mirrors `context_opts.n_seq_max`.
    %% Default 1 keeps single-tenant behaviour bit-identical.
    n_seq_max = 1 :: pos_integer(),
    %% Maximum total tokens per step tick. Bounds the co-batched
    %% llama_decode so the NIF never exceeds the context's n_batch.
    %% Mirrors `context_opts.n_batch`; step_tick slices prefill rows
    %% if needed to fit.
    total_batch_budget = 512 :: pos_integer(),
    %% Snapshot of the last cache hit for the obs row. Updated on
    %% admission; survives across requests so external routers can
    %% read it between admissions.
    last_cache_hit_kind = undefined :: cache_hit_kind() | undefined,
    last_cache_hit_prefix_len = 0 :: non_neg_integer(),
    %% Snapshot of the sampler-config map fed to backend:sampler_new
    %% on the most recent admission. Test-visible via
    %% `get_last_sampler_cfg/1`.
    last_sampler_cfg = undefined :: map() | undefined,
    %% Test-visible holdover so erllama_sampler_tests can inspect
    %% the current sampler_ref after a complete returns.
    last_sampler_ref = undefined :: term() | undefined,
    dspark = undefined :: undefined | {dspark, term()},
    %% Per-model ngram speculator: {NormalizedCfg, SpecRef} once the
    %% first speculative request created it, reused while requests
    %% carry the same config (the shared ngram table persisting
    %% across requests is the point: re-sent transcripts draft
    %% immediately). Recreated on a config change only when no
    %% spec-enabled request is in flight.
    spec = undefined :: undefined | {map(), term()},
    %% FIFO queue of admits that arrived while idle_seq_ids was
    %% empty. Each entry is one of:
    %%   {complete, From, Prompt, Opts}
    %%   {prefill_only, From, PromptTokens, Opts}
    %%   {infer, From, Tokens, Params, CallerPid}
    pending = [] :: [pending_request()],
    %% Sticky-seq map: when a request carries `session_id` (any term),
    %% its seq_id is pinned to the session across requests so the
    %% KV cells stay live. Value carries the seq_id and the post-
    %% finish context tokens, used on the next admission to decide
    %% whether the new prompt extends the stored prefix (truncate-
    %% and-prefill the suffix in place) or replaces it (evict the
    %% sticky seq and fall back to normal admission). Sessions
    %% persist until the caller calls `end_session/2` or the
    %% gen_statem terminates.
    session_seq = #{} :: #{
        term() => {
            SeqId :: non_neg_integer(),
            StoredTokens :: [non_neg_integer()],
            %% erlang:monotonic_time() at last pin; recency for idle-pin
            %% reclamation under seq-pool pressure. Not guaranteed >= 0.
            LastUsed :: integer()
        }
    }
}).

%% =============================================================================
%% Public API
%% =============================================================================

-spec start_link(binary(), map()) -> {ok, pid()} | {error, term()}.
start_link(ModelId, Config) when is_binary(ModelId) ->
    gen_statem:start_link(
        {via, erllama_registry, ModelId}, ?MODULE, [ModelId, Config], []
    ).

-spec stop(model()) -> ok.
stop(Model) ->
    gen_statem:stop(via(Model)).

-doc """
Call the model gen_statem. Maps a dead or unknown model to
`{error, not_loaded}` and an expired timeout to `{error, timeout}`
instead of exiting, so every façade function has one error shape for
"this model is not there".
""".
-spec call(model(), term()) -> term() | {error, not_loaded | timeout}.
call(Model, Request) ->
    call(Model, Request, 5000).

-spec call(model(), term(), timeout()) -> term() | {error, not_loaded | timeout}.
call(Model, Request, Timeout) ->
    try
        gen_statem:call(via(Model), Request, Timeout)
    catch
        exit:{noproc, _} -> {error, not_loaded};
        exit:{normal, _} -> {error, not_loaded};
        exit:{shutdown, _} -> {error, not_loaded};
        exit:{{shutdown, _}, _} -> {error, not_loaded};
        exit:{timeout, _} -> {error, timeout}
    end.

-spec complete(model(), binary()) ->
    {ok, completion_result()} | {error, term()}.
complete(Model, Prompt) ->
    complete(Model, Prompt, #{}).

-spec complete(model(), binary(), map()) ->
    {ok, completion_result()} | {error, term()}.
complete(Model, Prompt, Opts) ->
    call(Model, {complete, Prompt, Opts}, infinity).

-doc """
Decode a prompt into KV state and fire a finish save, without
sampling any output tokens. Returns the `finish_key` so the caller
can hand it as `parent_key` to a subsequent `complete/3` or
`infer/4` for byte-exact warm restore.

`PromptTokens` is the prompt as a list of token ids. Tokenisation
is the caller's responsibility (use `tokenize/2` or apply a chat
template first). The cache behaviour mirrors `complete/3`: an exact
or longest-prefix warm restore is taken when available, otherwise
the prompt is prefilled cold.

`finish_key` is `undefined` if the finish save was suppressed
because the token count is below the configured `min_tokens`.
""".
-spec prefill_only(model(), [non_neg_integer()]) ->
    {ok, prefill_result()} | {error, term()}.
prefill_only(Model, PromptTokens) when is_list(PromptTokens) ->
    prefill_only(Model, PromptTokens, #{}).

-spec prefill_only(model(), [non_neg_integer()], map()) ->
    {ok, prefill_result()} | {error, term()}.
prefill_only(Model, PromptTokens, Opts) when is_list(PromptTokens), is_map(Opts) ->
    call(Model, {prefill_only, PromptTokens, Opts}, infinity).

-doc """
Streaming inference. Admits a request and immediately returns a
unique `reference()`; tokens are delivered to `CallerPid` via
asynchronous messages:

- `{erllama, Ref, {token, binary()}}` per generated token (text
  fragment; suppressed when the detokenized binary is empty)
- `{erllama, Ref, {token_id, integer()}}` per generated token (always
  delivered, including for tokens whose text fragment is empty)
- `{erllama, Ref, {thinking, binary()}}` / `{erllama, Ref,
  {thinking_end, Sig}}` for extended-thinking blocks
- `{erllama, Ref, {done, stats()}}` on completion
- `{erllama, Ref, {error, term()}}` on failure

`Tokens` is the prompt as a list of token ids - tokenisation is the
caller's responsibility (use `tokenize/2` or apply a chat template
first). `Params` is an `infer_params()` map.

Calls that arrive while a previous request is in flight are queued
FIFO. The reply `{ok, Ref}` is sent as soon as the call is admitted;
streaming events follow once the queue head advances to this
request.
""".
-spec infer(model(), [non_neg_integer()] | binary(), infer_params(), pid()) ->
    {ok, reference()} | {error, term()}.
infer(Model, Tokens, Params, CallerPid) when
    is_list(Tokens), is_map(Params), is_pid(CallerPid)
->
    call(Model, {infer, Tokens, Params, CallerPid}, infinity);
infer(Model, Prompt, Params, CallerPid) when
    is_binary(Prompt), is_map(Params), is_pid(CallerPid), is_map_key(media, Params)
->
    %% Media-bearing request: the prompt travels as the rendered
    %% binary (one media marker per item); the backend evaluates it
    %% whole via media_prefill.
    call(Model, {infer, Prompt, Params, CallerPid}, infinity).

-doc """
Streaming inference that extends a pinned sticky session by prefilling
`SuffixTokens` directly onto the session's already-resident KV cells,
without re-rendering or re-tokenising the prior turns and without the
prompt prefix-equality check `infer/4` performs.

`Opts` must carry `session_id` (identifying a previously pinned
session) and `caller_pid` (where streaming events are sent). All other
`infer_params()` keys are honoured (`response_tokens`, `temperature`,
`top_p`, `grammar`, `thinking`, `thinking_budget_tokens`,
`stop_sequences`, ...). `parent_key` is ignored on this path because
no cache lookup runs.

Contract: the caller asserts that `SuffixTokens` is the exact
tokenised tail to append on top of the session's stored prefix. The
engine performs no prefix equality check. If the suffix is wrong the
generation will be garbage tokens, but engine state stays consistent.

Use this primitive when the chat template renders different role
markers depending on history length, so the retokenised prefix on
turn N would not equal the stored tokens from turn N-1 and the
sticky path in `infer/4` would fall through to a cold admission.

Errors:

- `{error, no_session}`: `session_id` is unknown (no prior turn
  pinned this session, or it was released).
- `{error, sticky_busy}`: the session's seq is currently in flight
  with an earlier request.
- `{error, {transcript_mismatch, Detail}}`: `Opts` carried
  `expect_committed` and it did not equal the session's stored
  committed tokens (see below). The seq stays pinned; nothing is
  prefilled.

`Opts` may carry `expect_committed => [token_id()]`: the caller's
view of the tokens the session has already committed. When present it
must equal the session's stored context exactly (reconstruct it from
the prior turn's `Stats.generated`), otherwise the call fails with
`{error, {transcript_mismatch, #{stored_len, expected_len, diverge_at}}}`
instead of prefilling a bad splice. `diverge_at` is the first index
where the lists differ (or the shorter length when one is a prefix).
Omit it to keep the historical "trust the tail" behaviour.

Streaming wire shape and `Stats` are identical to `infer/4`. On
success `Stats.cache_hit_kind` is `continuation`,
`Stats.cache_delta.read` equals the length of the session's stored
tokens before the call, and `Stats.cache_delta.created` equals
`length(SuffixTokens) + completion_tokens`.

See the "Sticky sessions" example in the guides for the recommended
caller pattern (slice the rendered prompt at the prior turn's
`committed_tokens` count and pass the tail).
""".
-spec continue(model(), [non_neg_integer()], map()) ->
    {ok, reference()}
    | {error, no_session | sticky_busy | {transcript_mismatch, map()} | term()}.
continue(Model, SuffixTokens, Opts) when is_list(SuffixTokens), is_map(Opts) ->
    case maps:find(session_id, Opts) of
        error ->
            {error, no_session};
        {ok, _} ->
            case maps:find(caller_pid, Opts) of
                error ->
                    {error, {missing_opt, caller_pid}};
                {ok, Pid} when is_pid(Pid) ->
                    call(Model, {continue, SuffixTokens, Opts}, infinity);
                {ok, _} ->
                    {error, {missing_opt, caller_pid}}
            end
    end.

-doc """
Cancel an in-flight streaming inference. Idempotent and fire-and-
forget: returns `ok` even if the ref is unknown (already finished or
never existed). The cancellation is observed at the next
inter-token boundary; the model emits a final `{erllama, Ref,
{done, Stats}}` with `cancelled => true` after the running decode step
completes.
""".
-spec cancel(reference()) -> ok.
cancel(Ref) when is_reference(Ref) ->
    case erllama_inflight:lookup(Ref) of
        {ok, ModelPid} ->
            %% Best-effort: interrupt an in-flight decode promptly
            %% rather than waiting out the per-step budget. Only takes
            %% effect if a decode is actually running and the backend
            %% has an interruptible context; otherwise the cast below
            %% is honoured at the next tick (the existing path).
            _ =
                case erllama_inflight:get_abort_handle(ModelPid) of
                    {ok, Ctx} ->
                        try
                            erllama_nif:request_abort(Ctx)
                        catch
                            _:_ -> ok
                        end;
                    undefined ->
                        ok
                end,
            gen_statem:cast(ModelPid, {cancel, Ref}),
            ok;
        {error, not_found} ->
            ok
    end.

-spec end_session(model(), term()) -> ok.
end_session(Model, SessionId) ->
    call(Model, {end_session, SessionId}, infinity).

-doc """
Fork a sticky session: duplicate `SrcSessionId`'s live KV cells into
a fresh seq registered under `NewSessionId`. Both sessions then
evolve independently. The copy carries no logits, so the forked
session's FIRST request must extend the stored transcript (the
suffix prefill regenerates them). Never queues: with no seq
available (after LRU idle-pin reclamation that skips the source)
the reply is `{error, seq_capacity}`.
""".
-spec fork_session(model(), term(), term()) ->
    ok
    | {error,
        no_session
        | session_exists
        | sticky_busy
        | seq_capacity
        | not_supported
        | seq_cp_failed
        | term()}.
fork_session(Model, SrcSessionId, NewSessionId) ->
    call(Model, {fork_session, SrcSessionId, NewSessionId}, infinity).

%% Recovery primitive. Uses a 5 s timeout so it stays reachable when
%% the engine's hot path is wedged. Force-fails any in-flight req on
%% the session's seq, drops the sticky mapping, returns the seq to
%% the idle pool. `noproc` exits propagate; `timeout` is converted
%% to `{error, timeout}` so the caller has a clean fall-through.
-spec reset_session(model(), term()) ->
    {ok, recovered | not_found} | {error, timeout}.
reset_session(Model, SessionId) ->
    call(Model, {reset_session, SessionId}, 5000).

-spec status(model()) -> idle | prefilling | generating | {error, not_loaded | timeout}.
status(Model) ->
    call(Model, status).

-doc """
Fire an `evict` save of the live context of every in-flight request
and return; the requests keep running and nothing is released, so a
later admission can resume from the saved row. Reached through
`erllama:evict/1`. No-op when the model is idle with no live context.
""".
-spec evict(model()) -> ok | {error, not_loaded | timeout}.
evict(Model) ->
    call(Model, evict, save_timeout()).

-doc """
Fire a `shutdown` save of the live context of every in-flight request
and return; the requests keep running. `erllama:unload/1` and the
application's `prep_stop` hook call it so that work survives an
unload or a graceful stop.
""".
-spec shutdown(model()) -> ok | {error, not_loaded | timeout}.
shutdown(Model) ->
    call(Model, shutdown, save_timeout()).

-doc """
Snapshot of the model's metadata.

Returns a `model_info()` map with status, context size, quantisation,
backend, fingerprint, and tier. Safe to call from any state - the
gen_statem handles it as a common event without disrupting in-flight
inference.
""".
-spec model_info(model()) -> model_info() | {error, not_loaded | timeout}.
model_info(Model) ->
    call(Model, model_info).

-doc """
Tokenise a string using the model's tokenizer. Returns a list of
token IDs. Safe to call concurrently with `complete/2,3`; tokenisation
runs against the model's static vocabulary, not the live KV cache.

With a model id and a backend that shares its state (the llama.cpp
backend does), it runs in the caller's process, so it does not wait
for the decode step of a model that is generating. With a pid, it goes
through the model process.
""".
-spec tokenize(model(), binary()) ->
    {ok, [non_neg_integer()]} | {error, term()}.
tokenize(Model, Text) when is_binary(Text) ->
    case shared(Model) of
        {_Pid, {Mod, S}} -> shared_result(guarded(fun() -> wrap_ok(Mod:tokenize(S, Text)) end));
        undefined -> call(Model, {tokenize, Text}, infinity)
    end.

-spec tokenize(model(), binary(), map()) ->
    {ok, [non_neg_integer()]} | {error, term()}.
tokenize(Model, Text, Opts) when is_binary(Text), is_map(Opts) ->
    case shared(Model) of
        {_Pid, {Mod, S}} ->
            shared_result(
                guarded(fun() -> wrap_ok(backend_tokenize_with_opts(Mod, S, Text, Opts)) end)
            );
        undefined ->
            call(Model, {tokenize, Text, Opts}, infinity)
    end.

-doc """
Detokenise a list of token IDs back to a string. Safe to call
concurrently with `complete/2,3`.
""".
-spec detokenize(model(), [non_neg_integer()]) ->
    {ok, binary()} | {error, term()}.
detokenize(Model, Tokens) when is_list(Tokens) ->
    case shared(Model) of
        {_Pid, {Mod, S}} -> shared_result(guarded(fun() -> wrap_ok(Mod:detokenize(S, Tokens)) end));
        undefined -> call(Model, {detokenize, Tokens}, infinity)
    end.

-doc """
Detokenise with options: `remove_special` strips a leading BOS /
trailing EOS when the model is configured to add them,
`unparse_special` renders special tokens into the output (the
arity-2 form drops them).
""".
-spec detokenize(model(), [non_neg_integer()], map()) ->
    {ok, binary()} | {error, term()}.
detokenize(Model, Tokens, Opts) when is_list(Tokens), is_map(Opts) ->
    case shared(Model) of
        {_Pid, {Mod, S}} ->
            shared_result(
                guarded(fun() -> wrap_ok(backend_detokenize_with_opts(Mod, S, Tokens, Opts)) end)
            );
        undefined ->
            call(Model, {detokenize, Tokens, Opts}, infinity)
    end.

-doc """
Special / FIM vocab token map for the loaded model; see
`erllama_nif:vocab_info/1` for the keys. `{error, not_supported}`
for backends without a real vocabulary (the stub).
""".
-spec vocab_info(model()) -> {ok, map()} | {error, term()}.
vocab_info(Model) ->
    call(Model, vocab_info).

-doc """
Render a normalised chat request through the model's chat template
and tokenise in one step. The Request map carries `messages`,
`system`, and `tools`; the per-model template decides where each
field lands in the prompt.

Returns `{error, not_supported}` if the backend does not implement
chat templating.
""".
-spec apply_chat_template(model(), erllama_model_backend:chat_request()) ->
    {ok, [non_neg_integer()]} | {error, term()}.
apply_chat_template(Model, Request) when is_map(Request) ->
    call(Model, {apply_chat_template, Request}, infinity).

%% Build a chat_params_ref + render map (prompt plus the template's
%% synthesized constraint set: grammar, lazy triggers, additional
%% stops, generation prompt, thinking tags) for this model. `Inputs'
%% is the map fed verbatim to `erllama_chat:apply/2'. Returns
%% `{ok, ParamsRef, Render}'.
%%
%% Once the model process has built the templates (its first
%% chat_apply), later renders run in the caller's process.
chat_apply(Model, Inputs) when is_map(Inputs) ->
    Cached =
        case shared(Model) of
            {Pid, _} -> erllama_chat_cache:cached(Model, Pid);
            undefined -> not_found
        end,
    case Cached of
        {ok, Templates} -> guarded(fun() -> erllama_chat:apply(Templates, Inputs) end);
        not_found -> call(Model, {chat_apply, Inputs}, infinity)
    end.

%% The state the backend shares for calls from other processes
%% (shared_state/1), published in the registry at init.
shared(ModelId) when is_binary(ModelId) -> erllama_registry:shared(ModelId);
shared(_Pid) -> undefined.

%% The model was freed between the registry lookup and the call (an
%% unload in progress): the same answer the model process gives once
%% it is gone.
shared_result({error, released}) -> {error, not_loaded};
shared_result(Result) -> Result.

publish_shared(ModelId, Backend, BState) ->
    case erlang:function_exported(Backend, shared_state, 1) of
        true ->
            erllama_registry:set_shared(ModelId, {Backend, Backend:shared_state(BState)});
        false ->
            ok
    end.

%% Drop every chat-cache entry for this model. Called on model
%% terminate so the cache does not extend templates_ref / params_ref
%% lifetimes past unload.
chat_purge(Model) ->
    call(Model, chat_purge).

-doc """
Compute an embedding vector for the given prompt tokens.

Returns `{error, busy}` while the model has requests in flight, and
from the llama.cpp backend while a pinned session holds sequence 0.
""".
-spec embed(model(), [non_neg_integer()]) ->
    {ok, [float()]} | {error, term()}.
embed(Model, Tokens) when is_list(Tokens) ->
    call(Model, {embed, Tokens}, infinity).

-doc """
Embedding vectors for several token lists in one call to the model
process. Stops at the first backend error. Busy as `embed/2` is.
""".
-spec embed_batch(model(), [[non_neg_integer()]]) ->
    {ok, [[float()]]} | {error, term()}.
embed_batch(Model, TokenLists) when is_list(TokenLists) ->
    call(Model, {embed_batch, TokenLists}, infinity).

-doc """
Load a LoRA adapter from a GGUF file and attach it to the model
with scale 1.0. Returns an opaque handle the caller threads into
`unload_adapter/2` and `set_adapter_scale/3`. The adapter's sha256 is
folded into the effective fingerprint so cache rows produced under
this adapter never collide with rows from a different adapter set.
""".
-spec load_adapter(model(), file:filename_all()) ->
    {ok, term()} | {error, term()}.
load_adapter(Model, Path) ->
    call(Model, {load_adapter, Path}, infinity).

-doc """
Detach + free a previously loaded adapter. Idempotent: a second call
on the same handle returns `ok`.
""".
-spec unload_adapter(model(), term()) -> ok | {error, term()}.
unload_adapter(Model, Handle) ->
    call(Model, {unload_adapter, Handle}).

-doc """
Change an attached adapter's scale. Re-applies the full set on the
underlying context.
""".
-spec set_adapter_scale(model(), term(), float()) -> ok | {error, term()}.
set_adapter_scale(Model, Handle, Scale) when is_number(Scale) ->
    call(Model, {set_adapter_scale, Handle, float(Scale)}).

-doc """
List currently attached adapters as `[#{handle => H, scale => F}]`.
The handle is the same opaque value `load_adapter/2` returned.
""".
-spec list_adapters(model()) ->
    [#{handle := term(), scale := float()}] | {error, not_loaded | timeout}.
list_adapters(Model) ->
    call(Model, list_adapters).

%% =============================================================================
%% gen_statem callbacks
%% =============================================================================

callback_mode() -> [state_functions, state_enter].

%% Test-only: returns the current backend state. Used by sampler
%% plumbing tests to assert that configure_sampler/2 lands the right
%% map on the stub backend. Not part of the public API; the test
%% suite is the only caller.
-doc false.
get_backend_state(Model) ->
    {_State, Data} = sys:get_state(via(Model)),
    Data#data.backend_state.

%% Test-only: returns the sampler-config map the most recent admit
%% passed into backend:sampler_new/2. `undefined` if no sampler has
%% been built (fresh model, or last request was prefill_only). Used
%% by erllama_sampler_tests to verify the cfg projection without
%% poking at the opaque sampler_ref.
-doc false.
get_last_sampler_cfg(Model) ->
    {_State, Data} = sys:get_state(via(Model)),
    Data#data.last_sampler_cfg.

%% Test-only: returns the current per-request sampler_ref or
%% `undefined`. Used to assert the ref is freed at finish.
-doc false.
get_request_sampler_ref(Model) ->
    {_State, Data} = sys:get_state(via(Model)),
    Data#data.last_sampler_ref.

%% Test-only: returns the resolved policy map. Used to assert
%% defaults (e.g. `prefill_chunk_size`) without poking record
%% layout from the test module.
-doc false.
get_policy(Model) ->
    {_State, Data} = sys:get_state(via(Model)),
    Data#data.policy.

%% Snapshot of the cache key triple a probe needs to hit the
%% cache for this model's current state. Effective fingerprint
%% (with attached LoRA composition) so the lookup matches what
%% runtime requests would hit.
-spec cache_key_meta(model()) ->
    #{fingerprint := binary(), quant_type := atom(), ctx_params_hash := binary()}
    | {error, not_loaded | timeout}.
cache_key_meta(Model) ->
    call(Model, cache_key_meta).

%% Speculative-decoding verifier. Synchronous; runs the verifier
%% pass against the model's context and returns
%% {ok, AcceptedCount, NextToken}. Only allowed when the model
%% gen_statem is idle: a concurrent in-flight infer would have its
%% context state mutated by the verify pass, so we reject from
%% other states with {error, busy}.
-spec verify(
    model(),
    [erllama_nif:token_id()],
    [erllama_nif:token_id()],
    pos_integer()
) ->
    {ok, non_neg_integer(), erllama_nif:token_id() | eos} | {error, term()}.
verify(Model, PrefixTokens, Candidates, K) ->
    call(Model, {verify, PrefixTokens, Candidates, K}, infinity).

init([ModelId, Config0]) ->
    %% Hand the model id to the backend too (the facade strips it
    %% from the user config): the llama backend tags load-progress
    %% messages with it.
    Config = Config0#{model_id => ModelId},
    Backend = maps:get(backend, Config, erllama_model_stub),
    case Backend:init(Config) of
        {ok, BState} ->
            Data = build_init_data(ModelId, Config, Backend, BState),
            case attach_draft(Data) of
                {ok, Ready} ->
                    ok = obs_install_initial(Ready),
                    ok = publish_abort_handle(Ready),
                    ok = publish_shared(ModelId, Backend, BState),
                    {ok, idle, Ready};
                {error, Why} ->
                    Backend:terminate(BState),
                    {stop, {draft_model, Why}}
            end;
        {error, Reason} ->
            {stop, Reason}
    end.

monitor_ranks(#{backend := erllama_model_tp, tp_worker := W} = Config) ->
    Pids = [W | [P || {P, _} <- maps:get(tp_followers, Config, [])]],
    maps:from_list([{monitor(process, P, [{tag, tp_rank_down}]), P} || P <- Pids]);
monitor_ranks(_) ->
    #{}.

build_init_data(ModelId, Config, Backend, BState) ->
    CtxOpts = maps:get(context_opts, Config, #{}),
    NSeqMax = maps:get(n_seq_max, CtxOpts, 1),
    NBatch = maps:get(n_batch, CtxOpts, 512),
    Meta = backend_extra_metadata(Backend, BState),
    %% A configured fingerprint wins; otherwise the one the backend
    %% derived from the model file. Only a backend with no file (the
    %% stub) falls back to the shared zero default.
    Fp = maps:get(fingerprint, Config, maps:get(fingerprint, Meta, default_fingerprint())),
    {QuantType, QuantBits} = configured_quant(Config, Meta),
    #data{
        rank_monitors = monitor_ranks(Config),
        model_id = ModelId,
        tier_srv = maps:get(tier_srv, Config, erllama_cache_ram),
        tier = maps:get(tier, Config, ram),
        fingerprint = Fp,
        fingerprint_mode = maps:get(
            fingerprint_mode, Config, application:get_env(erllama, fingerprint_mode, gguf_chunked)
        ),
        quant_type = QuantType,
        quant_bits = QuantBits,
        ctx_params_hash = erllama_cache_key:with_kv_format(
            maps:get(ctx_params_hash, Config, default_ctx_params_hash()),
            maps:get(kv_format, Meta, undefined)
        ),
        context_size = maps:get(context_size, Config, 4096),
        policy = resolve_policy(Config, NBatch),
        backend = Backend,
        backend_state = BState,
        early_stream =
            lists:member(Backend, [erllama_model_llama, erllama_model_tp, erllama_model_stub]) andalso
                maps:get(early_stream_token, Config, false) andalso
                not maps:is_key(thinking_markers, Config) andalso
                not maps:is_key(tp_rank, maps:get(model_opts, Config, #{})),
        chat_template = maps:get(chat_template, Config, undefined),
        adapters = [],
        effective_fp = Fp,
        loaded_at_monotonic = erlang:monotonic_time(nanosecond),
        vram_estimate_b = compute_vram_estimate(Meta),
        family = maps:get(family, Meta, #{}),
        dspark =
            case maps:get(draft_variant, Meta, none) of
                dspark -> {dspark, undefined};
                _ -> undefined
            end,
        fit_info = maps:get(fit, Meta, undefined),
        media_caps = maps:get(mmproj, Meta, undefined),
        req_table = #{},
        idle_seq_ids = lists:seq(0, NSeqMax - 1),
        n_seq_max = NSeqMax,
        total_batch_budget = max(1, NBatch)
    }.

%% The head observes ordinary prefills too. Bind it before the first
%% admission, including a cache restore or a request that disables drafting.
attach_draft(#data{dspark = undefined} = Data) ->
    {ok, Data};
attach_draft(Data) ->
    Cfg = #{type => dspark, n_max => 2, n_seq => Data#data.n_seq_max},
    case backend_call(Data, spec_new, [Cfg]) of
        {ok, Ref} -> {ok, Data#data{dspark = {dspark, Ref}}};
        {error, _} = E -> E
    end.

%% Quant type and bits for cache keys and model_info. A configured
%% `quant_type` wins (with `quant_bits` defaulting to 16 as before);
%% otherwise both come from the model file's ftype, falling back to
%% f16 / 16 for backends that report none (the stub).
configured_quant(#{quant_type := QT} = Config, _Meta) ->
    {QT, maps:get(quant_bits, Config, 16)};
configured_quant(Config, Meta) ->
    FType = maps:get(ftype, maps:get(family, Meta, #{}), -1),
    {QT, Bits} =
        case erllama_cache_key:from_ftype(FType) of
            undefined -> {f16, 16};
            Detected -> Detected
        end,
    {QT, maps:get(quant_bits, Config, Bits)}.

%% Backend-reported load-time metadata (byte size, layer counts,
%% family map). Backends without the optional callback get #{}.
backend_extra_metadata(Backend, BState) ->
    case erlang:function_exported(Backend, extra_metadata, 1) of
        false -> #{};
        true -> Backend:extra_metadata(BState)
    end.

%% Best-effort VRAM footprint from the load-time metadata. Missing
%% keys yield 0.
compute_vram_estimate(Meta) ->
    Size = maps:get(model_size_bytes, Meta, 0),
    Total = maps:get(total_layers, Meta, 0),
    NGpu = maps:get(n_gpu_layers, Meta, -1),
    case {Size, Total, NGpu} of
        {0, _, _} -> 0;
        {_, 0, _} -> 0;
        %% Negative = llama's "all layers" default; an explicit 0
        %% offloads nothing.
        {_, _, NG} when NG < 0 -> Size;
        {_, _, 0} -> 0;
        {_, T, NG} when NG >= T -> Size;
        {S, T, NG} -> (S * NG) div T
    end.

%% Per-model policy. Caller can override any subset; missing keys
%% fall back to the app env defaults declared in `erllama.app.src`.
%%
%% `prefill_chunk_size` defaults to `max(64, NBatch div 4)` so a
%% long prompt doesn't monopolise the batch and stall concurrent
%% decoders. Pass `infinity` to disable per-row chunking (the per-
%% tick batch budget still applies).
resolve_policy(Config, NBatch) ->
    Defaults = #{
        min_tokens => application:get_env(erllama, min_tokens, 512),
        cold_min_tokens => application:get_env(erllama, cold_min_tokens, 512),
        cold_max_tokens => application:get_env(erllama, cold_max_tokens, 30000),
        continued_interval => application:get_env(erllama, continued_interval, 2048),
        boundary_trim_tokens => application:get_env(erllama, boundary_trim_tokens, 32),
        boundary_align_tokens => application:get_env(erllama, boundary_align_tokens, 2048),
        session_resume_wait_ms => application:get_env(
            erllama, session_resume_wait_ms, 500
        ),
        prefill_chunk_size => max(64, NBatch div 4)
    },
    maps:merge(Defaults, maps:get(policy, Config, #{})).

terminate(Reason, _State, #data{model_id = ModelId, backend = B, backend_state = S} = Data) ->
    ok = fail_callers_on_stop(Reason, Data),
    _ = erllama_inflight:obs_delete(ModelId),
    _ = erllama_inflight:delete_abort_handle(self()),
    free_drafters(Data),
    B:terminate(S),
    _ =
        try
            erllama_chat_cache:purge(ModelId)
        catch
            exit:_ -> ok
        end,
    ok;
terminate(_Reason, _State, _Data) ->
    ok.

free_drafters(#data{backend = B, backend_state = S, spec = Spec, dspark = DSpark}) ->
    lists:foreach(
        fun(Ref) ->
            try
                B:spec_free(S, Ref)
            catch
                _:_ -> ok
            end
        end,
        [Ref || {_, Ref} <- [Spec, DSpark], Ref =/= undefined]
    ).

%% A clean stop (unload/1, application stop) would otherwise leave
%% streaming callers and queued admits waiting until their own
%% timeout: tell them the model is gone. Crash paths notify their
%% callers before stopping, so they are left alone here.
fail_callers_on_stop(Reason, Data) when
    Reason =:= normal; Reason =:= shutdown; element(1, Reason) =:= shutdown
->
    ok = fail_all_requests(Data, not_loaded),
    fail_pending_admits(Data, not_loaded);
fail_callers_on_stop(_Reason, _Data) ->
    ok.

%% Placeholder fingerprint when none supplied.
%%
%% Production code must always pass a real fingerprint via
%% `crypto:hash(sha256, ModelBytes)`. The default exists only so the
%% minimal `load_model/1` example in the docs runs without an
%% operator having to compute a hash first.
%%
%% Sharing the default across two distinct models lets the cache
%% accidentally false-hit between them (same default fp + same
%% tokens + same ctx_params -> same key). Hardly anyone hits this
%% in practice because real prompts differ, but it is unsafe under
%% adversarial inputs.
default_fingerprint() ->
    binary:copy(<<0>>, 32).

%% Same caveat as default_fingerprint/0. Pass a real
%% `crypto:hash(sha256, term_to_binary({Nctx, Nbatch}))` in
%% production.
default_ctx_params_hash() ->
    binary:copy(<<0>>, 32).

%% =============================================================================
%% State: idle
%% =============================================================================

idle({call, From}, {complete, Prompt, Opts}, Data) ->
    admit({complete, From, Prompt, Opts}, Data);
idle({call, From}, {prefill_only, PromptTokens, Opts}, Data) ->
    admit({prefill_only, From, PromptTokens, Opts}, Data);
idle({call, From}, {infer, Tokens, Params, CallerPid}, Data) ->
    admit({infer, From, Tokens, Params, CallerPid}, Data);
idle({call, From}, {continue, Suffix, Opts}, Data) ->
    admit_continue({continue, From, Suffix, Opts}, Data);
idle({call, From}, status, Data) ->
    {keep_state, Data, [{reply, From, idle}]};
idle({call, From}, {end_session, SessionId}, Data) ->
    NewData = drop_session(SessionId, Data),
    {keep_state, NewData, [{reply, From, ok}]};
idle({call, From}, {fork_session, SrcSessionId, NewSessionId}, Data) ->
    {Reply, NewData} = do_fork_session(SrcSessionId, NewSessionId, Data),
    {keep_state, NewData, [{reply, From, Reply}]};
idle({call, From}, {verify, PrefixTokens, Candidates, K}, Data) ->
    Reply = run_verify(PrefixTokens, Candidates, K, Data),
    case Reply of
        {ok, _, _, NewBState} ->
            NewData = Data#data{backend_state = NewBState},
            {keep_state, NewData, [{reply, From, public_verify_reply(Reply)}]};
        {error, _} = E ->
            {keep_state, Data, [{reply, From, E}]}
    end;
idle(EventType, EventContent, Data) ->
    handle_common(idle, EventType, EventContent, Data).

%% =============================================================================
%% State: running (one or more in-flight requests)
%% =============================================================================

running(enter, _OldState, _Data) ->
    schedule_tick(),
    keep_state_and_data;
running({call, From}, {complete, Prompt, Opts}, Data) ->
    admit({complete, From, Prompt, Opts}, Data);
running({call, From}, {prefill_only, PromptTokens, Opts}, Data) ->
    admit({prefill_only, From, PromptTokens, Opts}, Data);
running({call, From}, {infer, Tokens, Params, CallerPid}, Data) ->
    admit({infer, From, Tokens, Params, CallerPid}, Data);
running({call, From}, {continue, Suffix, Opts}, Data) ->
    admit_continue({continue, From, Suffix, Opts}, Data);
running({call, From}, status, Data) ->
    %% Phase reported is the dominant phase across in-flight reqs:
    %% if any seq is still prefilling, report `prefilling`; else
    %% `generating`. Empty req_table only happens between ticks.
    Phase = dominant_phase(Data),
    {keep_state, Data, [{reply, From, Phase}]};
running({call, From}, {end_session, SessionId}, Data) ->
    NewData = drop_session(SessionId, Data),
    {keep_state, NewData, [{reply, From, ok}]};
running({call, From}, {fork_session, SrcSessionId, NewSessionId}, Data) ->
    {Reply, NewData} = do_fork_session(SrcSessionId, NewSessionId, Data),
    {keep_state, NewData, [{reply, From, Reply}]};
running({call, From}, {verify, _, _, _}, Data) ->
    %% Verify mutates the live context; refuse while any seq is in
    %% flight to keep the snapshot/restore invariant intact.
    {keep_state, Data, [{reply, From, {error, busy}}]};
running(cast, tick, Data) ->
    step_tick(Data);
running(EventType, EventContent, Data) ->
    handle_common(running, EventType, EventContent, Data).

run_verify(PrefixTokens, Candidates, K, Data) ->
    Backend = Data#data.backend,
    case erlang:function_exported(Backend, verify, 4) of
        false ->
            {error, not_supported};
        true ->
            Backend:verify(Data#data.backend_state, PrefixTokens, Candidates, K)
    end.

public_verify_reply({ok, Accepted, NextToken, _NewBState}) ->
    {ok, Accepted, NextToken}.

%% =============================================================================
%% Admission, sequences and sessions
%%
%% Admitting a request: resolving its sequence (sticky session, continuation,
%% a free sequence or the pending queue), forking sessions, the cache lookup
%% and the warm, cold or ladder setup it leads to, then the #req it runs as.
%% =============================================================================

%% Admit one pending_request(). Resolves which seq_id to use given
%% the request's optional `session_id`: if a prior request on the
%% same session left its KV cells live, we reuse that seq_id and
%% truncate-and-prefill in place. Otherwise pop from idle_seq_ids
%% as before, queueing in `pending` when none are free.
admit(Item, Data) ->
    case resolve_admission_seq(Item, Data) of
        {sticky, SeqId, StoredTokens, NewData} ->
            start_admission(Item, SeqId, {sticky, StoredTokens}, NewData);
        {sticky_partial, SeqId, L, NewData} ->
            start_admission(Item, SeqId, {sticky_partial, L}, NewData);
        {normal, NewData} ->
            admit_normal(Item, NewData);
        {sticky_busy, _SessionId} ->
            From = caller_from_of(Item),
            {keep_state, Data, [{reply, From, {error, sticky_busy}}]}
    end.

%% `continue/3` items take the `admit_continue/2` path, not `admit/2`,
%% so this helper never sees them. The clauses cover only the
%% `pending_request()` shapes that flow through `admit/2`.
caller_from_of({complete, From, _, _}) -> From;
caller_from_of({prefill_only, From, _, _}) -> From;
caller_from_of({infer, From, _, _, _}) -> From.

%% Admission behaviour when no seq_id is free. `block` (default)
%% queues the request and the caller stays parked on its
%% `gen_statem:call` until a seq frees up; `error` fails fast with
%% `{error, seq_capacity}` so a caller that has sized capacity via
%% `model_info/1` (`available_seqs` / `n_seq_max`) can avoid an
%% unbounded wait.
on_full_of({complete, _, _, Opts}) -> maps:get(on_full, Opts, block);
on_full_of({prefill_only, _, _, Opts}) -> maps:get(on_full, Opts, block);
on_full_of({infer, _, _, Params, _}) -> maps:get(on_full, Params, block).

%% Admit a caller-asserted continuation on a pinned sticky session.
%% Unlike `admit/2` this path performs no prompt prefix-equality
%% check: the caller has rendered the new tail and trusts the
%% engine to extend the live KV with it. We only verify that the
%% session id is known and that the pinned seq is not currently
%% in flight.
admit_continue(Item = {continue, From, _Suffix, Opts}, Data) ->
    case maps:find(session_id, Opts) of
        error ->
            {keep_state, Data, [{reply, From, {error, no_session}}]};
        {ok, SessionId} ->
            case maps:find(SessionId, Data#data.session_seq) of
                error ->
                    {keep_state, Data, [{reply, From, {error, no_session}}]};
                {ok, {SeqId, StoredTokens, _LastUsed}} ->
                    admit_continue_pinned(Item, SeqId, StoredTokens, Data)
            end
    end.

%% Continue on a resolved pinned seq: reject if it is in flight, else
%% verify the optional caller-supplied committed transcript before
%% prefilling the new tail.
admit_continue_pinned(
    {continue, From, _Suffix, Opts} = Item, SeqId, StoredTokens, Data
) ->
    case maps:is_key(SeqId, Data#data.req_table) of
        true ->
            {keep_state, Data, [{reply, From, {error, sticky_busy}}]};
        false ->
            case verify_committed(Opts, StoredTokens) of
                ok ->
                    start_admission(Item, SeqId, {continue, StoredTokens}, Data);
                {mismatch, Detail} ->
                    %% Caller's view of the committed transcript diverged
                    %% from what the session holds. Fail fast without
                    %% prefilling; the seq stays pinned so the caller can
                    %% re-sync and retry.
                    {keep_state, Data, [
                        {reply, From, {error, {transcript_mismatch, Detail}}}
                    ]}
            end
    end.

%% Optional guard on continue/3: when the caller supplies its view of
%% the session's committed transcript (`expect_committed`), it must
%% equal the stored context exactly before we append the new suffix.
%% Absent -> trust the tail (the historical continue/3 contract).
verify_committed(Opts, Stored) ->
    case maps:find(expect_committed, Opts) of
        error ->
            ok;
        {ok, Expected} when is_list(Expected) ->
            case Expected =:= Stored of
                true ->
                    ok;
                false ->
                    {mismatch, #{
                        stored_len => length(Stored),
                        expected_len => length(Expected),
                        diverge_at => first_divergence(Expected, Stored, 0)
                    }}
            end
    end.

%% First index at which the two token lists differ, or the length of
%% the shorter list when one is a prefix of the other.
first_divergence([H | T1], [H | T2], N) -> first_divergence(T1, T2, N + 1);
first_divergence(_, _, N) -> N.

admit_normal(Item, Data = #data{idle_seq_ids = []}) ->
    %% No seq_ids available. Default `block` queues the request and
    %% the caller stays parked on gen_statem:call until step_tick
    %% frees a slot and the dispatch path runs this admit. With
    %% `on_full => error` the caller fails fast instead of waiting
    %% on a slot that may never free (e.g. all seqs pinned to other
    %% sticky sessions).
    %% No free seq. First try to reclaim a least-recently-used IDLE pinned
    %% seq (sticky sessions never auto-release, so an idle pin would
    %% otherwise lock the slot forever). Only on genuine capacity (every
    %% seq in flight) fall back to the on_full policy.
    case reclaim_lru_idle_seq(Data) of
        {ok, Data1} ->
            admit_normal(Item, Data1);
        none ->
            case on_full_of(Item) of
                error ->
                    From = caller_from_of(Item),
                    {keep_state, Data, [{reply, From, {error, seq_capacity}}]};
                _ ->
                    NewData = enqueue(Item, Data),
                    case Data#data.req_table of
                        Empty when map_size(Empty) =:= 0 -> {next_state, idle, NewData};
                        _ -> {keep_state, NewData}
                    end
            end
    end;
admit_normal(Item, Data = #data{idle_seq_ids = [SeqId | Rest]}) ->
    start_admission(Item, SeqId, normal, Data#data{idle_seq_ids = Rest}).

start_admission(Item, SeqId, Mode, Data) ->
    case start_request(Item, SeqId, Mode, Data) of
        {ok, NewData, Actions} ->
            {next_state, running, NewData, Actions};
        {error, Reason, From} ->
            %% Sampler build or pre-validation failed. Return the
            %% seq_id to the free list and reply to the caller.
            %% Sticky seqs don't need to return to the idle pool :
            %% they're still owned by their session.
            Data1 =
                case Mode of
                    {sticky, _} -> Data;
                    {sticky_partial, _} -> Data;
                    {continue, _} -> Data;
                    normal -> Data#data{idle_seq_ids = [SeqId | Data#data.idle_seq_ids]}
                end,
            {keep_state, Data1, [{reply, From, {error, Reason}}]}
    end.

%% Resolve the session_id (if any) to a seq_id and the stored tokens
%% from the prior request. Returns one of:
%%   {sticky, SeqId, StoredTokens, NewData}
%%     the session has a live seq and the new prompt continues the
%%     stored tokens (or matches them exactly); admit using SeqId
%%     and skip the kv_unpack step.
%%   {normal, NewData}
%%     no session_id, unknown session, or stored tokens diverge
%%     from the new prompt. In the diverge case the sticky seq is
%%     freed and returned to the idle pool; the caller's normal
%%     admission can pop it.
resolve_admission_seq(Item, Data) ->
    case session_id_of(Item) of
        undefined ->
            {normal, Data};
        SessionId ->
            case maps:find(SessionId, Data#data.session_seq) of
                error ->
                    {normal, Data};
                {ok, {SeqId, StoredTokens, _LastUsed}} ->
                    case maps:is_key(SeqId, Data#data.req_table) of
                        true ->
                            %% Session's seq is currently in flight with
                            %% an earlier request. Concurrent admits on
                            %% the same session_id are out of scope;
                            %% callers are expected to serialise.
                            {sticky_busy, SessionId};
                        false ->
                            resolve_sticky_continuation(
                                SessionId, SeqId, StoredTokens, Item, Data
                            )
                    end
            end
    end.

resolve_sticky_continuation(SessionId, SeqId, StoredTokens, Item, Data) ->
    {ok, Prompt} = prompt_tokens_of(Item, Data),
    case is_strict_prefix_or_equal(StoredTokens, Prompt) of
        true ->
            {sticky, SeqId, StoredTokens, Data};
        false ->
            %% Not a clean extension (re-render, retokenisation, or a
            %% mid-history edit). Reuse the longest common prefix of the
            %% pinned seq's live KV in place: keep cells [0, L), re-prefill
            %% the divergent suffix. L >= max(1, min_tokens) is required -
            %% min_tokens may be 0, and an L = 0 partial would leave the
            %% stale KV uncleared (setup_warm with an empty prefix is a
            %% no-op). Below the floor, fall back to a full cold admit.
            L = longest_common_prefix_len(StoredTokens, Prompt),
            Floor = max(1, maps:get(min_tokens, Data#data.policy, 1)),
            case L >= Floor of
                true ->
                    {sticky_partial, SeqId, L, Data};
                false ->
                    backend_seq_clear_for(SeqId, Data),
                    NewData = Data#data{
                        session_seq = maps:remove(SessionId, Data#data.session_seq),
                        idle_seq_ids = [SeqId | Data#data.idle_seq_ids]
                    },
                    {normal, NewData}
            end
    end.

%% Length of the longest common prefix of two token lists.
longest_common_prefix_len(A, B) -> lcp_len(A, B, 0).

lcp_len([X | As], [X | Bs], N) -> lcp_len(As, Bs, N + 1);
lcp_len(_, _, N) -> N.

backend_seq_clear_for(SeqId, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, seq_rm, 2) of
        true -> Mod:seq_rm(S, SeqId);
        false -> ok
    end.

%% Publish (or clear) the backend's decode-abort handle so cancel/1
%% can interrupt an in-flight decode without the gen_statem. Backends
%% without an interruptible context return `undefined`.
publish_abort_handle(#data{backend = Mod, backend_state = S}) ->
    Handle =
        case erlang:function_exported(Mod, abort_handle, 1) of
            true -> Mod:abort_handle(S);
            false -> undefined
        end,
    case Handle of
        {ok, H} ->
            _ = erllama_inflight:set_abort_handle(self(), H),
            ok;
        undefined ->
            _ = erllama_inflight:delete_abort_handle(self()),
            ok
    end.

%% Recover a wedged/aborted context in place: notify every in-flight
%% caller, recreate the backend context (model stays loaded), reset
%% all per-seq bookkeeping, drop sticky sessions, fail queued admits,
%% and return to idle. `Reason' is the bare backend reason: each
%% caller gets `{error, Reason}'. If the backend cannot recreate its
%% context (or has no reset_context callback) the model stops; it is a
%% temporary child, so it stays down until loaded again.
recover_in_place(Data, Reason) ->
    fail_all_requests(Data, Reason),
    fail_pending_admits(Data, Reason),
    Mod = Data#data.backend,
    case erlang:function_exported(Mod, reset_context, 1) of
        true ->
            free_drafters(Data),
            Cleared = Data#data{spec = undefined, dspark = detached_draft(Data#data.dspark)},
            case Mod:reset_context(Data#data.backend_state) of
                {ok, NewBState} ->
                    Recovered = reset_after_recovery(Cleared, NewBState),
                    case attach_draft(Recovered) of
                        {ok, NewData} ->
                            ok = publish_abort_handle(NewData),
                            ok = obs_refresh(idle, NewData),
                            {next_state, idle, NewData};
                        {error, Why} ->
                            {stop, {recover_failed, {draft_model, Why}}, Recovered}
                    end;
                {error, ResetErr} ->
                    {stop, {recover_failed, ResetErr}, Cleared}
            end;
        false ->
            {stop, {step_failed, Reason}, Data}
    end.

detached_draft(undefined) -> undefined;
detached_draft({dspark, _}) -> {dspark, undefined}.

reset_after_recovery(Data, NewBState) ->
    Data#data{
        backend_state = NewBState,
        req_table = #{},
        session_seq = #{},
        idle_seq_ids = lists:seq(0, Data#data.n_seq_max - 1),
        pending = []
    }.

%% Reply {error, Reason} to every queued (not-yet-admitted) caller so a
%% recovery doesn't leave them parked on their gen_statem:call.
fail_pending_admits(#data{pending = Pending}, Reason) ->
    lists:foreach(
        fun(Item) ->
            case pending_from_of(Item) of
                undefined -> ok;
                From -> _ = gen_statem:reply(From, {error, Reason})
            end
        end,
        Pending
    ),
    ok.

pending_from_of({complete, From, _, _}) -> From;
pending_from_of({prefill_only, From, _, _}) -> From;
pending_from_of({infer, From, _, _, _}) -> From;
pending_from_of({continue, From, _, _}) -> From;
pending_from_of(_) -> undefined.

%% Public end_session handler: drop the session's sticky mapping,
%% free the seq's KV cells, and return the seq to the idle pool.
%% Idempotent: unknown sessions and busy seqs are both no-ops
%% (a busy seq finishes through the normal release path; the
%% caller can re-call end_session after that).
drop_session(SessionId, Data) ->
    case maps:find(SessionId, Data#data.session_seq) of
        error ->
            Data;
        {ok, {SeqId, _StoredTokens, _LastUsed}} ->
            case maps:is_key(SeqId, Data#data.req_table) of
                true ->
                    %% In-flight on this seq; leave the mapping
                    %% alone so the in-flight request finishes
                    %% sanely. Caller can retry end_session later.
                    Data;
                false ->
                    backend_seq_clear_for(SeqId, Data),
                    Data#data{
                        session_seq = maps:remove(SessionId, Data#data.session_seq),
                        idle_seq_ids = [SeqId | Data#data.idle_seq_ids]
                    }
            end
    end.

%% When the seq pool is full, pick the least-recently-used IDLE pinned
%% session (its seq has no in-flight request) and free its seq via
%% drop_session/2 (clears KV, returns the seq to idle_seq_ids). Returns
%% {ok, Data'} when a pin was reclaimed, or `none` when every seq is
%% genuinely in flight (true capacity). The reclaimed session re-admits
%% cold (or warm-restores from the tiered cache) on its next turn; the
%% in-flight session is never reclaimed (it is in req_table).
reclaim_lru_idle_seq(#data{session_seq = SS, req_table = RT} = Data) ->
    Idle = [
        {LastUsed, SessionId}
     || {SessionId, {SeqId, _Toks, LastUsed}} <- maps:to_list(SS),
        not maps:is_key(SeqId, RT)
    ],
    case lists:sort(Idle) of
        [{_LastUsed, SessionId} | _] -> {ok, drop_session(SessionId, Data)};
        [] -> none
    end.

%% Fork handler: validate, allocate a destination seq (idle pool,
%% then LRU idle-pin reclamation that never evicts the source), copy
%% the KV via the backend's optional seq_cp/3, and register the new
%% session with the source's stored tokens. Never queues.
do_fork_session(SrcSessionId, NewSessionId, Data) ->
    case maps:find(SrcSessionId, Data#data.session_seq) of
        error ->
            {{error, no_session}, Data};
        {ok, {SrcSeq, StoredTokens, _LastUsed}} ->
            Busy = maps:is_key(SrcSeq, Data#data.req_table),
            Exists = maps:is_key(NewSessionId, Data#data.session_seq),
            fork_checked(
                Busy, Exists, SrcSessionId, NewSessionId, SrcSeq, StoredTokens, Data
            )
    end.

fork_checked(true, _Exists, _Src, _New, _SrcSeq, _Tokens, Data) ->
    {{error, sticky_busy}, Data};
fork_checked(false, true, _Src, _New, _SrcSeq, _Tokens, Data) ->
    {{error, session_exists}, Data};
fork_checked(false, false, SrcSessionId, NewSessionId, SrcSeq, StoredTokens, Data) ->
    case fork_alloc_seq(SrcSessionId, Data) of
        {ok, DstSeq, Data1} ->
            fork_copy(NewSessionId, SrcSeq, DstSeq, StoredTokens, Data1);
        {error, _} = E ->
            {E, Data}
    end.

fork_alloc_seq(_SrcSessionId, #data{idle_seq_ids = [SeqId | Rest]} = Data) ->
    {ok, SeqId, Data#data{idle_seq_ids = Rest}};
fork_alloc_seq(SrcSessionId, #data{idle_seq_ids = []} = Data) ->
    case reclaim_lru_idle_seq_except(SrcSessionId, Data) of
        {ok, Data1} -> fork_alloc_seq(SrcSessionId, Data1);
        none -> {error, seq_capacity}
    end.

%% LRU idle-pin reclamation that never evicts `Except` (the fork's
%% own source session).
reclaim_lru_idle_seq_except(Except, #data{session_seq = SS, req_table = RT} = Data) ->
    Idle = [
        {LastUsed, SessionId}
     || {SessionId, {SeqId, _Toks, LastUsed}} <- maps:to_list(SS),
        SessionId =/= Except,
        not maps:is_key(SeqId, RT)
    ],
    case lists:sort(Idle) of
        [{_LastUsed, SessionId} | _] -> {ok, drop_session(SessionId, Data)};
        [] -> none
    end.

fork_copy(NewSessionId, SrcSeq, DstSeq, StoredTokens, Data) ->
    case backend_seq_cp(SrcSeq, DstSeq, Data) of
        ok ->
            NewData = Data#data{
                session_seq = (Data#data.session_seq)#{
                    NewSessionId => {DstSeq, StoredTokens, erlang:monotonic_time()}
                }
            },
            {ok, NewData};
        {error, _} = E ->
            %% The NIF wipes the destination on a failed copy; just
            %% return the allocated seq to the pool.
            {E, Data#data{idle_seq_ids = [DstSeq | Data#data.idle_seq_ids]}}
    end.

backend_seq_cp(SrcSeq, DstSeq, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, seq_cp, 3) of
        true -> Mod:seq_cp(S, SrcSeq, DstSeq);
        false -> {error, not_supported}
    end.

%% Recovery counterpart of drop_session/2. Force-fails any in-flight
%% req on the session's seq, frees the seq's KV cells, and returns
%% the seq to the idle pool. Returns {Data', recovered | not_found}.
reset_session_seq(SessionId, Data) ->
    case maps:find(SessionId, Data#data.session_seq) of
        error ->
            {Data, not_found};
        {ok, {SeqId, _StoredTokens, _LastUsed}} ->
            Data1 = fail_inflight_for_seq(SeqId, Data, engine_reset),
            _ = release_seq(SeqId, Data1),
            NewData = Data1#data{
                session_seq = maps:remove(SessionId, Data1#data.session_seq),
                idle_seq_ids = [SeqId | Data1#data.idle_seq_ids]
            },
            {NewData, recovered}
    end.

fail_inflight_for_seq(SeqId, Data, Err) ->
    case maps:find(SeqId, Data#data.req_table) of
        error ->
            Data;
        {ok, Req} ->
            notify_caller_error(Req, Err),
            _ = release_sampler(Req, Data),
            remove_req(Data, SeqId)
    end.

notify_caller_error(
    #req{mode = streaming, request_ref = Ref, caller_pid = Pid}, Err
) when is_pid(Pid), is_reference(Ref) ->
    erllama_inflight:unregister(Ref),
    Pid ! {erllama, Ref, {error, Err}},
    ok;
notify_caller_error(#req{caller = From}, Err) when From =/= undefined ->
    _ = gen_statem:reply(From, {error, Err}),
    ok;
notify_caller_error(_Req, _Err) ->
    ok.

is_strict_prefix_or_equal([], _Prompt) -> true;
is_strict_prefix_or_equal([T | StRest], [T | PrRest]) -> is_strict_prefix_or_equal(StRest, PrRest);
is_strict_prefix_or_equal(_, _) -> false.

%% Same note as `caller_from_of/1` above: `continue/3` items are
%% handled in `admit_continue/2` and never reach these helpers.
session_id_of({complete, _From, _Prompt, Opts}) ->
    maps:get(session_id, Opts, undefined);
session_id_of({prefill_only, _From, _PromptTokens, Opts}) ->
    maps:get(session_id, Opts, undefined);
session_id_of({infer, _From, _Tokens, Params, _CallerPid}) ->
    maps:get(session_id, Params, undefined).

prompt_tokens_of({complete, _From, Prompt, _Opts}, Data) ->
    {ok, backend_call(Data, tokenize, [Prompt])};
prompt_tokens_of({prefill_only, _From, Tokens, _Opts}, _Data) ->
    {ok, Tokens};
prompt_tokens_of({infer, _From, Tokens, _Params, _CallerPid}, _Data) ->
    {ok, Tokens}.

%% Build a #req for `Item`, run the cache lookup, install in
%% req_table. Returns {ok, NewData, ReplyActions} on success or
%% {error, Reason, From} on a synchronous-rejection path (e.g.
%% sampler_new failed).
%%
%% `Mode` is `normal` for fresh admissions or `{sticky, StoredTokens}`
%% when the seq_id is being reused for a continuing session. In the
%% sticky case the kv_unpack and cache-lookup steps are skipped:
%% the seq's KV cells already hold `StoredTokens` and the new
%% prompt is `StoredTokens ++ Suffix`: we just prefill the suffix
%% in place.
start_request({complete, From, Prompt, #{media := _} = Opts}, SeqId, _Mode, Data) when
    is_binary(Prompt)
->
    start_media_request({standard, From, undefined}, Prompt, Opts, SeqId, Data);
start_request({complete, From, Prompt, Opts}, SeqId, Mode, Data) ->
    case sampler_for(Opts, Data) of
        {ok, SamplerRef, SamplerCfg, Data0} ->
            PromptTokens = backend_call(Data0, tokenize, [Prompt]),
            {Stops, StopPat, StopMax} = stop_sequences_from(Opts),
            Req = #req{
                seq_id = SeqId,
                mode = standard,
                caller = From,
                prompt_tokens = PromptTokens,
                response_target = maps:get(response_tokens, Opts, ?DEFAULT_RESPONSE_TOKENS),
                generated = [],
                last_save_at = 0,
                context_tokens = [],
                request_fp = Data0#data.effective_fp,
                sampler_ref = SamplerRef,
                last_sampler_cfg = SamplerCfg,
                prefill_started_at = erlang:monotonic_time(millisecond),
                stop_sequences = Stops,
                stop_pattern = StopPat,
                stop_max_len = StopMax,
                thinking = thinking_from(Opts),
                thinking_budget = thinking_budget_from(Opts),
                session_id = maps:get(session_id, Opts, undefined)
            },
            {Req0, DataS} = setup_spec(Req, Opts, Data0),
            Req1 = setup_admission_path(Req0, Mode, PromptTokens, Opts, DataS),
            Data1 = put_req(DataS, Req1),
            {ok, snapshot_admission(Data1, Req1), []};
        {error, Reason} ->
            {error, Reason, From}
    end;
start_request({prefill_only, From, PromptTokens, Opts}, SeqId, Mode, Data) ->
    Req = #req{
        seq_id = SeqId,
        mode = prefill_only,
        caller = From,
        prompt_tokens = PromptTokens,
        response_target = 0,
        generated = [],
        last_save_at = 0,
        context_tokens = [],
        request_fp = Data#data.effective_fp,
        sampler_ref = undefined,
        last_sampler_cfg = undefined,
        prefill_started_at = erlang:monotonic_time(millisecond),
        session_id = maps:get(session_id, Opts, undefined)
    },
    Req1 = setup_admission_path(Req, Mode, PromptTokens, Opts, Data),
    Data1 = put_req(Data, Req1),
    %% sampler_ref reset on the data-level holdover so
    %% get_request_sampler_ref reflects current state.
    Data2 = Data1#data{last_sampler_ref = undefined},
    {ok, snapshot_admission(Data2, Req1), []};
start_request({infer, From, Prompt, #{media := _} = Params, CallerPid}, SeqId, _Mode, Data) when
    is_binary(Prompt)
->
    start_media_request(
        {streaming, From, CallerPid}, Prompt, Params, SeqId, Data
    );
start_request({infer, From, Tokens, Params, CallerPid}, SeqId, Mode, Data) ->
    case sampler_for(Params, Data) of
        {ok, SamplerRef, SamplerCfg, Data0} ->
            Ref = make_ref(),
            ok = erllama_inflight:register(Ref, self(), CallerPid),
            {Stops, StopPat, StopMax} = stop_sequences_from(Params),
            Req = #req{
                seq_id = SeqId,
                mode = streaming,
                caller_pid = CallerPid,
                request_ref = Ref,
                prompt_tokens = Tokens,
                response_target = maps:get(response_tokens, Params, ?DEFAULT_RESPONSE_TOKENS),
                generated = [],
                last_save_at = 0,
                context_tokens = [],
                request_fp = Data0#data.effective_fp,
                sampler_ref = SamplerRef,
                last_sampler_cfg = SamplerCfg,
                prefill_started_at = erlang:monotonic_time(millisecond),
                stop_sequences = Stops,
                stop_pattern = StopPat,
                stop_max_len = StopMax,
                thinking = thinking_from(Params),
                thinking_budget = thinking_budget_from(Params),
                session_id = maps:get(session_id, Params, undefined)
            },
            {Req0, DataS} = setup_spec(Req, Params, Data0),
            Req1 = setup_admission_path(Req0, Mode, Tokens, Params, DataS),
            Data1 = put_req(DataS, Req1),
            {ok, snapshot_admission(Data1, Req1), [{reply, From, {ok, Ref}}]};
        {error, Reason} ->
            {error, Reason, From}
    end;
start_request({continue, From, Suffix, Opts}, SeqId, {continue, StoredTokens} = Mode, Data) ->
    case sampler_for(Opts, Data) of
        {ok, SamplerRef, SamplerCfg, Data0} ->
            Ref = make_ref(),
            CallerPid = maps:get(caller_pid, Opts),
            ok = erllama_inflight:register(Ref, self(), CallerPid),
            %% `prompt_tokens` is reported as `Stats.prompt_tokens` at
            %% finish. Use the logical input (stored prefix + new tail)
            %% so HTTP-layer input-token reporting matches `infer/4`
            %% semantics. Prefill itself drives off `prefill_cursor`
            %% (set in `setup_admission_path/5`), not `prompt_tokens`.
            FullPrompt = StoredTokens ++ Suffix,
            {Stops, StopPat, StopMax} = stop_sequences_from(Opts),
            Req = #req{
                seq_id = SeqId,
                mode = streaming,
                caller_pid = CallerPid,
                request_ref = Ref,
                prompt_tokens = FullPrompt,
                response_target = maps:get(response_tokens, Opts, ?DEFAULT_RESPONSE_TOKENS),
                generated = [],
                last_save_at = 0,
                context_tokens = [],
                request_fp = Data0#data.effective_fp,
                sampler_ref = SamplerRef,
                last_sampler_cfg = SamplerCfg,
                prefill_started_at = erlang:monotonic_time(millisecond),
                stop_sequences = Stops,
                stop_pattern = StopPat,
                stop_max_len = StopMax,
                thinking = thinking_from(Opts),
                thinking_budget = thinking_budget_from(Opts),
                session_id = maps:get(session_id, Opts)
            },
            {Req0, DataS} = setup_spec(Req, Opts, Data0),
            Req1 = setup_admission_path(Req0, Mode, Suffix, Opts, DataS),
            Data1 = put_req(DataS, Req1),
            {ok, snapshot_admission(Data1, Req1), [{reply, From, {ok, Ref}}]};
        {error, Reason} ->
            {error, Reason, From}
    end.

%% Dispatch on admission mode: the normal path runs the cache lookup
%% to decide warm vs cold; the sticky path skips the lookup entirely
%% and queues the new suffix tokens for prefill on the already-live
%% KV cells.
setup_admission_path(Req, normal, _Prompt, OptsOrParams, Data) ->
    ParentKey = maps:get(parent_key, OptsOrParams, undefined),
    Req1 = Req#req{
        prefix_checkpoint_len = maps:get(prefix_checkpoint_len, OptsOrParams, undefined)
    },
    setup_lookup(Req1, ParentKey, Data);
setup_admission_path(Req, {sticky, StoredTokens}, Prompt, _OptsOrParams, _Data) ->
    Suffix = lists:nthtail(length(StoredTokens), Prompt),
    Req#req{
        prefill_cursor =
            case Suffix of
                [] -> undefined;
                _ -> Suffix
            end,
        context_tokens = StoredTokens,
        cache_hit_kind = sticky,
        cache_hit_prefix_len = length(StoredTokens)
    };
setup_admission_path(Req, {continue, StoredTokens}, Suffix, _Opts, _Data) ->
    %% Caller-asserted continuation: the third positional arg is the
    %% suffix directly (no `lists:nthtail` slice). Mirrors the sticky
    %% clause above but stamps `cache_hit_kind = continuation` so the
    %% wire shape distinguishes engine-detected prefix reuse from
    %% caller-asserted tail continuation.
    Req#req{
        prefill_cursor =
            case Suffix of
                [] -> undefined;
                _ -> Suffix
            end,
        context_tokens = StoredTokens,
        cache_hit_kind = continuation,
        cache_hit_prefix_len = length(StoredTokens)
    };
setup_admission_path(Req, {sticky_partial, L}, Prompt, _Opts, Data) ->
    %% Reuse the longest common prefix of the pinned seq's live KV,
    %% which still holds M > L cells with a stale tail. With a
    %% divergent suffix: trim [L, inf) and prefill the suffix at L.
    %% With no suffix (the new prompt IS the kept prefix): trim
    %% [L-1, inf) and re-prefill cell L-1 so the logits regenerate.
    %% Either trim is a partial seq_rm; recurrent / hybrid memories
    %% may refuse it, and the admission then falls back to cold.
    erllama_cache_counters:incr(?C_HITS_STICKY_PARTIAL),
    Keep = lists:sublist(Prompt, L),
    case lists:nthtail(L, Prompt) of
        [] ->
            case warm_restore_primer(Req#req.seq_id, Keep, Data) of
                ok ->
                    Req#req{
                        prefill_cursor = [lists:last(Keep)],
                        context_tokens = lists:sublist(Keep, L - 1),
                        cache_hit_kind = partial,
                        cache_hit_prefix_len = L
                    };
                {error, _} ->
                    restore_failed_fallback(Req, Data)
            end;
        Suffix ->
            case backend_seq_rm_from(Req#req.seq_id, L, Data) of
                ok ->
                    Req#req{
                        prefill_cursor = Suffix,
                        context_tokens = Keep,
                        cache_hit_kind = partial,
                        cache_hit_prefix_len = L
                    };
                {error, _} ->
                    restore_failed_fallback(Req, Data)
            end
    end.

%% Run the cache lookup for this request's prompt and set up the
%% #req's `prefill_cursor` and `context_tokens` accordingly. The
%% warm path resumes on the KV that lookup_or_resume just unpacked
%% into the request's seq_id; the cold path leaves the full prompt
%% in the prefill cursor.
setup_lookup(Req, ParentKey, Data) ->
    case lookup_or_resume(Req#req.prompt_tokens, ParentKey, Req, Data) of
        {warm, ContextTokens, RemainingTokens, HitKind} ->
            setup_warm(Req, ContextTokens, RemainingTokens, HitKind, Data);
        cold ->
            setup_cold(Req, Data)
    end.

%% Warm admission over a freshly unpacked checkpoint: the seq holds
%% exactly ContextTokens and no logits (state restores never carry
%% the logits buffer).
%%
%% Exact hit (no suffix): drop the last restored cell and re-prefill
%% its token so the logits regenerate. That 1-token seq_rm is a
%% partial removal; recurrent / hybrid memories refuse it unless the
%% arch supports recurrent-state rollback with n_rs_seq >= 1, in
%% which case the seq is dropped and the admission falls back to
%% cold.
%%
%% Partial hit (non-empty suffix): no primer needed - prefilling the
%% suffix at position N regenerates logits by itself. This also
%% avoids re-decoding one already-cached token on every partial hit.
setup_warm(Req, ContextTokens, [], HitKind, Data) when ContextTokens =/= [] ->
    case warm_restore_primer(Req#req.seq_id, ContextTokens, Data) of
        ok ->
            N = length(ContextTokens),
            Req#req{
                prefill_cursor = [lists:last(ContextTokens)],
                context_tokens = lists:sublist(ContextTokens, N - 1),
                cache_hit_kind = HitKind,
                cache_hit_prefix_len = N
            };
        {error, _} ->
            restore_failed_fallback(Req, Data)
    end;
setup_warm(Req, [], RemainingTokens, HitKind, _Data) ->
    Req#req{
        prefill_cursor = RemainingTokens,
        context_tokens = [],
        cache_hit_kind = HitKind,
        cache_hit_prefix_len = 0
    };
setup_warm(Req, ContextTokens, RemainingTokens, HitKind, _Data) ->
    Req#req{
        prefill_cursor = RemainingTokens,
        context_tokens = ContextTokens,
        cache_hit_kind = HitKind,
        cache_hit_prefix_len = length(ContextTokens)
    }.

%% Partial-removal failure fallback: count it, then admit cold.
%% setup_cold's seq_clear drops the whole seq, and full-seq removal
%% succeeds on every memory kind.
restore_failed_fallback(Req, Data) ->
    erllama_cache_counters:incr(?C_RESTORE_FAILED),
    setup_cold(Req, Data).

%% Reset the seq's KV before a cold prefill so per_seq.next_pos
%% starts at 0, then split the prompt into checkpoint-ladder segments.
%% The first segment goes into prefill_cursor; the rest are held in
%% cold_save_segments and rotated in by maybe_fire_cold_save as each
%% boundary's prefill tick fires its cold save. cold_save_segments/2
%% always returns at least one (remainder) segment, so the split is
%% total.
setup_cold(Req, Data) ->
    ok = backend_seq_clear(Req#req.seq_id, Data),
    Tokens = Req#req.prompt_tokens,
    PlainSegs = erllama_cache_policy:cold_save_segments(Tokens, Data#data.policy),
    {Seg1, TaggedTail} = build_cold_ladder(Tokens, PlainSegs, Req#req.prefix_checkpoint_len),
    Req#req{
        prefill_cursor =
            case Seg1 of
                [] -> undefined;
                _ -> Seg1
            end,
        cold_save_segments = TaggedTail,
        context_tokens = [],
        cache_hit_kind = cold,
        cache_hit_prefix_len = 0
    }.

%% Tag the cold-prefill segments with a per-boundary save reason and,
%% when the server supplied a verified static-prefix boundary `N`,
%% inject an `agent_prefix` boundary there (independent of the cold
%% band). `PlainSegs` is the policy's plain `[[token()]]` partition of
%% `Tokens`; the result is `{FirstSegment, TaggedTail}` where each tail
%% entry is `{ReasonForPrecedingBoundary, Segment}` (the reason for the
%% save that fires when that entry reaches the head). Invariant:
%% `FirstSegment ++ concat(tail segments) == Tokens`.
build_cold_ladder(Tokens, PlainSegs, N) ->
    Total = length(Tokens),
    Existing = seg_boundary_offsets(PlainSegs),
    Offsets =
        case is_integer(N) andalso N > 0 andalso N < Total of
            true -> lists:usort([N | Existing]);
            false -> Existing
        end,
    %% split_tokens_at_offsets/2 always returns at least one chunk.
    [First | Tail] = split_tokens_at_offsets(Tokens, Offsets),
    {First, [{ladder_reason(Off, N), Seg} || {Off, Seg} <- lists:zip(Offsets, Tail)]}.

ladder_reason(Off, N) when Off =:= N -> agent_prefix;
ladder_reason(_Off, _N) -> cold.

%% Cumulative segment-end offsets, ascending, excluding the final total
%% (no save fires at the very end; the remainder is covered by the
%% finish save). These are exactly the boundaries where cold saves
%% fire today.
seg_boundary_offsets(Segs) ->
    Cum = lists:droplast(cumulative_lengths(Segs)),
    Cum.

cumulative_lengths(Segs) ->
    {Acc, _} = lists:mapfoldl(
        fun(Seg, Sum) ->
            Sum1 = Sum + length(Seg),
            {Sum1, Sum1}
        end,
        0,
        Segs
    ),
    Acc.

%% Partition Tokens at the given ascending absolute offsets, yielding
%% length(Offsets)+1 chunks (some possibly empty).
split_tokens_at_offsets(Tokens, Offsets) ->
    split_tokens_at_offsets(Tokens, Offsets, 0).

split_tokens_at_offsets(Rest, [], _Pos) ->
    [Rest];
split_tokens_at_offsets(Rest, [Off | More], Pos) ->
    {Chunk, Rest1} = lists:split(Off - Pos, Rest),
    [Chunk | split_tokens_at_offsets(Rest1, More, Off)].

%% Wipe seq's KV state so prefill starts at position 0. Used on the
%% cold path to defend against leftover cells from a prior
%% admission on this seq_id (single-tenant n_seq_max=1 reuses seq 0
%% across requests).
backend_seq_clear(SeqId, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, seq_rm, 2) of
        true ->
            _ = Mod:seq_rm(S, SeqId),
            ok;
        false ->
            case erlang:function_exported(Mod, seq_clear, 1) of
                true ->
                    _ = Mod:seq_clear(S),
                    ok;
                false ->
                    ok
            end
    end.

%% Warm-restore primer: drop the last cell of the just-restored
%% prefix so the model layer can re-prefill its token and refresh
%% the logits (state restores never carry the logits buffer).
%% Returns the trim result; a failed partial seq_rm (recurrent /
%% hybrid memories) propagates so the caller can fall back to cold.
warm_restore_primer(_SeqId, [], _Data) ->
    ok;
warm_restore_primer(SeqId, ContextTokens, Data) ->
    backend_seq_rm_from(SeqId, length(ContextTokens) - 1, Data).

%% Remove KV cells [Pos, inf) from the seq. The backend callback is
%% seq_rm_last(State, SeqId, NTokens), which removes [NTokens - 1,
%% inf) given the seq's token count - hence Pos + 1. Backends
%% without the callback hold no per-seq KV: ok by definition. Any
%% non-ok, non-error return from older backends is treated as ok
%% (the pre-0.11 contract discarded the result entirely).
backend_seq_rm_from(SeqId, Pos, Data) when is_integer(Pos), Pos >= 0 ->
    Mod = Data#data.backend,
    S = Data#data.backend_state,
    case erlang:function_exported(Mod, seq_rm_last, 3) of
        true ->
            seq_rm_result(Mod:seq_rm_last(S, SeqId, Pos + 1));
        false ->
            case erlang:function_exported(Mod, seq_rm_last, 2) of
                true when SeqId =:= 0 ->
                    seq_rm_result(Mod:seq_rm_last(S, Pos + 1));
                _ ->
                    ok
            end
    end.

seq_rm_result(ok) -> ok;
seq_rm_result({error, _} = E) -> E;
seq_rm_result(_Other) -> ok.

%% Stash a snapshot of the cache_hit + sampler info from the most
%% recent admission so the obs row and test accessors keep
%% reporting it after the request finishes.
snapshot_admission(Data, Req) ->
    Data#data{
        last_cache_hit_kind = Req#req.cache_hit_kind,
        last_cache_hit_prefix_len = Req#req.cache_hit_prefix_len,
        last_sampler_cfg = Req#req.last_sampler_cfg,
        last_sampler_ref = Req#req.sampler_ref
    }.

schedule_tick() ->
    gen_statem:cast(self(), tick).

%% Report `prefilling` if any in-flight seq still has a non-empty
%% prefill_cursor; otherwise `generating`. Empty req_table is only
%% transient between ticks.
dominant_phase(#data{req_table = T}) ->
    Reqs = maps:values(T),
    case Reqs of
        [] ->
            generating;
        _ ->
            HasPrefilling = lists:any(
                fun(R) -> R#req.prefill_cursor =/= undefined end,
                Reqs
            ),
            case HasPrefilling of
                true -> prefilling;
                false -> generating
            end
    end.

put_req(Data, Req) ->
    Data#data{req_table = maps:put(Req#req.seq_id, Req, Data#data.req_table)}.

remove_req(Data, SeqId) ->
    Data#data{req_table = maps:remove(SeqId, Data#data.req_table)}.

%% =============================================================================
%% Common event handler
%% =============================================================================

handle_common(_State, cast, {cancel, Ref}, Data) ->
    %% Walk req_table to find the seq carrying this request_ref and
    %% mark it cancel_pending. Stale or unknown refs are silently
    %% ignored, matching the v0.1 behaviour.
    case find_req_by_ref(Data, Ref) of
        {ok, Req} ->
            Req1 = Req#req{cancel_pending = true},
            NewData = put_req(Data, Req1),
            {keep_state, NewData};
        not_found ->
            {keep_state, Data}
    end;
handle_common(_State, {call, From}, evict, Data) ->
    {keep_state, fire_save_for_reason(evict, Data), [{reply, From, ok}]};
handle_common(_State, {call, From}, shutdown, Data) ->
    {keep_state, fire_save_for_reason(shutdown, Data), [{reply, From, ok}]};
handle_common(State, {call, From}, model_info, Data) ->
    reply(From, build_model_info(State, Data), Data);
handle_common(_State, {call, From}, {reset_session, SessionId}, Data) ->
    {NewData, Outcome} = reset_session_seq(SessionId, Data),
    reply(From, {ok, Outcome}, NewData);
handle_common(_State, {call, From}, {tokenize, Text}, Data) ->
    reply(From, guarded(fun() -> wrap_ok(backend_call(Data, tokenize, [Text])) end), Data);
handle_common(
    _State, {call, From}, {tokenize, Text, Opts}, #data{backend = Mod, backend_state = S} = Data
) ->
    reply(
        From, guarded(fun() -> wrap_ok(backend_tokenize_with_opts(Mod, S, Text, Opts)) end), Data
    );
handle_common(_State, {call, From}, {detokenize, Tokens}, Data) ->
    reply(From, guarded(fun() -> wrap_ok(backend_call(Data, detokenize, [Tokens])) end), Data);
handle_common(
    _State, {call, From}, {detokenize, Tokens, Opts}, #data{backend = Mod, backend_state = S} = Data
) ->
    reply(
        From,
        guarded(fun() -> wrap_ok(backend_detokenize_with_opts(Mod, S, Tokens, Opts)) end),
        Data
    );
handle_common(_State, {call, From}, vocab_info, Data) ->
    reply(From, optional_backend_call(Data, vocab_info, []), Data);
handle_common(_State, {call, From}, {apply_chat_template, Request}, Data) ->
    reply(
        From,
        guarded(fun() -> optional_backend_call(Data, apply_chat_template, [Request]) end),
        Data
    );
handle_common(_State, {call, From}, {chat_apply, Inputs}, Data) ->
    reply(From, guarded(fun() -> do_chat_apply(Data, Inputs) end), Data);
handle_common(_State, {call, From}, chat_purge, Data) ->
    erllama_chat_cache:purge(Data#data.model_id),
    reply(From, ok, Data);
handle_common(_State, {call, From}, {embed, Tokens}, Data) ->
    reply(From, when_idle(Data, fun() -> optional_backend_call(Data, embed, [Tokens]) end), Data);
handle_common(_State, {call, From}, {embed_batch, TokenLists}, Data) ->
    reply(From, when_idle(Data, fun() -> embed_each(Data, TokenLists, []) end), Data);
handle_common(State, {call, From}, {load_adapter, Path}, Data) ->
    handle_load_adapter(State, From, Path, Data);
handle_common(State, {call, From}, {unload_adapter, Handle}, Data) ->
    handle_unload_adapter(State, From, Handle, Data);
handle_common(State, {call, From}, {set_adapter_scale, Handle, Scale}, Data) ->
    handle_set_adapter_scale(State, From, Handle, Scale, Data);
handle_common(_State, {call, From}, list_adapters, Data) ->
    Listing = [
        #{handle => H, scale => Scale}
     || #{handle := H, scale := Scale} <- Data#data.adapters
    ],
    reply(From, Listing, Data);
handle_common(_State, {call, From}, {verify, _, _, _}, Data) ->
    %% verify mutates context state; reject from any non-idle
    %% state so a concurrent infer's KV view stays consistent.
    {keep_state, Data, [{reply, From, {error, busy}}]};
handle_common(_State, {call, From}, cache_key_meta, Data) ->
    %% Effective fingerprint reflects the model's current LoRA
    %% composition. Using the base #data.fingerprint here would
    %% mis-key cache lookups whenever an adapter is attached.
    Meta = #{
        fingerprint => Data#data.effective_fp,
        quant_type => Data#data.quant_type,
        ctx_params_hash => Data#data.ctx_params_hash
    },
    reply(From, Meta, Data);
handle_common(
    _State,
    info,
    {'DOWN', _, port, Port, Reason},
    #data{backend = erllama_model_mlx, backend_state = #{port := Port}} = Data
) ->
    ok = fail_all_requests(Data, mlx_runner_down),
    ok = fail_pending_admits(Data, mlx_runner_down),
    {stop, {mlx_runner_down, Reason}, Data};
handle_common(
    _, info, {tp_rank_down, Ref, process, P, Why}, #data{rank_monitors = Refs} = Data
) when
    map_get(Ref, Refs) =:= P
->
    Reason = {tp_rank_lost, Why},
    ok = fail_all_requests(Data, Reason),
    ok = fail_pending_admits(Data, Reason),
    {stop, Reason, Data};
handle_common(_State, _EventType, _EventContent, Data) ->
    {keep_state, Data}.

handle_load_adapter(_State, From, Path, Data) ->
    Loaded =
        case load_adapter_impl(Path, Data) of
            {ok, Handle, Data1} -> {ok, Data1, {ok, Handle}};
            {error, _} = E -> E
        end,
    case Loaded of
        {ok, NewData, Reply} -> {keep_state, NewData, [{reply, From, Reply}]};
        {error, _} = E2 -> {keep_state, Data, [{reply, From, E2}]}
    end.

handle_unload_adapter(_State, From, Handle, Data) ->
    reply_with_data_update(From, Data, unload_adapter_impl(Handle, Data), ok).

handle_set_adapter_scale(_State, From, Handle, Scale, Data) ->
    reply_with_data_update(
        From, Data, set_adapter_scale_impl(Handle, Scale, Data), ok
    ).

%% Helper: convert an `impl` function's `{ok, Data1} | {error, _}`
%% return into a `keep_state` transition that replies to From either
%% with OkReply (on success) or with the error tuple verbatim.
reply_with_data_update(From, _OldData, {ok, Data1}, OkReply) ->
    {keep_state, Data1, [{reply, From, OkReply}]};
reply_with_data_update(From, OldData, {error, _} = E, _OkReply) ->
    {keep_state, OldData, [{reply, From, E}]}.

%% LoRA mutation helpers. Each call recomputes effective_fp from the
%% updated adapter list and reapplies the full set on the backend. We
%% read the adapter file once to derive its sha256 so the cache key
%% can fold it in deterministically.
load_adapter_impl(Path, Data) ->
    Mod = Data#data.backend,
    case erlang:function_exported(Mod, load_adapter, 2) of
        false -> {error, not_supported};
        true -> load_adapter_step1(Path, Data)
    end.

load_adapter_step1(Path, Data) ->
    case adapter_sha256(Path) of
        {ok, Sha} -> load_adapter_step2(Path, Sha, Data);
        {error, _} = E -> E
    end.

load_adapter_step2(Path, Sha, Data) ->
    Mod = Data#data.backend,
    case Mod:load_adapter(Data#data.backend_state, Path) of
        {ok, Handle, S1} ->
            Entry = #{handle => Handle, sha => Sha, scale => 1.0},
            New = Data#data.adapters ++ [Entry],
            apply_and_recompute(
                Data#data{backend_state = S1, adapters = New}, Handle
            );
        {error, _} = E ->
            E
    end.

unload_adapter_impl(Handle, Data) ->
    case find_adapter(Handle, Data#data.adapters) of
        false ->
            %% Idempotent: unknown / already removed.
            {ok, Data};
        {value, _Entry, Rest} ->
            unload_adapter_step1(Handle, Rest, Data)
    end.

unload_adapter_step1(Handle, Rest, Data) ->
    Mod = Data#data.backend,
    case erlang:function_exported(Mod, unload_adapter, 2) of
        false ->
            {error, not_supported};
        true ->
            case Mod:unload_adapter(Data#data.backend_state, Handle) of
                {ok, S1} ->
                    apply_and_recompute(
                        Data#data{backend_state = S1, adapters = Rest}, ok
                    );
                {error, _} = E ->
                    E
            end
    end.

set_adapter_scale_impl(Handle, Scale, Data) ->
    case find_adapter(Handle, Data#data.adapters) of
        false ->
            {error, not_found};
        {value, Entry, Rest} ->
            Updated = Entry#{scale => Scale},
            Adapters1 = Rest ++ [Updated],
            Data1 = Data#data{adapters = Adapters1},
            apply_and_recompute(Data1, ok)
    end.

find_adapter(Handle, List) ->
    case [E || E <- List, maps:get(handle, E) =:= Handle] of
        [] -> false;
        [E | _] -> {value, E, [X || X <- List, maps:get(handle, X) =/= Handle]}
    end.

%% Reapply the adapter set on the backend (if it supports it) and
%% recompute the effective fingerprint. The Result is what the public
%% API hands back to the caller: either an `ok` marker or
%% `{ok, Handle}` for load.
apply_and_recompute(Data, Result) ->
    case apply_current_adapters(Data) of
        {ok, S1} ->
            finalize_recompute(Data#data{backend_state = S1}, Result);
        {error, _} = E ->
            E
    end.

apply_current_adapters(#data{backend = Mod, backend_state = S, adapters = A}) ->
    case erlang:function_exported(Mod, apply_adapters, 2) of
        true ->
            Pairs = [{maps:get(handle, X), maps:get(scale, X)} || X <- A],
            Mod:apply_adapters(S, Pairs);
        false ->
            {ok, S}
    end.

finalize_recompute(Data, Result) ->
    ShaScales = [
        {maps:get(sha, A), maps:get(scale, A)}
     || A <- Data#data.adapters
    ],
    NewFp = erllama_cache_key:effective_fingerprint(
        Data#data.fingerprint, ShaScales
    ),
    Data1 = Data#data{effective_fp = NewFp},
    case Result of
        ok -> {ok, Data1};
        Handle -> {ok, Handle, Data1}
    end.

adapter_sha256(Path) ->
    case file:read_file(Path) of
        {ok, Bin} -> {ok, crypto:hash(sha256, Bin)};
        {error, _} = E -> E
    end.

%% Helper: synchronous reply with no state change.
reply(From, Reply, Data) ->
    {keep_state, Data, [{reply, From, Reply}]}.

%% Wrap a backend tokenize/detokenize raw result in `{ok, _}` so the
%% public API surface stays uniform across backends.
%% A request the native code rejects (a malformed message list, a token
%% id out of range) is that caller's error, not the model's: the model
%% process serves everyone else and must not crash on it.
%% An embedding decodes on the context the requests generate on, so it
%% waits for them to finish.
when_idle(#data{req_table = Tab}, _Fun) when map_size(Tab) > 0 ->
    {error, busy};
when_idle(_Data, Fun) ->
    guarded(Fun).

guarded(Fun) ->
    try
        Fun()
    catch
        error:badarg -> {error, badarg}
    end.

wrap_ok({error, _} = E) -> E;
wrap_ok(Result) -> {ok, Result}.

embed_each(_Data, [], Acc) ->
    {ok, lists:reverse(Acc)};
embed_each(Data, [Tokens | Rest], Acc) ->
    case optional_backend_call(Data, embed, [Tokens]) of
        {ok, Vec} -> embed_each(Data, Rest, [Vec | Acc]);
        {error, _} = E -> E
    end.

%% Like backend_call/3, but for callbacks declared optional in the
%% behaviour. If the backend module does not export the function
%% returns `{error, not_supported}` instead of crashing.
optional_backend_call(#data{backend = Mod, backend_state = S}, Fn, Args) ->
    Arity = length(Args) + 1,
    case erlang:function_exported(Mod, Fn, Arity) of
        true -> apply(Mod, Fn, [S | Args]);
        false -> {error, not_supported}
    end.

%% Resolve a chat templates_ref via the cache (init-once per model id)
%% then run upstream's `common_chat_templates_apply' for this request:
%% one call renders the prompt and synthesises the parser. Nothing is
%% cached at the params/prompt level; llama.cpp bakes `tool_choice',
%% `parallel_tool_calls' and message content into the synthesised
%% `common_chat_params', so the returned params_ref is valid for this
%% request's `chat_parse/3' only. The model resource is reached via
%% the backend's model reference or its standalone chat template.
do_chat_apply(Data, Inputs) ->
    case backend_chat_templates(Data) of
        {ok, Templates} -> erllama_chat:apply(Templates, Inputs);
        Error -> Error
    end.

backend_chat_templates(#data{
    backend = Mod, backend_state = S, model_id = ModelId, chat_template = Tmpl
}) ->
    case erlang:function_exported(Mod, get_model_ref, 1) of
        true ->
            erllama_chat_cache:get_or_init(ModelId, self(), Mod:get_model_ref(S), Tmpl);
        false ->
            case erlang:function_exported(Mod, chat_templates, 1) of
                true -> Mod:chat_templates(S);
                false -> {error, chat_not_supported}
            end
    end.

build_model_info(State, Data) ->
    %% Mirror the obs-row semantics so `model_info/1` and the
    %% lock-free accessors (`erllama:last_cache_hit/1`, etc.) agree
    %% on what counts as "no admission yet". The obs row starts with
    %% `undefined` kind at init and is only mutated by
    %% lookup_or_resume on a real admission.
    LastHit =
        case erllama_inflight:obs_get(Data#data.model_id) of
            {_Id, _Phase, _Pending, undefined, _PrefixLen} -> undefined;
            {_Id, _Phase, _Pending, Kind, PrefixLen} -> #{kind => Kind, prefix_len => PrefixLen};
            undefined -> undefined
        end,
    %% Family keys (arch, n_ctx_train, n_params, n_embd, n_layer,
    %% n_swa, recurrent, hybrid) are present only when the backend
    %% reported them (the llama backend does; the stub does not).
    Family0 = maps:with(
        [arch, n_ctx_train, n_params, n_embd, n_layer, n_swa, recurrent, hybrid],
        Data#data.family
    ),
    Family1 =
        case Data#data.fit_info of
            undefined -> Family0;
            FitInfo -> Family0#{fit => FitInfo}
        end,
    Family =
        case Data#data.media_caps of
            undefined -> Family1;
            MediaCaps -> Family1#{mmproj => MediaCaps}
        end,
    Family#{
        id => Data#data.model_id,
        model_id => Data#data.model_id,
        pid => self(),
        status => State,
        %% Alias for `status`; matches the obs table vocabulary used
        %% by `erllama:phase/1` and the cluster router.
        phase => State,
        pending_len => length(Data#data.pending),
        last_cache_hit => LastHit,
        backend => Data#data.backend,
        context_size => Data#data.context_size,
        quant_type => Data#data.quant_type,
        quant_bits => Data#data.quant_bits,
        quant_tag => erllama_cache_key:quant_tag(
            Data#data.quant_type, Data#data.quant_bits
        ),
        tier => Data#data.tier,
        fingerprint => Data#data.fingerprint,
        loaded_at_monotonic => Data#data.loaded_at_monotonic,
        vram_estimate_b => Data#data.vram_estimate_b,
        n_seq_max => Data#data.n_seq_max,
        available_seqs => length(Data#data.idle_seq_ids),
        pinned_idle_seqs => pinned_idle_seq_count(Data)
    }.

%% Count of sticky-session seqs that are pinned but have no in-flight
%% request - reclaimable headroom. Unlike `available_seqs` (which stays
%% ~0 because an admitted request immediately re-pins), this reflects
%% how many pinned seqs the pool can reclaim under pressure.
pinned_idle_seq_count(#data{session_seq = SS, req_table = RT}) ->
    length([1 || {_Sid, {SeqId, _Toks, _Last}} <- maps:to_list(SS), not maps:is_key(SeqId, RT)]).

%% =============================================================================
%% Internal: observability snapshot (per-model ETS row)
%% =============================================================================

%% Row shape: {ModelId, Phase, PendingLen, LastCacheHitKind, LastCacheHitPrefixLen}.
%% The initial row carries `undefined` for the last-hit kind so external
%% routers can distinguish "model has never admitted a request" from
%% "model's last admission was cold": both are valid signals.
obs_install_initial(Data) ->
    Row = {Data#data.model_id, idle, 0, undefined, 0},
    _ = erllama_inflight:obs_put(Data#data.model_id, Row),
    ok.

obs_refresh(Phase, Data) ->
    _ = erllama_inflight:obs_put(Data#data.model_id, obs_row(Phase, Data)),
    ok.

obs_row(Phase, Data) ->
    {
        Data#data.model_id,
        Phase,
        length(Data#data.pending),
        Data#data.last_cache_hit_kind,
        Data#data.last_cache_hit_prefix_len
    }.

%% =============================================================================
%% Internal: step_tick driver
%% =============================================================================
%%
%% Each tick: walk req_table, build a co-batched op list (prefill
%% rows + decode rows), apply the per-tick batch budget, call
%% backend:step/2, apply results back into the req_table, finish
%% any req that hit its terminal condition, then re-arm or return
%% to idle.

step_tick(Data) ->
    ok = obs_refresh(running_phase(Data), Data),
    Data1 = honour_cancellations(Data),
    case maybe_media_tick(Data1) of
        {media, MReq, DataM} ->
            run_media_tick(DataM, MReq);
        no ->
            case maybe_spec_tick(Data1) of
                {spec, Req, Draft, DataS} ->
                    run_spec_tick(DataS, Req, Draft);
                {no, DataS} ->
                    case maybe_mtp_batch_tick(DataS) of
                        {batch, Items, MaxDraft, SpecRef} ->
                            run_mtp_batch_tick(DataS, Items, MaxDraft, SpecRef);
                        no ->
                            step_tick_ops(DataS)
                    end
            end
    end.

step_tick_ops(Data1) ->
    case build_op_list(Data1) of
        {[], FinishersFirst} ->
            %% Nothing to step (e.g. only finishing-marked reqs).
            %% Drive the finishers and return.
            tick_after_step(Data1, FinishersFirst, []);
        {OpList, FinishersFirst} ->
            case backend_call(Data1, step, [stream_step_ops(OpList, Data1)]) of
                {ok, Results} ->
                    Pairs = pair_ops_with_results(OpList, Results),
                    Data2 = apply_step_results(Pairs, Data1),
                    tick_after_step(Data2, FinishersFirst, []);
                {error, Reason} ->
                    case is_recoverable_decode_error(Reason) of
                        true ->
                            %% Bounded/interrupted decode: recover the
                            %% context in place, keep the model loaded.
                            recover_in_place(Data1, Reason);
                        false ->
                            %% Any other backend error poisons every
                            %% in-flight request and cannot be attributed
                            %% to a single row. Stop: the model is a
                            %% temporary child, so it needs a fresh load.
                            fail_all_requests(Data1, Reason),
                            fail_pending_admits(Data1, Reason),
                            {stop, {step_failed, Reason}, Data1}
                    end
            end
    end.

stream_step_ops(Ops, #data{early_stream = false}) ->
    Ops;
stream_step_ops(Ops, #data{req_table = Tab}) ->
    [{Seq, stream_step_op(Op, maps:get(Seq, Tab))} || {Seq, Op} <- Ops].

stream_step_op({decode, _}, #req{pending_first = {Tok, _}}) ->
    {prefill, [Tok]};
stream_step_op({prefill, Slice}, #req{
    prefill_cursor = Slice,
    cold_save_segments = Segs,
    mode = streaming,
    spec = Spec,
    media = undefined,
    thinking = disabled,
    generated = [],
    sampler_ref = Ref
}) when
    (Spec =:= undefined orelse map_get(type, Spec) =:= mtp) andalso
        (Segs =:= undefined orelse Segs =:= [] orelse
            Segs =:= [{cold, []}] orelse Segs =:= [{agent_prefix, []}])
->
    {prefill, Slice, Ref};
stream_step_op(Op, _) ->
    Op.

%% =============================================================================
%% Multimodal requests
%%
%% A media-bearing request carries the rendered prompt binary plus
%% the media items; the whole prompt is evaluated by the backend's
%% media_prefill in one sole-active-request tick (mtmd's chunk eval
%% cannot co-batch). Media requests bypass the KV cache entirely -
%% two different images render byte-identical prompts, so lookup
%% would false-hit, and the checkpoint format cannot represent a
%% media chunk. The incompatible options (session_id, parent_key,
%% expect_committed, speculative, prefix_checkpoint_len) are
%% rejected by erllama_opts before the request reaches this module.
%% =============================================================================

start_media_request({ModeKind, From, CallerPid}, Prompt, Opts, SeqId, Data) ->
    case media_gates(Opts, Data) of
        ok ->
            case sampler_for(Opts, Data) of
                {ok, SamplerRef, SamplerCfg, Data0} ->
                    start_media_request2(
                        {ModeKind, From, CallerPid},
                        Prompt,
                        Opts,
                        SeqId,
                        SamplerRef,
                        SamplerCfg,
                        Data0
                    );
                {error, Reason} ->
                    {error, Reason, From}
            end;
        {error, Reason} ->
            {error, Reason, From}
    end.

start_media_request2(
    {ModeKind, From, CallerPid}, Prompt, Opts, SeqId, SamplerRef, SamplerCfg, Data0
) ->
    {Stops, StopPat, StopMax} = stop_sequences_from(Opts),
    Media = [{T, D} || #{type := T, data := D} <- maps:get(media, Opts)],
    Base = #req{
        seq_id = SeqId,
        mode = ModeKind,
        prompt_tokens = [],
        response_target = maps:get(response_tokens, Opts, ?DEFAULT_RESPONSE_TOKENS),
        generated = [],
        last_save_at = 0,
        context_tokens = [],
        request_fp = Data0#data.effective_fp,
        sampler_ref = SamplerRef,
        last_sampler_cfg = SamplerCfg,
        prefill_started_at = erlang:monotonic_time(millisecond),
        stop_sequences = Stops,
        stop_pattern = StopPat,
        stop_max_len = StopMax,
        thinking = thinking_from(Opts),
        thinking_budget = thinking_budget_from(Opts),
        media = Media,
        media_prompt = Prompt,
        media_add_special = maps:get(media_add_special, Opts, true),
        media_state = pending
    },
    case ModeKind of
        streaming ->
            Ref = make_ref(),
            ok = erllama_inflight:register(Ref, self(), CallerPid),
            Req = Base#req{caller_pid = CallerPid, request_ref = Ref},
            Data1 = put_req(Data0, Req),
            {ok, Data1, [{reply, From, {ok, Ref}}]};
        standard ->
            Req = Base#req{caller = From},
            Data1 = put_req(Data0, Req),
            {ok, Data1, []}
    end.

%% Admission gates for media: the model must carry an mmproj whose
%% modalities cover every item, and the backend must implement the
%% media callbacks.
media_gates(Opts, Data) ->
    B = Data#data.backend,
    Media = maps:get(media, Opts),
    HasCb =
        erlang:function_exported(B, media_prefill, 4) andalso
            erlang:function_exported(B, media_caps, 1),
    Caps =
        case HasCb of
            true -> B:media_caps(Data#data.backend_state);
            false -> undefined
        end,
    case {HasCb, Caps} of
        {false, _} ->
            {error, no_mmproj};
        {_, undefined} ->
            {error, no_mmproj};
        {true, _} ->
            Missing = [
                T
             || #{type := T} <- Media,
                not media_cap_ok(T, Caps)
            ],
            case Missing of
                [] -> ok;
                [T | _] -> {error, {unsupported_media, T}}
            end
    end.

media_cap_ok(image, Caps) ->
    case maps:get(vision, Caps, false) of
        true -> true;
        _ -> false
    end;
media_cap_ok(audio, Caps) ->
    case maps:get(audio, Caps, false) of
        true -> true;
        _ -> false
    end.

%% Decide whether this tick runs a media prefill: only media-pending
%% requests are active (mtmd eval cannot co-batch with other sequences'
%% ticks). While a request is decoding, media requests just wait (their
%% ops are skipped in build_op_list); when several wait, the lowest
%% sequence goes first and the others wait for it to finish.
maybe_media_tick(#data{req_table = Tab} = Data) ->
    Active = [R || R <- maps:values(Tab), not R#req.finishing],
    case [R || #req{media_state = pending} = R <- Active] of
        [_ | _] = Pending when length(Pending) =:= length(Active) ->
            [Req | _] = lists:keysort(#req.seq_id, Pending),
            {media, Req, Data};
        _ ->
            no
    end.

run_media_tick(Data, Req) ->
    SeqId = Req#req.seq_id,
    Call = backend_call(Data, media_prefill, [
        Req#req.media_prompt,
        Req#req.media,
        #{seq_id => SeqId, add_special => Req#req.media_add_special}
    ]),
    case Call of
        {ok, NTokens, NPos} ->
            Req1 = Req#req{
                media_state = done,
                media_n_tokens = NTokens,
                media_n_pos = NPos,
                generation_started_at = erlang:monotonic_time(millisecond)
            },
            tick_after_step(put_req(Data, Req1), [], []);
        {error, Reason} ->
            fail_media_req(Data, Req, {media_failed, Reason})
    end.

%% Fail just the media request: notify the caller, free its sampler,
%% clear whatever partial chunks landed in the seq's KV, and return
%% the seq to the pool. The model stays up (the failure is scoped to
%% this request's inputs, not the context).
fail_media_req(Data, Req, Err) ->
    _ = notify_failure(Req, Err),
    _ = release_sampler(Req, Data),
    _ = release_seq(Req#req.seq_id, Data),
    Data1 = remove_req(Data, Req#req.seq_id),
    Data2 = Data1#data{idle_seq_ids = [Req#req.seq_id | Data1#data.idle_seq_ids]},
    tick_after_step(Data2, [], []).

%% =============================================================================
%% Ngram speculation
%%
%% A speculative request replaces its normal one-token decode tick
%% with a spec tick: draft a continuation from the per-model ngram
%% speculator, verify it in one batched decode (backend spec_step),
%% commit the matched prefix plus the correction/bonus token, and
%% feed acceptance back. Spec ticks only run when the request is the
%% SOLE active request (the verify decode invalidates other seqs'
%% logits rows); under concurrency the request falls back to the
%% normal co-batched path and resumes speculating when alone again.
%% =============================================================================

%% Normalize the request option into the effective config map, or
%% `undefined` when speculation is off or gated off for this request.
setup_spec(Req, Opts, Data) ->
    case spec_request_cfg(Req, Opts, Data) of
        undefined ->
            {Req, Data};
        Cfg ->
            case ensure_spec_resource(Cfg, Data) of
                {ok, SpecRef, Data1} ->
                    PLen = length(Req#req.prompt_tokens),
                    Begin = backend_call(Data1, spec_begin, [
                        SpecRef, Req#req.seq_id, Req#req.prompt_tokens
                    ]),
                    case Begin of
                        ok ->
                            {
                                Req#req{
                                    spec = Cfg,
                                    spec_prompt_len = PLen,
                                    spec_cursor = PLen
                                },
                                Data1
                            };
                        {error, _} ->
                            {Req, Data1}
                    end;
                error ->
                    {Req, Data}
            end
    end.

spec_request_cfg(Req, Opts, Data) ->
    case normalize_spec_opt(maps:get(speculative, Opts, default_spec(Data))) of
        undefined ->
            undefined;
        Cfg ->
            case spec_gates_ok(Req, Cfg, Data) of
                true -> Cfg;
                false -> undefined
            end
    end.

default_spec(#data{dspark = {dspark, _}}) -> #{type => dspark, n_max => 2};
default_spec(_) -> false.

normalize_spec_opt(false) ->
    undefined;
normalize_spec_opt(true) ->
    normalize_spec_opt(#{});
normalize_spec_opt(#{type := T} = Map) when T =:= dspark; T =:= mtp ->
    #{type => T, n_max => maps:get(n_max, Map, 2)};
normalize_spec_opt(Map) when is_map(Map) ->
    #{
        n_match => maps:get(n_match, Map, 24),
        n_max => maps:get(n_max, Map, 64),
        n_min => maps:get(n_min, Map, 48)
    }.

%% All gates that silently disable speculation for a request:
%%  - the backend must implement the spec callbacks and not veto
%%    (the llama backend vetoes when thinking markers are
%%    configured: spec_step bypasses its marker mapping);
%%  - recurrent / hybrid memories refuse the partial seq_rm every
%%    draft mismatch needs, unless an MTP draft is short enough for
%%    the backend's recurrent-state snapshots (spec_rollback/1);
%%  - an MTP draft is verified by argmax: greedy requests only;
%%  - thinking-enabled requests route tokens off context_tokens;
%%  - logprobs ride the normal per-token sampling path.
spec_gates_ok(Req, Cfg, Data) ->
    B = Data#data.backend,
    Family = Data#data.family,
    %% Every admission path that reaches here built a sampler, so
    %% last_sampler_cfg is always a map.
    SamplerCfg = Req#req.last_sampler_cfg,
    Recurrent = maps:get(recurrent, Family, false),
    Hybrid = maps:get(hybrid, Family, false),
    spec_backend_ok(B) andalso
        B:spec_supported(Data#data.backend_state) andalso
        (not (Recurrent orelse Hybrid) orelse spec_rollback_ok(Cfg, Data)) andalso
        (maps:get(type, Cfg, ngram_mod) =:= ngram_mod orelse spec_greedy(SamplerCfg)) andalso
        Req#req.thinking =:= disabled andalso
        maps:get(logprobs, SamplerCfg, 0) =:= 0.

spec_rollback_ok(#{type := T, n_max := N}, #data{backend = B, backend_state = S}) when
    T =:= mtp; T =:= dspark
->
    erlang:function_exported(B, spec_rollback, 1) andalso B:spec_rollback(S) >= N;
spec_rollback_ok(_Cfg, _Data) ->
    false.

%% The sampler picks the most likely token; the backend refuses the
%% MTP step otherwise (and the request then decodes without drafts).
spec_greedy(SamplerCfg) ->
    maps:get(temperature, SamplerCfg, 0.0) =< 0 andalso not maps:is_key(grammar, SamplerCfg).

spec_backend_ok(B) ->
    lists:all(
        fun({F, A}) -> erlang:function_exported(B, F, A) end,
        [
            {spec_supported, 1},
            {spec_new, 2},
            {spec_begin, 4},
            {spec_draft, 5},
            {spec_accept, 4},
            {spec_free, 2},
            {spec_step, 4}
        ]
    ).

%% Per-model speculator resource, keyed by config. The shared ngram
%% table persisting across requests is the point; a config change
%% recreates it only when no spec-enabled request is in flight.
ensure_spec_resource(#{type := dspark}, #data{dspark = {dspark, Ref}} = Data) ->
    {ok, Ref, Data};
ensure_spec_resource(#{type := dspark}, _Data) ->
    error;
ensure_spec_resource(Cfg, #data{spec = {Cfg, Ref}} = Data) ->
    {ok, Ref, Data};
ensure_spec_resource(Cfg, #data{spec = undefined} = Data) ->
    new_spec_resource(Cfg, Data);
ensure_spec_resource(Cfg, #data{spec = {_Other, OldRef}} = Data) ->
    InFlight = lists:any(
        fun(#req{spec = C}) -> C =/= undefined end,
        maps:values(Data#data.req_table)
    ),
    case InFlight of
        true ->
            error;
        false ->
            _ = backend_call(Data, spec_free, [OldRef]),
            new_spec_resource(Cfg, Data#data{spec = undefined})
    end.

new_spec_resource(Cfg, Data) ->
    case backend_call(Data, spec_new, [Cfg#{n_seq => Data#data.n_seq_max}]) of
        {ok, Ref} -> {ok, Ref, Data#data{spec = {Cfg, Ref}}};
        {error, _} -> error
    end.

%% Decide whether this tick runs speculatively: exactly one active
%% request, spec-enabled, decode-ready, with at least one generated
%% token (IdLast). Ships the committed delta to the speculator and
%% returns the (truncated) draft, or falls back to the normal path.
maybe_spec_tick(#data{req_table = Tab} = Data) ->
    Active = [R || R <- maps:values(Tab), not R#req.finishing],
    case Active of
        [
            #req{
                spec = Cfg,
                pending_first = undefined,
                prefill_cursor = undefined,
                sampler_ref = SRef,
                generated = [_ | _]
            } = Req
        ] when Cfg =/= undefined, SRef =/= undefined ->
            spec_draft_for(Req, Data);
        _ ->
            {no, Data}
    end.

request_spec_ref(#{type := dspark}, #data{dspark = {dspark, Ref}}) -> Ref;
request_spec_ref(_, #data{spec = {_, Ref}}) -> Ref.

spec_draft_for(#req{spec = Cfg} = Req, Data) ->
    SpecRef = request_spec_ref(Cfg, Data),
    GenLen = length(Req#req.generated),
    Remaining = Req#req.response_target - GenLen,
    %% committed per spec tick <= draft length + 1, so capping the
    %% draft at Remaining - 1 makes response_target overshoot
    %% impossible; the batch budget bounds the verify decode.
    MaxDraft = lists:min([
        Data#data.total_batch_budget,
        Remaining - 1,
        maps:get(n_max, Cfg)
    ]),
    case MaxDraft >= 1 of
        false ->
            {no, Data};
        true when map_get(type, Cfg) =:= mtp; map_get(type, Cfg) =:= dspark ->
            %% The MTP drafter drafts inside the step, after sampling the
            %% token it drafts from.
            {spec, Req, {map_get(type, Cfg), SpecRef, MaxDraft}, Data};
        true ->
            K = Req#req.spec_prompt_len + GenLen,
            Cursor = Req#req.spec_cursor,
            %% Delta = committed[Cursor..K-2]; IdLast = committed[K-1].
            %% Both live in the generated suffix (Cursor >= prompt len).
            GenBase = Cursor - Req#req.spec_prompt_len,
            Delta = lists:sublist(
                Req#req.generated, GenBase + 1, (K - 1) - Cursor
            ),
            IdLast = lists:last(Req#req.generated),
            Call = backend_call(Data, spec_draft, [
                SpecRef, Req#req.seq_id, IdLast, Delta
            ]),
            case Call of
                {ok, []} ->
                    Req1 = Req#req{spec_cursor = K - 1},
                    {no, put_req(Data, Req1)};
                {ok, Draft0} ->
                    Draft = lists:sublist(Draft0, MaxDraft),
                    Req1 = Req#req{spec_cursor = K - 1},
                    {spec, Req1, Draft, put_req(Data, Req1)};
                {error, _} ->
                    %% Drafting failure is never fatal; disable
                    %% speculation for the request and fall back.
                    {no, put_req(Data, Req#req{spec = undefined})}
            end
    end.

%% One speculative tick: backend spec_step commits between 1 and
%% length(Draft) + 1 tokens; feed each through the normal decode
%% commit clause one at a time (so stop-sequence scanning, stream
%% events, warm-save triggers and terminal checks all apply), trim
%% the KV overshoot when a stop string fires mid-batch, then report
%% acceptance back to the speculator.
run_spec_tick(Data, Req, Draft) ->
    SeqId = Req#req.seq_id,
    Call = backend_call(Data, spec_step, [Req#req.sampler_ref, SeqId, Draft]),
    case counted_round(Call, Draft) of
        {ok, {spec, Committed, Eog, NAcc, NDrafted}} ->
            {Leftover, Data1} = apply_spec_round(SeqId, Committed, Eog, Data),
            Data2 =
                case Leftover of
                    0 -> Data1;
                    _ -> spec_trim_overshoot(SeqId, Data1)
                end,
            Data3 = spec_record_feedback(
                SeqId, NDrafted, NAcc, request_spec_ref(Req#req.spec, Data), Data2
            ),
            tick_after_step(Data3, [], []);
        {error, not_greedy} ->
            %% Refused before any decode: the request goes on without
            %% drafts.
            tick_after_step(put_req(Data, Req#req{spec = undefined}), [], []);
        {error, Reason} ->
            case is_recoverable_decode_error(Reason) of
                true ->
                    recover_in_place(Data, Reason);
                false ->
                    fail_all_requests(Data, Reason),
                    {stop, {step_failed, Reason}, Data}
            end
    end.

counted_round({ok, {spec, Tokens, Eog, NAcc}}, {mtp, _, Cap}) ->
    {ok, {spec, Tokens, Eog, NAcc, Cap}};
counted_round({ok, {spec, Tokens, Eog, NAcc}}, TokensDrafted) when is_list(TokensDrafted) ->
    {ok, {spec, Tokens, Eog, NAcc, length(TokensDrafted)}};
counted_round(Result, _) ->
    Result.

%% =============================================================================
%% MTP rounds for several requests
%%
%% With an MTP drafter and two or more requests, a tick can verify every
%% request's next token, and the guesses of the requests that draft, in
%% one target decode (backend mtp_step_batch/4). That decode replaces
%% every logits row, so it must hold every request that is waiting for a
%% token: the tick runs only when all of them can join it (decode-ready,
%% no logprobs) and otherwise falls back to the normal co-batched step,
%% which also holds all of them. A request that does not draft (not MTP,
%% or one token left) joins with no guess.
%% =============================================================================

maybe_mtp_batch_tick(#data{spec = {#{type := mtp, n_max := NMax}, SpecRef}} = Data) ->
    Active = [R || R <- maps:values(Data#data.req_table), not R#req.finishing],
    Ready = lists:all(fun mtp_batch_ready/1, Active),
    Drafting = [R || R <- Active, R#req.spec =/= undefined],
    N = length(Active),
    MaxDraft = min(NMax, Data#data.total_batch_budget div max(1, N) - 1),
    case
        N >= 2 andalso N =< ?MTP_BATCH_MAX andalso Ready andalso Drafting =/= [] andalso
            MaxDraft >= 1 andalso
            erlang:function_exported(Data#data.backend, mtp_step_batch, 4)
    of
        true ->
            Items = [
                mtp_batch_item(R, MaxDraft)
             || R <- lists:sort(fun(A, B) -> A#req.seq_id =< B#req.seq_id end, Active)
            ],
            {batch, Items, MaxDraft, SpecRef};
        false ->
            no
    end;
maybe_mtp_batch_tick(_Data) ->
    no.

mtp_batch_ready(#req{media_state = pending}) ->
    false;
mtp_batch_ready(#req{mtp_batch = false}) ->
    false;
mtp_batch_ready(#req{prefill_cursor = undefined, sampler_ref = Ref, last_sampler_cfg = Cfg}) when
    Ref =/= undefined
->
    maps:get(logprobs, Cfg, 0) =:= 0;
mtp_batch_ready(_Req) ->
    false.

%% A drafting request guesses up to as many tokens as it may still
%% emit after the next one (so the committed tokens never pass its
%% target); the others decode their next token alone.
mtp_batch_item(#req{sampler_ref = Ref, seq_id = Seq, pending_first = undefined} = Req, MaxDraft) ->
    {Ref, Seq, mtp_batch_drafts(Req, MaxDraft, 1)};
mtp_batch_item(#req{sampler_ref = Ref, seq_id = Seq, pending_first = {Tok, _}} = Req, MaxDraft) ->
    {Ref, Seq, mtp_batch_drafts(Req, MaxDraft, 0), Tok}.

mtp_batch_drafts(#req{spec = undefined}, _, _) ->
    [];
mtp_batch_drafts(#req{matched_stop = Stop}, _, _) when Stop =/= undefined ->
    [];
mtp_batch_drafts(Req, MaxDraft, NewTokens) ->
    Cap = min(MaxDraft, Req#req.response_target - length(Req#req.generated) - NewTokens),
    case Cap >= 1 of
        true -> {auto, Cap};
        false -> []
    end.

%% Every request's committed tokens go through the decode commit clause
%% as in a lone MTP round (stop strings, events, saves, terminal
%% checks); a request that drafted feeds its acceptance back.
run_mtp_batch_tick(Data, Items, MaxDraft, SpecRef) ->
    case backend_call(Data, mtp_step_batch, [SpecRef, Items, MaxDraft]) of
        {ok, Results, _Times} ->
            Data1 = lists:foldl(
                fun({Seq, Committed, Eog, NAcc, NDrafted}, D0) ->
                    {Leftover, D1} = apply_spec_round(Seq, Committed, Eog, D0),
                    D2 =
                        case Leftover of
                            0 -> D1;
                            _ -> spec_trim_overshoot(Seq, D1)
                        end,
                    %% What the drafter actually gave (fewer than the cap,
                    %% or none after an end-of-generation token).
                    case NDrafted of
                        0 -> D2;
                        _ -> spec_record_feedback(Seq, NDrafted, NAcc, SpecRef, D2)
                    end
                end,
                Data,
                Results
            ),
            tick_after_step(Data1, [], []);
        {error, {Refused, Seq}} when Refused =:= not_greedy; Refused =:= not_supported ->
            %% Refused before any sampling or decode, every row intact:
            %% only the named request loses drafting, and this tick runs
            %% the ordinary co-batched step instead.
            step_tick_ops(refuse_mtp_batch(Refused, Seq, Data));
        {error, Refused} when Refused =:= not_greedy; Refused =:= not_supported ->
            %% A backend that does not name the sequence: every request
            %% of the round goes on without drafts.
            Seqs = [element(2, Item) || Item <- Items],
            step_tick_ops(
                lists:foldl(fun(S, D) -> refuse_mtp_batch(Refused, S, D) end, Data, Seqs)
            );
        {error, Reason} ->
            case is_recoverable_decode_error(Reason) orelse Reason =:= stale_logits of
                true ->
                    recover_in_place(Data, Reason);
                false ->
                    fail_all_requests(Data, Reason),
                    {stop, {step_failed, Reason}, Data}
            end
    end.

%% A sampler that is not greedy can still join a round without guesses;
%% one the backend refuses outright (logprobs) cannot join at all.
refuse_mtp_batch(Refused, Seq, Data) ->
    case maps:find(Seq, Data#data.req_table) of
        {ok, R} ->
            put_req(Data, R#req{spec = undefined, mtp_batch = Refused =:= not_greedy});
        error ->
            Data
    end.

%% =============================================================================
%% Speculation: committing drafted tokens
%%
%% Shared by the ngram, lone MTP and batched MTP rounds: feed committed
%% tokens through the decode commit clause, trim a KV overshoot, report
%% acceptance back to the drafter, and which decode errors recover in place.
%% =============================================================================

%% Feed committed tokens one at a time through the decode commit
%% clause, stopping as soon as the request flips to finishing (a
%% stop string matched mid-batch). Returns how many committed tokens
%% were NOT applied - those are in KV but not in context_tokens and
%% must be trimmed.
%% A round's tokens are all in the KV only once the round returns, so
%% a continued save keyed inside the round would pack cells its key
%% does not cover: it waits for the round's last token.
apply_spec_round(SeqId, Committed, Eog, Data) ->
    Data1 = update_req(SeqId, fun(R) -> R#req{in_spec_round = true} end, Data),
    {Leftover, Data2} = apply_spec_committed(SeqId, Committed, Eog, Data1),
    Data3 = update_req(
        SeqId,
        fun
            (#req{finishing = true} = R) -> R#req{in_spec_round = false};
            (R) -> maybe_fire_continued_for_req(R#req{in_spec_round = false}, Data2)
        end,
        Data2
    ),
    {Leftover, Data3}.

update_req(SeqId, Fun, Data) ->
    case maps:find(SeqId, Data#data.req_table) of
        {ok, Req} -> put_req(Data, Fun(Req));
        error -> Data
    end.

apply_spec_committed(_SeqId, [], _Eog, Data) ->
    {0, Data};
apply_spec_committed(SeqId, [Tok | Rest] = All, Eog, Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    case Req#req.finishing of
        true ->
            {length(All), Data};
        false ->
            EogFlag =
                case Rest of
                    [] -> Eog;
                    _ -> 0
                end,
            Result =
                case Req#req.pending_first of
                    undefined -> {token, Tok, EogFlag};
                    {Tok, _} -> prefilled
                end,
            Data1 = apply_step_results([{{SeqId, {decode, spec}}, Result}], Data),
            apply_spec_committed(SeqId, Rest, Eog, Data1)
    end.

%% Roll KV back to exactly context_tokens after a mid-batch stop
%% match, so the finish save and session pinning (both keyed on
%% context_tokens) see consistent state. A recurrent memory can refuse
%% a rollback deeper than its snapshots: the request then keeps no
%% save and no pin of that state.
spec_trim_overshoot(SeqId, Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    case backend_seq_rm_from(SeqId, length(Req#req.context_tokens), Data) of
        ok -> Data;
        {error, _} -> put_req(Data, Req#req{kv_untrimmed = true})
    end.

spec_record_feedback(_SeqId, 0, _NAcc, _SpecRef, Data) ->
    Data;
spec_record_feedback(SeqId, NDrafted, NAcc, SpecRef, Data) ->
    _ = backend_call(Data, spec_accept, [SpecRef, SeqId, NAcc]),
    case maps:find(SeqId, Data#data.req_table) of
        {ok, Req} ->
            put_req(Data, Req#req{
                spec_drafted = Req#req.spec_drafted + NDrafted,
                spec_accepted = Req#req.spec_accepted + NAcc,
                spec_rounds = Req#req.spec_rounds + 1
            });
        error ->
            Data
    end.

%% Decode errors the engine recovers from in place (the model stays
%% loaded): the per-step budget tripped (`decode_timeout`),
%% an external `request_abort` fired (`decode_aborted`), or `llama_decode`
%% returned a hard failure (`decode_failed`, e.g. "no KV slot" from a
%% prompt that overflows the context). Recovery resets the context and
%% fails the in-flight requests cleanly rather than crash-looping the
%% model; recovery is coarse (it cannot attribute the failure to a single
%% row), so the server keeps over-length prompts out via truncation.
is_recoverable_decode_error(decode_timeout) -> true;
is_recoverable_decode_error(decode_aborted) -> true;
is_recoverable_decode_error(decode_failed) -> true;
is_recoverable_decode_error({decode_timeout, _}) -> true;
is_recoverable_decode_error({decode_failed, _}) -> true;
is_recoverable_decode_error(_) -> false.

%% =============================================================================
%% Tick: building the batch and applying its results
%%
%% The co-batched step: cancellations, the op list (prefill slices and decode
%% rows within the batch budget), then each row's result applied to its
%% request.
%% =============================================================================

%% Pair each op with its result by matching on seq_id. The backend
%% returns results in op-list order but we tolerate reordering by
%% looking up each op's result via its seq_id; the (seq_id, op)
%% pair is unique within a tick.
pair_ops_with_results(OpList, Results) ->
    ResultBySeq = maps:from_list(Results),
    [{Op, maps:get(SeqId, ResultBySeq)} || {SeqId, _} = Op <- OpList].

%% After a step (or a no-op tick), walk finishing-marked reqs,
%% emit replies/stream-done, free samplers + seqs, dispatch from
%% the pending FIFO if any seq slot freed up, then re-arm or idle.
tick_after_step(Data, PreFinishers, Actions0) ->
    %% Mark requests that hit terminal conditions in this tick.
    Data1 = mark_terminal(Data),
    {Data2, Actions1} = finish_marked_reqs(Data1, Actions0),
    {Data3, Actions2} = dispatch_pending_admits(Data2, Actions1),
    %% Pre-finishers were marked before the step (e.g. cancel hit). They
    %% are already drained inside finish_marked_reqs, so PreFinishers
    %% is just informational.
    _ = PreFinishers,
    case map_size(Data3#data.req_table) of
        0 ->
            ok = obs_refresh(idle, Data3),
            {next_state, idle, Data3, Actions2};
        _ ->
            schedule_tick(),
            {keep_state, Data3, Actions2}
    end.

%% Honour any cancel_pending flags raised by the cancel cast since
%% the previous tick: mark those reqs as finishing so the finisher
%% pass picks them up.
honour_cancellations(Data) ->
    Reqs = maps:values(Data#data.req_table),
    lists:foldl(
        fun
            (#req{cancel_pending = true} = R, Acc) ->
                put_req(Acc, R#req{finishing = true});
            (_R, Acc) ->
                Acc
        end,
        Data,
        Reqs
    ).

%% Build the op list for this tick. Returns {OpList, FinishersFirst}.
%% FinishersFirst is requests that have already hit a terminal
%% condition (response_target met, eog flag, cancel) and don't
%% participate in this tick; they're finalised in the post-step
%% finisher walk.
build_op_list(Data) ->
    Reqs = maps:values(Data#data.req_table),
    Active = [R || R <- Reqs, not R#req.finishing],
    {DecodeOps, PrefillOps} = lists:foldr(
        fun(R, {Decodes, Prefills}) ->
            case R#req.media_state =:= pending orelse R#req.prefill_cursor of
                true ->
                    %% Media-pending request: no ops until its
                    %% sole-active media prefill runs.
                    {Decodes, Prefills};
                undefined ->
                    case R#req.sampler_ref of
                        undefined ->
                            %% prefill_only completed prefill: it's a
                            %% finisher this tick.
                            {Decodes, Prefills};
                        Ref ->
                            {[{R#req.seq_id, {decode, Ref}} | Decodes], Prefills}
                    end;
                [] ->
                    {Decodes, Prefills};
                Slice ->
                    {Decodes, [{R#req.seq_id, {prefill, Slice}} | Prefills]}
            end
        end,
        {[], []},
        Active
    ),
    Ops = apply_batch_budget(DecodeOps ++ PrefillOps, Data),
    {Ops, []}.

%% Bound the op list to total_batch_budget. Decode rows (each 1
%% token) are kept whole; prefill rows are sliced head-first.
%% Each prefill row is additionally capped at `prefill_chunk_size`
%% so a long prompt doesn't monopolise the batch.
apply_batch_budget(Ops, Data) ->
    Budget = Data#data.total_batch_budget,
    ChunkSize = maps:get(prefill_chunk_size, Data#data.policy, infinity),
    DecCount = length([1 || {_, {decode, _}} <- Ops]),
    case DecCount >= Budget of
        true ->
            %% n_batch is smaller than the number of in-flight
            %% decoders. Operator misconfiguration; surface as an
            %% empty-tick error.
            erlang:error({n_batch_too_small_for_n_seq_max, Budget, DecCount});
        false ->
            slice_prefills(Ops, Budget - DecCount, ChunkSize)
    end.

slice_prefills(Ops, Remaining, ChunkSize) ->
    slice_prefills(Ops, Remaining, ChunkSize, []).

slice_prefills([], _Remaining, _ChunkSize, Acc) ->
    lists:reverse(Acc);
slice_prefills([{SeqId, {decode, R}} | T], Remaining, ChunkSize, Acc) ->
    slice_prefills(T, Remaining, ChunkSize, [{SeqId, {decode, R}} | Acc]);
slice_prefills([{_SeqId, {prefill, _Tokens}} | T], Remaining, ChunkSize, Acc) when
    Remaining =< 0
->
    %% Budget exhausted: drop this prefill from the current tick;
    %% it'll resume next tick. apply_step_results doesn't see this
    %% op so the cursor stays where it was.
    slice_prefills(T, 0, ChunkSize, Acc);
slice_prefills([{SeqId, {prefill, Tokens}} | T], Remaining, ChunkSize, Acc) ->
    Cap = prefill_slice_cap(length(Tokens), Remaining, ChunkSize),
    case Cap >= length(Tokens) of
        true ->
            slice_prefills(
                T, Remaining - length(Tokens), ChunkSize, [{SeqId, {prefill, Tokens}} | Acc]
            );
        false ->
            Slice = lists:sublist(Tokens, Cap),
            slice_prefills(T, Remaining - Cap, ChunkSize, [{SeqId, {prefill, Slice}} | Acc])
    end.

prefill_slice_cap(N, Remaining, infinity) ->
    min(N, Remaining);
prefill_slice_cap(N, Remaining, ChunkSize) when is_integer(ChunkSize), ChunkSize > 0 ->
    min(N, min(Remaining, ChunkSize)).

%% Apply step result list back into the req_table. Each entry is
%% the op the scheduler sent paired with the backend's result for
%% that op. Prefill results advance the cursor by the actual slice
%% length the slicer kept; decode results append the sampled token.
apply_step_results([], Data) ->
    Data;
apply_step_results([{{SeqId, {prefill, Slice}}, Result} | T], Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    SentLen = length(Slice),
    Cursor0 =
        case Req#req.prefill_cursor of
            undefined -> [];
            L -> L
        end,
    Remaining = lists:nthtail(SentLen, Cursor0),
    NewContext = Req#req.context_tokens ++ Slice,
    NewCursor =
        case Remaining of
            [] -> undefined;
            _ -> Remaining
        end,
    Req1 = Req#req{
        prefill_cursor = NewCursor,
        context_tokens = NewContext,
        generation_started_at =
            case Req#req.generation_started_at of
                undefined -> erlang:monotonic_time(millisecond);
                G -> G
            end
    },
    %% Cold save fires only on the transition from cursor non-empty
    %% to cursor empty: at that point the seq's KV holds exactly the
    %% trimmed prefix that cold_save_split selected, and the
    %% remainder rotates back into prefill_cursor. Continued saves
    %% count from what the cache already holds: the last boundary
    %% saved, or the prefix a warm admission restored.
    Req2 =
        case NewCursor of
            undefined ->
                Saved = max(Req1#req.last_save_at, Req1#req.cache_hit_prefix_len),
                maybe_fire_cold_save(Req1#req{last_save_at = Saved}, Data);
            _ ->
                Req1
        end,
    Req3 = prefill_result(Result, Req2, Data),
    apply_step_results(T, put_req(Data, Req3));
apply_step_results([{{SeqId, {decode, _}}, prefilled} | T], Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    {Tok, EogFlag} = Req#req.pending_first,
    Req1 = Req#req{context_tokens = Req#req.context_tokens ++ [Tok], pending_first = undefined},
    apply_step_results(T, put_req(Data, after_token_commit(Req1, EogFlag, Data)));
apply_step_results([{{SeqId, {decode, S}}, {token, Tok, EogFlag, {SampledLp, Top}}} | T], Data) ->
    %% Logprobs variant: peel the payload off, deliver it (event for
    %% streaming callers, accumulator for standard mode), then re-run
    %% the plain token clause. The logprobs event precedes the
    %% corresponding token / token_id events.
    Req = maps:get(SeqId, Data#data.req_table),
    LpMap = #{token_id => Tok, logprob => SampledLp, top => Top},
    Req1 = req_logprobs(Req, LpMap),
    apply_step_results(
        [{{SeqId, {decode, S}}, {token, Tok, EogFlag}} | T], put_req(Data, Req1)
    );
apply_step_results([{{SeqId, {decode, _}}, {token, Tok, EogFlag}} | T], Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    Req1 = req_append_token(Req, Tok),
    Req2 = req_stream_emit(Req1, Tok, Data),
    apply_step_results(T, put_req(Data, after_token_commit(Req2, EogFlag, Data)));
apply_step_results([{{SeqId, {decode, S}}, {thinking_token, Tok}} | T], Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    case Req#req.thinking_capped of
        true ->
            %% Caller-side thinking budget was already hit. Route
            %% this token through the normal post-thinking pipeline
            %% so generation progresses; the backend can keep
            %% emitting thinking_token without surprises.
            apply_step_results(
                [{{SeqId, {decode, S}}, {token, Tok, 0}} | T], Data
            );
        false ->
            %% Thinking tokens are NOT appended to generated/context_tokens:
            %% they belong to a separate content track and the cache
            %% is keyed on the post-thinking output. The backend is
            %% responsible for any internal bookkeeping needed to
            %% keep its KV state consistent.
            Req1 = req_thinking_emit(Req, Tok, Data),
            apply_step_results(T, put_req(Data, Req1))
    end;
apply_step_results([{{SeqId, {decode, _}}, thinking_end} | T], Data) ->
    Req = maps:get(SeqId, Data#data.req_table),
    Req1 = req_thinking_end(Req, Data),
    apply_step_results(T, put_req(Data, Req1)).

prefill_result(prefilled, Req, _Data) ->
    Req;
prefill_result({token, Tok, Eog, {Lp, Top}}, Req, Data) ->
    Req1 = req_logprobs(Req, #{token_id => Tok, logprob => Lp, top => Top}),
    prefill_result({token, Tok, Eog}, Req1, Data);
prefill_result({token, Tok, Eog}, Req, Data) ->
    %% The stream can expose this token now. Only its ingestion on the next
    %% tick may advance context_tokens or publish a checkpoint that includes it.
    req_stream_emit(Req#req{generated = [Tok], pending_first = {Tok, Eog}}, Tok, Data).

after_token_commit(Req, Eog, Data) ->
    case
        Eog =:= 1 orelse length(Req#req.generated) >= Req#req.response_target orelse
            Req#req.matched_stop =/= undefined
    of
        true -> Req#req{finishing = true};
        false -> maybe_fire_continued_for_req(Req, Data)
    end.

%% Deliver a per-token logprobs map: streaming callers get it as an
%% `{erllama, Ref, {logprobs, Map}}` event; standard-mode requests
%% accumulate it for the result's `logprobs` key.
req_logprobs(
    #req{mode = streaming, caller_pid = Pid, request_ref = Ref} = Req, LpMap
) when is_pid(Pid), is_reference(Ref) ->
    Pid ! {erllama, Ref, {logprobs, LpMap}},
    Req;
req_logprobs(#req{mode = standard} = Req, LpMap) ->
    Req#req{logprobs_acc = [LpMap | Req#req.logprobs_acc]};
req_logprobs(Req, _LpMap) ->
    Req.

%% Append the token to both context_tokens and generated.
req_append_token(Req, Token) ->
    Req#req{
        context_tokens = Req#req.context_tokens ++ [Token],
        generated = Req#req.generated ++ [Token]
    }.

%% =============================================================================
%% Streaming and thinking output
%% =============================================================================

%% Stream a token to the caller (no-op for non-streaming modes
%% unless stop_sequences are active, in which case we still need to
%% accumulate detokenized bytes so an early match can stop the
%% request and trim the eventual standard-mode reply).
req_stream_emit(
    #req{stop_pattern = undefined, mode = streaming, caller_pid = Pid, request_ref = Ref} = Req,
    Token,
    Data
) ->
    _ =
        case backend_call(Data, detokenize, [[Token]]) of
            Bin when is_binary(Bin), Bin =/= <<>> ->
                Pid ! {erllama, Ref, {token, Bin}};
            _ ->
                ok
        end,
    Pid ! {erllama, Ref, {token_id, Token}},
    Req;
req_stream_emit(#req{stop_pattern = undefined} = Req, _Token, _Data) ->
    Req;
req_stream_emit(Req, Token, Data) ->
    Chunk =
        case backend_call(Data, detokenize, [[Token]]) of
            B when is_binary(B) -> B;
            _ -> <<>>
        end,
    Buf = <<(Req#req.pending_text)/binary, Chunk/binary>>,
    case binary:match(Buf, Req#req.stop_pattern) of
        {Pos, Len} ->
            Match = binary:part(Buf, Pos, Len),
            Prefix = binary:part(Buf, 0, Pos),
            maybe_emit_stream(Req, Prefix, Token),
            Req#req{pending_text = <<>>, matched_stop = Match};
        nomatch ->
            case Req#req.mode of
                streaming ->
                    Hold = max(Req#req.stop_max_len - 1, 0),
                    Total = byte_size(Buf),
                    EmitN = max(Total - Hold, 0),
                    Safe = binary:part(Buf, 0, EmitN),
                    Tail = binary:part(Buf, EmitN, Total - EmitN),
                    maybe_emit_stream(Req, Safe, Token),
                    Req#req{pending_text = Tail};
                _ ->
                    Req#req{pending_text = Buf}
            end
    end.

maybe_emit_stream(
    #req{mode = streaming, caller_pid = Pid, request_ref = Ref}, Text, Token
) when
    is_pid(Pid), is_reference(Ref)
->
    _ =
        case Text of
            <<>> -> ok;
            _ -> Pid ! {erllama, Ref, {token, Text}}
        end,
    Pid ! {erllama, Ref, {token_id, Token}},
    ok;
maybe_emit_stream(_Req, _Text, _Token) ->
    ok.

%% Thinking-phase token. Detokenises the new id and forwards it as
%% {erllama, Ref, {thinking, Bin}} to streaming callers
%% that opted in via `thinking = enabled`. The bytes are also kept
%% on the #req so the backend's thinking_signature/2 fallback can
%% be derived from the accumulated text. A thinking_token arriving
%% on a non-streaming or thinking-disabled request is treated as a
%% backend bug -- the request is failed via erllama_error.
req_thinking_emit(#req{thinking = disabled} = Req, _Token, _Data) ->
    fail_thinking_disabled(Req),
    Req#req{finishing = true, errored = thinking_not_enabled};
req_thinking_emit(
    #req{mode = streaming, caller_pid = Pid, request_ref = Ref} = Req,
    Token,
    Data
) when
    is_pid(Pid), is_reference(Ref)
->
    Bin =
        case backend_call(Data, detokenize, [[Token]]) of
            B when is_binary(B) -> B;
            _ -> <<>>
        end,
    Req1 = Req#req{
        thinking_bytes = <<(Req#req.thinking_bytes)/binary, Bin/binary>>
    },
    case Bin of
        <<>> ->
            %% Empty detokenisation doesn't consume the budget and
            %% isn't observed by the caller.
            Req1;
        _ ->
            Pid ! {erllama, Ref, {thinking, Bin}},
            Req2 = Req1#req{thinking_count = Req1#req.thinking_count + 1},
            maybe_cap_thinking(Req2, Data)
    end;
req_thinking_emit(Req, _Token, _Data) ->
    %% Non-streaming caller with thinking_token in flight: drop the
    %% delta but keep the bytes for the eventual signature so
    %% downstream consumers that just want stats still see a
    %% coherent thinking_end. Mostly a defensive branch.
    Req.

%% Caller-side thinking budget. When the count of delivered
%% `{thinking_delta, _}` payloads reaches the configured budget,
%% synthesise the `erllama_thinking_end` close immediately so the
%% caller sees a coherent thinking block; subsequent
%% `{thinking_token, _}` step results are routed through the
%% normal token pipeline by apply_step_results.
maybe_cap_thinking(#req{thinking_budget = undefined} = Req, _Data) ->
    Req;
maybe_cap_thinking(#req{thinking_count = N, thinking_budget = B} = Req, _Data) when
    N < B
->
    Req;
maybe_cap_thinking(
    #req{caller_pid = Pid, request_ref = Ref} = Req, Data
) when
    is_pid(Pid), is_reference(Ref)
->
    Sig = thinking_signature(Req, Data),
    Pid ! {erllama, Ref, {thinking_end, Sig}},
    Req#req{thinking_bytes = <<>>, thinking_capped = true};
maybe_cap_thinking(Req, _Data) ->
    Req#req{thinking_bytes = <<>>, thinking_capped = true}.

req_thinking_end(#req{thinking_capped = true} = Req, _Data) ->
    %% The caller-side budget already synthesised the close;
    %% suppress a late `thinking_end` from the backend so the
    %% caller doesn't see two close markers.
    Req;
req_thinking_end(
    #req{mode = streaming, caller_pid = Pid, request_ref = Ref} = Req,
    Data
) when
    is_pid(Pid), is_reference(Ref)
->
    Sig = thinking_signature(Req, Data),
    Pid ! {erllama, Ref, {thinking_end, Sig}},
    Req#req{thinking_bytes = <<>>};
req_thinking_end(Req, _Data) ->
    Req#req{thinking_bytes = <<>>}.

%% Resolve the integrity signature for the just-closed thinking
%% block. Calls the backend's optional `thinking_signature/3` with
%% the accumulated thinking bytes; otherwise falls back to `<<>>`
%% so the downstream omits `signature_delta` from its SSE output.
thinking_signature(#req{seq_id = SeqId, thinking_bytes = Bytes}, #data{
    backend = Mod, backend_state = S
}) ->
    case erlang:function_exported(Mod, thinking_signature, 3) of
        true ->
            case Mod:thinking_signature(S, SeqId, Bytes) of
                Bin when is_binary(Bin) -> Bin;
                _ -> <<>>
            end;
        false ->
            <<>>
    end.

%% Surface the contract violation to the caller and shut the
%% request down. A thinking_token arriving on a request that did not
%% set `thinking = enabled` indicates a backend that's ignoring the
%% per-request flag.
fail_thinking_disabled(#req{
    mode = streaming,
    caller_pid = Pid,
    request_ref = Ref
}) when
    is_pid(Pid), is_reference(Ref)
->
    erllama_inflight:unregister(Ref),
    Pid ! {erllama, Ref, {error, thinking_not_enabled}},
    ok;
fail_thinking_disabled(_Req) ->
    ok.

%% =============================================================================
%% Terminal checks and saves
%%
%% Whether a request is done, and the cold, continued and agent-prefix saves
%% fired on the way.
%% =============================================================================

%% Mark any req whose generated count >= response_target as
%% finishing. Called after apply_step_results so we don't mutate
%% the table mid-iteration.
mark_terminal(Data) ->
    Reqs = maps:values(Data#data.req_table),
    lists:foldl(
        fun(R, Acc) ->
            case R#req.finishing of
                true ->
                    Acc;
                false when
                    R#req.prefill_cursor =:= undefined,
                    R#req.mode =:= prefill_only
                ->
                    %% prefill_only finishes as soon as prefill is done.
                    put_req(Acc, R#req{finishing = true});
                false ->
                    Acc
            end
        end,
        Data,
        Reqs
    ).

%% Cold-save firing as each ladder segment finishes prefilling. When
%% cold_save_segments still has entries, the just-drained boundary is an
%% internal one: the seq's KV holds exactly context_tokens (an aligned
%% prefix), kv_pack captures it, and the next segment rotates into
%% prefill_cursor. An empty list means the final remainder just drained:
%% no cold save (the finish save covers the full prompt). `undefined`
%% means no cold ladder (prefill_only mode or warm path).
maybe_fire_cold_save(Req = #req{cold_save_segments = undefined}, _Data) ->
    Req;
maybe_fire_cold_save(Req = #req{cold_save_segments = []}, _Data) ->
    Req#req{cold_save_segments = undefined, prefill_cursor = undefined};
maybe_fire_cold_save(
    Req = #req{cold_save_segments = [{Reason, Next} | Rest], context_tokens = Ctx},
    Data
) ->
    %% The head entry's reason is for the boundary that just drained
    %% (ctx is exactly that boundary). `agent_prefix` goes through a
    %% helper that also pins the row; every other boundary is a plain
    %% cold save.
    Req0 =
        case Reason of
            agent_prefix -> fire_agent_prefix_save(Ctx, Req, Data);
            _ -> fire_save_for_tokens(Reason, Ctx, Req, Data)
        end,
    %% Next is the following segment to prefill. When the trim boundary is
    %% the full prompt length the trailing remainder is empty: treat it as
    %% no further prefill (undefined cursor) rather than an empty cursor.
    NextCursor =
        case Next of
            [] -> undefined;
            _ -> Next
        end,
    Req0#req{
        cold_save_segments = Rest,
        last_save_at = length(Ctx),
        prefill_cursor = NextCursor
    }.

%% Fire the static-prefix (agent_prefix) checkpoint for `Ctx` (the
%% first N tokens) and pin it. Bypasses the cold_min/cold_max band
%% (only the min_tokens floor). Calls `fire_save_if/5` (NOT the writer
%% directly) so the writer's `{error, already_present}` is normalised
%% to `fired`: the row exists either way, which is exactly when we
%% pin. Computes the key itself (deterministic from the tokens) so no
%% other save path's return contract changes.
fire_agent_prefix_save(Ctx, Req, Data) ->
    Should = length(Ctx) >= maps:get(min_tokens, Data#data.policy, 0),
    case fire_save_if(Should, agent_prefix, Ctx, Req, Data) of
        fired ->
            Key = make_key(Ctx, Req, Data),
            Ns = erllama_cache_key:namespace(
                request_fp(Req, Data), Data#data.quant_type, Data#data.ctx_params_hash
            ),
            ok = erllama_cache_meta_srv:pin_row(Ns, Key),
            bump_cache_delta(Req, Ctx);
        not_fired ->
            Req
    end.

%% Continued-save: fire every continued_interval tokens since the
%% last save fired.
maybe_fire_continued_for_req(#req{media = Media} = Req, _Data) when Media =/= undefined ->
    %% Media requests bypass the cache entirely.
    Req;
maybe_fire_continued_for_req(#req{in_spec_round = true} = Req, _Data) ->
    Req;
maybe_fire_continued_for_req(Req, Data) ->
    LiveCount = length(Req#req.context_tokens),
    Should = erllama_cache_policy:should_continued_save(
        LiveCount, Req#req.last_save_at, Data#data.policy
    ),
    case Should of
        true ->
            Req0 = fire_save_for_tokens(continued, Req#req.context_tokens, Req, Data),
            Req0#req{last_save_at = LiveCount};
        false ->
            Req
    end.

%% =============================================================================
%% Finishing and failing requests
%%
%% The finish save, done or error messages to callers, freeing samplers,
%% releasing or pinning sequences, and admitting what was queued.
%% =============================================================================

%% Walk all #req with finishing=true; for each, fire its finish
%% save, build the reply / stream-done, free its sampler, free its
%% seq, push the seq_id back, and remove it from req_table.
finish_marked_reqs(Data, Actions) ->
    Reqs = maps:values(Data#data.req_table),
    Finishers = [R || R <- Reqs, R#req.finishing],
    lists:foldl(
        fun(R, {AccData, AccActions}) ->
            FinishReason =
                case R#req.cancel_pending of
                    true ->
                        cancelled;
                    false when R#req.matched_stop =/= undefined ->
                        stop;
                    false ->
                        case length(R#req.generated) >= R#req.response_target of
                            true -> length;
                            false -> stop
                        end
                end,
            finish_req(R, FinishReason, AccData, AccActions)
        end,
        {Data, Actions},
        Finishers
    ).

finish_req(Req, FinishReason, Data, Actions) ->
    FinishKey = finish_key_or_undefined(
        fire_finish_save_for_req(Req#req.context_tokens, Req, Data)
    ),
    Req1 =
        case FinishKey of
            undefined ->
                Req;
            _ ->
                %% Protect the just-written finish checkpoint from
                %% eviction as the most likely next-turn resume target
                %% (ds4 protected_sha; best-effort, latest-wins).
                erllama_cache_meta_srv:set_live_key(FinishKey),
                bump_cache_delta(Req, Req#req.context_tokens)
        end,
    Stats = build_stats_for_req(
        FinishReason, Req1#req.cancel_pending, FinishKey, Req1
    ),
    Action = finish_action(Req1, FinishReason, FinishKey, Stats, Data),
    %% Release the sampler. The seq_id's KV cells either return to
    %% the idle pool (one-shot request) or stay live for the next
    %% turn (sticky session); session_seq is updated to point at
    %% the post-finish context tokens so the next admission can
    %% prefix-match.
    _ = release_sampler(Req1, Data),
    Data1 = remove_req(Data, Req1#req.seq_id),
    Data2 = release_or_pin_seq(Req1, Data1),
    {Data2, Actions ++ Action}.

release_or_pin_seq(#req{session_id = undefined, seq_id = SeqId}, Data) ->
    _ = release_seq(SeqId, Data),
    Data#data{idle_seq_ids = [SeqId | Data#data.idle_seq_ids]};
release_or_pin_seq(
    #req{kv_untrimmed = true, session_id = SessionId, seq_id = SeqId} = Req, Data
) ->
    %% A later turn of a pinned session runs on the pinned seq: drop
    %% that pin with the seq, so no pin points at a released seq.
    SessionSeq =
        case maps:find(SessionId, Data#data.session_seq) of
            {ok, {SeqId, _, _}} -> maps:remove(SessionId, Data#data.session_seq);
            _ -> Data#data.session_seq
        end,
    release_or_pin_seq(Req#req{session_id = undefined}, Data#data{session_seq = SessionSeq});
release_or_pin_seq(
    #req{session_id = SessionId, seq_id = SeqId, context_tokens = Tokens} = _Req,
    Data
) ->
    %% Sticky: keep the seq's KV cells alive and update the session
    %% map. No call to release_seq/2.
    Data1 = drop_older_pin(SessionId, SeqId, Data),
    Data1#data{
        session_seq = (Data1#data.session_seq)#{
            SessionId => {SeqId, Tokens, erlang:monotonic_time()}
        }
    }.

%% Two turns of one session admitted before either pinned run on two
%% seqs. The one finishing last takes the pin; the other's seq returns
%% to the pool, unless it is in flight again (it pins when it ends).
drop_older_pin(SessionId, SeqId, Data) ->
    case maps:find(SessionId, Data#data.session_seq) of
        {ok, {Old, _, _}} when Old =/= SeqId ->
            case maps:is_key(Old, Data#data.req_table) of
                true ->
                    Data;
                false ->
                    _ = release_seq(Old, Data),
                    Data#data{idle_seq_ids = [Old | Data#data.idle_seq_ids]}
            end;
        _ ->
            Data
    end.

finish_action(#req{mode = standard, caller = From} = Req, FinishReason, FinishKey, Stats, Data) ->
    Reply0 = backend_call(Data, detokenize, [Req#req.generated]),
    Reply = trim_at_match(Reply0, Req#req.matched_stop),
    Result0 = #{
        reply => Reply,
        generated => Req#req.generated,
        context_tokens => Req#req.context_tokens,
        committed_tokens => length(Req#req.context_tokens),
        finish_key => FinishKey,
        cache_hit_kind => Req#req.cache_hit_kind,
        finish_reason => FinishReason,
        cache_delta => cache_delta_for(Req),
        stats => Stats
    },
    Result1 = maybe_add_stop_sequence(Result0, Req#req.matched_stop),
    Result2 = maybe_add_media(maybe_add_speculative(Result1, Req), Req),
    Result =
        case Req#req.logprobs_acc of
            [] -> Result2;
            Acc -> Result2#{logprobs => lists:reverse(Acc)}
        end,
    [{reply, From, {ok, Result}}];
finish_action(#req{mode = streaming, errored = E} = Req, _FinishReason, _FinishKey, Stats, _Data) ->
    case E of
        undefined ->
            flush_pending_text(Req),
            send_done_for_req(Req, Stats);
        _ ->
            %% Error was already surfaced; skip the done message so
            %% the caller doesn't observe both for the same request.
            ok
    end,
    [];
finish_action(
    #req{mode = prefill_only, caller = From} = Req, _FinishReason, FinishKey, _Stats, _Data
) ->
    Result = #{
        context_tokens => Req#req.context_tokens,
        committed_tokens => length(Req#req.context_tokens),
        finish_key => FinishKey,
        cache_hit_kind => Req#req.cache_hit_kind,
        cache_delta => cache_delta_for(Req)
    },
    [{reply, From, {ok, Result}}].

send_done_for_req(#req{request_ref = Ref, caller_pid = Pid}, Stats) when
    is_pid(Pid), is_reference(Ref)
->
    erllama_inflight:unregister(Ref),
    Pid ! {erllama, Ref, {done, Stats}},
    ok;
send_done_for_req(_Req, _Stats) ->
    ok.

%% Fail every in-flight request with the same bare reason (each caller
%% gets `{error, Reason}'). Used when a backend:step/2 call returns an
%% error that cannot be attributed to a single row (e.g. llama_decode
%% exception).
fail_all_requests(Data, Err) ->
    Reqs = maps:values(Data#data.req_table),
    lists:foreach(fun(R) -> fail_request(R, Data, Err) end, Reqs),
    ok.

%% Fail one in-flight request: notify a streaming caller, release its
%% sampler and seq.
fail_request(R, Data, Err) ->
    _ = notify_failure(R, Err),
    _ = release_sampler(R, Data),
    _ = release_seq(R#req.seq_id, Data),
    ok.

notify_failure(#req{mode = streaming, request_ref = Ref, caller_pid = Pid}, Err) when
    is_pid(Pid), is_reference(Ref)
->
    erllama_inflight:unregister(Ref),
    Pid ! {erllama, Ref, {error, Err}};
notify_failure(#req{caller = From}, Err) when From =/= undefined ->
    %% Sync caller (complete/3, prefill_only/3). Reply explicitly: on the
    %% {stop} path the call would also fail on termination, but on the
    %% recover-in-place path the gen_statem stays alive, so without this
    %% reply the caller would hang until its own timeout.
    _ = gen_statem:reply(From, {error, Err}),
    ok;
notify_failure(_R, _Err) ->
    ok.

release_sampler(#req{sampler_ref = SRef}, #data{backend = Mod}) ->
    case erlang:function_exported(Mod, sampler_free, 1) of
        true -> free_sampler_ref(Mod, SRef);
        false -> ok
    end.

free_sampler_ref(_Mod, undefined) ->
    ok;
free_sampler_ref(Mod, Ref) ->
    _ = Mod:sampler_free(Ref),
    ok.

release_seq(SeqId, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, seq_rm, 2) of
        true ->
            _ = Mod:seq_rm(S, SeqId),
            ok;
        false ->
            ok
    end.

%% Dispatch one queued admit if a seq_id became free. Repeats while
%% slots remain and pending is non-empty.
dispatch_pending_admits(Data, Actions) ->
    case {Data#data.idle_seq_ids, Data#data.pending} of
        {_, []} ->
            %% Nothing queued: never reclaim (don't evict a pin when no
            %% one is waiting on a seq).
            {Data, Actions};
        {[], _} ->
            %% Queued admits but no free seq. The active requests that
            %% just finished pinned their seqs (release_or_pin_seq/2), so
            %% the pool can be full of idle pins. Reclaim the LRU idle pin
            %% so the queued caller is served instead of parking forever.
            case reclaim_lru_idle_seq(Data) of
                {ok, Data1} -> dispatch_pending_admits(Data1, Actions);
                none -> {Data, Actions}
            end;
        {[SeqId | RestIds], [Head | RestPend]} ->
            Data1 = Data#data{
                idle_seq_ids = RestIds,
                pending = RestPend
            },
            %% Queued requests are always non-sticky: a sticky
            %% admission either took the session's pinned seq
            %% directly or was rejected with sticky_busy. Pass
            %% Mode = normal here.
            case start_request(Head, SeqId, normal, Data1) of
                {ok, Data2, MoreActions} ->
                    dispatch_pending_admits(Data2, Actions ++ MoreActions);
                {error, Reason, From} ->
                    Data2 = Data1#data{idle_seq_ids = [SeqId | RestIds]},
                    dispatch_pending_admits(
                        Data2,
                        Actions ++ [{reply, From, {error, Reason}}]
                    )
            end
    end.

enqueue(Item, Data) ->
    Data#data{pending = Data#data.pending ++ [Item]}.

%% =============================================================================
%% Request helpers
%%
%% Small lookups over a request: its phase, sampler config, stop sequences,
%% thinking options and the stats a finished request reports.
%% =============================================================================

finish_key_or_undefined({ok, Key}) -> Key;
finish_key_or_undefined(skipped) -> undefined.

%% Phase reported on the obs row while in `running`. Mirrors
%% dominant_phase/1 but renamed to keep the obs callsite explicit.
running_phase(Data) ->
    dominant_phase(Data).

%% Find a request in req_table whose request_ref matches. Used by
%% cancel/2. O(n) in the number of in-flight reqs (typically ≤
%% n_seq_max).
find_req_by_ref(Data, Ref) ->
    Found = lists:filter(
        fun(R) -> R#req.request_ref =:= Ref end,
        maps:values(Data#data.req_table)
    ),
    case Found of
        [R | _] -> {ok, R};
        [] -> not_found
    end.

%% Build the sampler-config subset from request opts. Only the keys
%% the sampler chain cares about; everything else (response_tokens,
%% parent_key) is dropped.
-define(SAMPLER_KEYS, [
    grammar,
    grammar_lazy,
    trigger_patterns,
    trigger_tokens,
    grammar_prefill,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    penalty_last_n,
    top_k,
    top_p,
    min_p,
    typical_p,
    top_n_sigma,
    xtc_probability,
    xtc_threshold,
    dynatemp_range,
    dynatemp_exponent,
    min_keep,
    dry_multiplier,
    dry_base,
    dry_allowed_length,
    dry_penalty_last_n,
    dry_sequence_breakers,
    mirostat,
    mirostat_tau,
    mirostat_eta,
    logit_bias,
    ignore_eos,
    infill,
    logprobs,
    temperature,
    seed
]).

sampler_cfg_from(Opts) ->
    maps:with(?SAMPLER_KEYS, Opts).

%% Build a per-request sampler chain via the new behaviour callback
%% (`backend:sampler_new/2`). Returns the ref + the cfg that was
%% sent to the backend; the caller stashes both on the #req. Falls
%% back to {ok, undefined, Cfg, Data} if the backend doesn't
%% implement sampler_new (legacy backends; they also won't implement
%% step/2 so the request will fail on first tick: only kept for
%% the error story).
sampler_for(Opts, Data = #data{backend = Mod, backend_state = S}) ->
    Cfg = sampler_cfg_from(Opts),
    case erlang:function_exported(Mod, sampler_new, 2) of
        true ->
            case Mod:sampler_new(S, Cfg) of
                {ok, Ref} -> {ok, Ref, Cfg, Data};
                {error, _} = E -> E
            end;
        false ->
            {ok, undefined, Cfg, Data}
    end.

%% Parse `stop_sequences` from an Opts/Params map. Non-binary or
%% empty-binary entries are dropped silently; an entirely missing or
%% empty list yields {[], undefined, 0} which disables the scanner.
stop_sequences_from(Opts) ->
    Raw = maps:get(stop_sequences, Opts, []),
    Stops = [S || S <- Raw, is_binary(S), S =/= <<>>],
    case Stops of
        [] ->
            {[], undefined, 0};
        _ ->
            Pat = binary:compile_pattern(Stops),
            Max = lists:max([byte_size(S) || S <- Stops]),
            {Stops, Pat, Max}
    end.

%% Caller's thinking opt-in. Anything other than the atom `enabled`
%% (including a missing key, `false`, or the atom `disabled`) keeps
%% the request out of the thinking pipeline.
thinking_from(Opts) ->
    case maps:get(thinking, Opts, disabled) of
        enabled -> enabled;
        _ -> disabled
    end.

%% Caller's thinking-phase budget. Non-positive integers and any
%% non-integer (including a missing key) yield `undefined`, which
%% means "no cap".
thinking_budget_from(Opts) ->
    case maps:get(thinking_budget_tokens, Opts, undefined) of
        N when is_integer(N), N > 0 -> N;
        _ -> undefined
    end.

%% Per-#req stats. Mirrors the v0.2 build_stats/4 but reads from the
%% request record instead of #data.
build_stats_for_req(FinishReason, Cancelled, FinishKey, Req) ->
    Now = erlang:monotonic_time(millisecond),
    PrefillStart = Req#req.prefill_started_at,
    GenStart = Req#req.generation_started_at,
    PrefillMs =
        case {PrefillStart, GenStart} of
            {undefined, _} -> 0;
            {_, undefined} -> max(0, Now - PrefillStart);
            _ -> max(0, GenStart - PrefillStart)
        end,
    GenMs =
        case GenStart of
            undefined -> 0;
            _ -> max(0, Now - GenStart)
        end,
    Stats0 = #{
        prompt_tokens => length(Req#req.prompt_tokens),
        completion_tokens => length(Req#req.generated),
        generated => Req#req.generated,
        prefill_ms => PrefillMs,
        generation_ms => GenMs,
        cache_hit_kind => Req#req.cache_hit_kind,
        finish_reason => FinishReason,
        cancelled => Cancelled,
        finish_key => FinishKey,
        committed_tokens => length(Req#req.context_tokens),
        cache_delta => cache_delta_for(Req)
    },
    Stats1 = maybe_add_speculative(Stats0, Req),
    Stats2 = maybe_add_media(Stats1, Req),
    maybe_add_stop_sequence(Stats2, Req#req.matched_stop).

maybe_add_speculative(Stats, #req{spec = undefined}) ->
    Stats;
maybe_add_speculative(Stats, #req{spec_drafted = D, spec_accepted = A, spec_rounds = N}) ->
    Stats#{speculative => #{drafted => D, accepted => A, rounds => N}}.

maybe_add_media(Stats, #req{media = undefined}) ->
    Stats;
maybe_add_media(Stats, #req{media = Media, media_n_tokens = NT, media_n_pos = NP}) ->
    Stats#{media => #{items => length(Media), n_tokens => NT, n_pos => NP}}.

%% Anthropic-style per-request cache breakdown. `read` counts tokens
%% served from the warm prefix at admission; `created` counts tokens
%% this request added to the cache beyond that prefix (largest save
%% contribution seen across cold / continued / finish / evict /
%% shutdown). Both default to 0 when no relevant cache activity
%% happened.
cache_delta_for(Req) ->
    #{
        read => Req#req.cache_hit_prefix_len,
        created => Req#req.cache_delta_created
    }.

%% Additive: include `stop_sequence` only when a stop string fired.
maybe_add_stop_sequence(Map, undefined) ->
    Map;
maybe_add_stop_sequence(Map, Match) when is_binary(Match) ->
    Map#{stop_sequence => Match}.

%% Standard-mode reply trim: cut the bulk-detokenized reply at the
%% first occurrence of the matched stop string. The bulk detokenize
%% can differ slightly from per-token concat for some tokenizers, so
%% we re-scan rather than reuse pending_text.
trim_at_match(Reply, undefined) ->
    Reply;
trim_at_match(Reply, Match) when is_binary(Reply), is_binary(Match) ->
    case binary:match(Reply, Match) of
        {Pos, _Len} -> binary:part(Reply, 0, Pos);
        nomatch -> Reply
    end.

%% Flush any text held back in pending_text as one final
%% `{erllama, _, {token, _}}` message. Only relevant for streaming
%% requests with stop_sequences active and no match: the trailing
%% (max_stop_len - 1) bytes were withheld in case they were the
%% prefix of a future match; at the terminal step they are safe to
%% emit. When matched_stop is set, pending_text is already cleared
%% so this is a no-op.
flush_pending_text(#req{
    mode = streaming,
    caller_pid = Pid,
    request_ref = Ref,
    pending_text = Tail
}) when
    is_pid(Pid), is_reference(Ref), is_binary(Tail), Tail =/= <<>>
->
    Pid ! {erllama, Ref, {token, Tail}},
    ok;
flush_pending_text(_Req) ->
    ok.

%% =============================================================================
%% Internal: cache integration
%% =============================================================================

%% Multi-seq variant: takes the #req that's being admitted so the
%% fingerprint and kv_unpack/seq_rm calls target the correct seq.
%%
%% The cache is content-addressed by the rendered prompt BYTES
%% (ds4-style): we detokenise once here and reuse the bytes for the
%% exact-key probe and the byte-prefix scan. The exact-byte hit and
%% the parent-key session path are optimisations; ANY of their
%% failures falls through to the byte-prefix scan, and only a
%% byte-prefix miss returns cold.
lookup_or_resume(PromptTokens, ParentKey, Req, Data) ->
    PromptBytes = cache_text(Data, PromptTokens),
    Key = make_key_bytes(PromptBytes, Req, Data),
    case pin_and_load(Key, Req#req.seq_id, Data) of
        {ok, ContextTokens} ->
            erllama_cache_counters:incr(?C_HITS_EXACT),
            {warm, ContextTokens, [], exact};
        miss when ParentKey =/= undefined ->
            try_session_resume(PromptTokens, PromptBytes, ParentKey, Req, Data);
        miss ->
            try_longest_prefix(PromptTokens, PromptBytes, Req, Data)
    end.

%% Content-addressed byte-prefix lookup: find the longest stored
%% rendered-byte prefix of PromptBytes and resume from it. Falls
%% through to cold only when nothing matches.
try_longest_prefix(PromptTokens, PromptBytes, Req, Data) ->
    KeyMeta = #{
        fingerprint => request_fp(Req, Data),
        quant_type => Data#data.quant_type,
        ctx_params_hash => Data#data.ctx_params_hash
    },
    case erllama_cache_meta_srv:lookup_longest_text_prefix(KeyMeta, PromptBytes) of
        {ok, MatchBytes, Row} ->
            resume_at_prefix(
                element(?POS_KEY, Row), MatchBytes, PromptTokens, PromptBytes, Req, Data
            );
        miss ->
            erllama_cache_counters:incr(?C_MISSES),
            cold
    end.

%% Pin + load the matched row's exact tokens + KV, then build the
%% suffix the checkpoint did not cover. The SHA-256 byte key is the
%% whole verification (no token-prefix check): the matched row's
%% stored bytes ARE the leading MatchBytes of PromptBytes.
resume_at_prefix(Key, MatchBytes, PromptTokens, PromptBytes, Req, Data) ->
    case pin_and_load(Key, Req#req.seq_id, Data) of
        {ok, CheckpointTokens} ->
            erllama_cache_counters:incr(?C_HITS_LONGEST_PREFIX),
            maybe_repin_prefix(Key, MatchBytes, Req, Data),
            Suffix = resume_suffix(PromptTokens, PromptBytes, MatchBytes, Data),
            {warm, CheckpointTokens, Suffix, partial};
        miss ->
            erllama_cache_counters:incr(?C_MISSES),
            cold
    end.

%% Re-pin the resumed row when the warm match lands exactly on the
%% server's verified static-prefix boundary. Byte compare (not token
%% count) for robustness against retokenisation: derive the head byte
%% length from the threaded token offset N and the live prompt tokens,
%% and compare to the lookup's MatchBytes. Covers the case where the
%% agent_prefix row was adopted from disk on restart and the next turn
%% warm-hits it before any save would re-pin it. No verified boundary
%% (`prefix_checkpoint_len = undefined`) is a no-op.
maybe_repin_prefix(Key, MatchBytes, Req, Data) ->
    case Req#req.prefix_checkpoint_len of
        N when is_integer(N), N > 0 ->
            HeadBytes = cache_text(Data, lists:sublist(Req#req.prompt_tokens, N)),
            case byte_size(HeadBytes) =:= MatchBytes of
                true ->
                    Ns = erllama_cache_key:namespace(
                        request_fp(Req, Data), Data#data.quant_type, Data#data.ctx_params_hash
                    ),
                    ok = erllama_cache_meta_srv:pin_row(Ns, Key);
                false ->
                    ok
            end;
        _ ->
            ok
    end.

%% Tokens for the part of the prompt a checkpoint of MatchBytes length
%% did not cover. When the byte boundary lands exactly on a token
%% boundary of the caller's PromptTokens (the common case: identical
%% or cleanly-extended prompt), reuse the ORIGINAL suffix tokens so
%% warm resume stays token-exact and a re-sent prompt reproduces its
%% reply. Only a genuine retokenisation - the checkpoint's bytes
%% ending mid-token - falls back to tokenising the byte remainder
%% (`CheckpointTokens ++ tokenize(byte_suffix)`, byte-identical, ds4's
%% contract).
resume_suffix(PromptTokens, PromptBytes, MatchBytes, Data) ->
    case byte_size(PromptBytes) - MatchBytes of
        0 ->
            [];
        SuffixLen ->
            case split_tokens_at_byte(PromptTokens, MatchBytes, Data) of
                {aligned, SuffixTokens} ->
                    SuffixTokens;
                misaligned ->
                    SuffixBytes = binary:part(PromptBytes, MatchBytes, SuffixLen),
                    backend_call(Data, tokenize, [SuffixBytes])
            end
    end.

%% Find K such that detokenising the first K of Tokens yields exactly
%% TargetBytes bytes, and return `{aligned, drop-first-K}`. Returns
%% `misaligned` when TargetBytes falls inside a token. The prefix byte
%% length is non-decreasing in K, so a binary search converges in
%% O(log N) detokenise probes (once per warm admission, off the
%% per-token decode path).
split_tokens_at_byte(Tokens, TargetBytes, Data) ->
    split_tokens_at_byte(Tokens, TargetBytes, Data, 0, length(Tokens)).

split_tokens_at_byte(Tokens, TargetBytes, Data, Lo, Hi) when Lo =< Hi ->
    Mid = (Lo + Hi) div 2,
    case prefix_byte_size(Tokens, Mid, Data) of
        TargetBytes ->
            {aligned, lists:nthtail(Mid, Tokens)};
        Bytes when Bytes < TargetBytes ->
            split_tokens_at_byte(Tokens, TargetBytes, Data, Mid + 1, Hi);
        _ ->
            split_tokens_at_byte(Tokens, TargetBytes, Data, Lo, Mid - 1)
    end;
split_tokens_at_byte(_Tokens, _TargetBytes, _Data, _Lo, _Hi) ->
    misaligned.

prefix_byte_size(_Tokens, 0, _Data) ->
    0;
prefix_byte_size(Tokens, K, Data) ->
    byte_size(cache_text(Data, lists:sublist(Tokens, K))).

%% Session fast path: the previous turn threaded its finish key as
%% ParentKey. If that checkpoint is cached and its rendered bytes are
%% a byte-prefix of this turn's bytes, resume from it directly.
%% Otherwise fall through to the general byte-prefix scan (NOT cold) -
%% retokenisation across turns means a token-level check would
%% needlessly miss.
try_session_resume(PromptTokens, PromptBytes, ParentKey, Req, Data) ->
    Wait = maps:get(session_resume_wait_ms, Data#data.policy, 500),
    %% First wait for the row to publish (the previous turn's
    %% finish-save may still be in flight), then pin via checkout.
    case erllama_cache_meta_srv:lookup_exact_or_wait(ParentKey, Wait) of
        {ok, _Row} ->
            case pin_and_load(ParentKey, Req#req.seq_id, Data) of
                {ok, ParentTokens} ->
                    resume_session_or_fallthrough(
                        PromptTokens, PromptBytes, ParentTokens, Req, Data
                    );
                miss ->
                    try_longest_prefix(PromptTokens, PromptBytes, Req, Data)
            end;
        miss ->
            try_longest_prefix(PromptTokens, PromptBytes, Req, Data)
    end.

resume_session_or_fallthrough(PromptTokens, PromptBytes, ParentTokens, Req, Data) ->
    ParentBytes = cache_text(Data, ParentTokens),
    PLen = byte_size(ParentBytes),
    case PromptBytes of
        <<ParentBytes:PLen/binary, _/binary>> ->
            erllama_cache_counters:incr(?C_HITS_RESUME),
            Suffix = resume_suffix(PromptTokens, PromptBytes, PLen, Data),
            {warm, ParentTokens, Suffix, partial};
        _ ->
            try_longest_prefix(PromptTokens, PromptBytes, Req, Data)
    end.

%% checkout the row, load + unpack the payload under the pin (into
%% the request's seq_id), then checkin. Returns the row's stored
%% token list on success, or `miss` if the row was evicted between
%% the prior lookup and our checkout or its payload failed to
%% restore. A row that failed to restore is dropped once checked in:
%% left in place it would keep failing, and the save that follows
%% would be refused as `already_present`.
pin_and_load(Key, SeqId, Data) ->
    T0 = erlang:monotonic_time(nanosecond),
    Result =
        case erllama_cache_meta_srv:checkout(Key, self()) of
            {ok, HolderRef, Tier, Loc, _Header, TokensBin} ->
                Loaded =
                    try
                        case load_payload(Tier, Loc, Key, Data) of
                            <<>> -> miss;
                            Bin -> unpack_row(Bin, TokensBin, SeqId, Data)
                        end
                    after
                        ok = erllama_cache_meta_srv:checkin(HolderRef)
                    end,
                case Loaded of
                    restore_failed ->
                        _ = erllama_cache_meta_srv:invalidate(Key),
                        miss;
                    _ ->
                        Loaded
                end;
            {error, busy} ->
                miss;
            miss ->
                miss
        end,
    Elapsed = erlang:monotonic_time(nanosecond) - T0,
    erllama_cache_counters:add(?C_LOAD_TOTAL_NS, max(Elapsed, 0)),
    Result.

%% Restore a loaded payload into the seq. A failed restore can leave
%% partial cells behind; drop the seq and report `restore_failed` so
%% pin_and_load/3 drops the row and admission falls through (prefix
%% scan, then cold).
unpack_row(Bin, TokensBin, SeqId, Data) ->
    case backend_kv_unpack(Bin, SeqId, Data) of
        ok ->
            Tokens =
                case TokensBin of
                    undefined -> [];
                    _ -> erllama_cache_key:decode_tokens(TokensBin)
                end,
            {ok, Tokens};
        {error, _} ->
            erllama_cache_counters:incr(?C_RESTORE_FAILED),
            ok = backend_seq_clear(SeqId, Data),
            restore_failed
    end.

load_payload(ram, _Loc, Key, _Data) ->
    case erllama_cache_ram:load(Key) of
        {ok, B} -> B;
        miss -> <<>>
    end;
load_payload(_Tier, _Loc, Key, Data) ->
    case erllama_cache_disk_srv:load(Data#data.tier_srv, Key) of
        {ok, _Info, Payload} -> Payload;
        _ -> <<>>
    end.

%% Generic per-tokens save. Used for cold and continued saves; finish
%% save goes through fire_finish_save_for_req. Returns the updated
%% Req with cache_delta_created bumped when the save actually fired.
fire_save_for_tokens(Reason, Tokens, Req, Data) ->
    Should =
        case Reason of
            cold ->
                Min = maps:get(min_tokens, Data#data.policy),
                length(Tokens) >= Min;
            _ ->
                true
        end,
    case fire_save_if(Should, Reason, Tokens, Req, Data) of
        fired -> bump_cache_delta(Req, Tokens);
        not_fired -> Req
    end.

%% Returns `{ok, Key}` if a finish save fired. Returns `skipped` if
%% the policy suppressed it (live token count below `min_tokens`).
fire_finish_save_for_req(_LiveTokens, #req{pending_first = {_, _}}, _Data) ->
    skipped;
fire_finish_save_for_req(_LiveTokens, #req{kv_untrimmed = true}, _Data) ->
    skipped;
fire_finish_save_for_req(_LiveTokens, #req{media = Media}, _Data) when Media =/= undefined ->
    %% Media requests bypass the cache entirely.
    skipped;
fire_finish_save_for_req(LiveTokens, Req, Data) ->
    Should = erllama_cache_policy:should_finish_save(
        length(LiveTokens), Data#data.policy
    ),
    case fire_save_if(Should, finish, LiveTokens, Req, Data) of
        fired -> {ok, make_key(LiveTokens, Req, Data)};
        not_fired -> skipped
    end.

fire_save_if(false, _Reason, _Tokens, _Req, _Data) ->
    not_fired;
fire_save_if(true, Reason, Tokens, Req, Data) ->
    BuildMeta = build_meta_for(Reason, Tokens, Req, Data),
    T0 = erlang:monotonic_time(nanosecond),
    Payload = backend_kv_pack(Tokens, Req#req.seq_id, Data),
    Elapsed = erlang:monotonic_time(nanosecond) - T0,
    erllama_cache_counters:add(?C_PACK_TOTAL_NS, max(Elapsed, 0)),
    publish_packed(Payload, BuildMeta, Data).

%% A pack that failed (`{error, _}', e.g. a split model's checkpoint
%% missing a rank's share) publishes nothing.
publish_packed(Payload, _BuildMeta, _Data) when not is_binary(Payload) ->
    erllama_cache_counters:incr(?C_SAVES_DROPPED),
    not_fired;
publish_packed(Payload, BuildMeta, Data) ->
    case
        erllama_cache_writer:save(
            Data#data.tier_srv, Data#data.tier, BuildMeta, Payload, 0
        )
    of
        {ok, _} ->
            fired;
        {error, already_present} ->
            %% A prior save (typically this request's cold save) or
            %% a concurrent writer already published the key. The
            %% data is in cache, so credit this request for it.
            fired;
        {error, _SaveErr} ->
            erllama_cache_counters:incr(?C_SAVES_DROPPED),
            not_fired
    end.

%% Bump the largest save contribution above the warm prefix. Each
%% call site passes the tokens it just persisted; the
%% `cache_delta_created` field tracks the max so a continued save
%% followed by a finish save doesn't double-count.
bump_cache_delta(Req, Tokens) ->
    Contribution = max(length(Tokens) - Req#req.cache_hit_prefix_len, 0),
    Req#req{
        cache_delta_created = max(Req#req.cache_delta_created, Contribution)
    }.

%% Evict and shutdown saves: walk every in-flight req and fire one
%% save per req that has non-empty context_tokens.
fire_save_for_reason(_Reason, Data) when map_size(Data#data.req_table) =:= 0 ->
    Data;
fire_save_for_reason(Reason, Data) ->
    NewTable = maps:map(
        fun(_SeqId, Req) ->
            case Req#req.context_tokens of
                [] ->
                    Req;
                Tokens ->
                    Req0 =
                        case fire_save_if(true, Reason, Tokens, Req, Data) of
                            fired -> bump_cache_delta(Req, Tokens);
                            not_fired -> Req
                        end,
                    Req0#req{last_save_at = length(Tokens)}
            end
        end,
        Data#data.req_table
    ),
    Data#data{req_table = NewTable}.

build_meta_for(SaveReason, Tokens, Req, Data) ->
    #{
        save_reason => SaveReason,
        quant_bits => Data#data.quant_bits,
        fingerprint => request_fp(Req, Data),
        fingerprint_mode => Data#data.fingerprint_mode,
        quant_type => Data#data.quant_type,
        ctx_params_hash => Data#data.ctx_params_hash,
        tokens => Tokens,
        context_size => Data#data.context_size,
        %% The rendered prompt bytes are the cache-key source (v2) and
        %% are stored in the KVC prompt section. The token list stays
        %% in the TLV for KV resume.
        prompt_text => cache_text(Data, Tokens)
    }.

%% Cache key over the rendered prompt BYTES. The token list is
%% detokenised first so the same logical prompt still hits when it
%% retokenises across turns.
make_key(Tokens, Req, Data) ->
    make_key_bytes(cache_text(Data, Tokens), Req, Data).

cache_text(#data{backend = erllama_model_mlx, backend_state = State}, Tokens) ->
    erllama_model_mlx:detokenize(State, Tokens, #{unparse_special => true});
cache_text(Data, Tokens) ->
    backend_call(Data, detokenize, [Tokens]).

make_key_bytes(Bytes, Req, Data) ->
    erllama_cache_key:make(#{
        fingerprint => request_fp(Req, Data),
        quant_type => Data#data.quant_type,
        ctx_params_hash => Data#data.ctx_params_hash,
        text => Bytes
    }).

%% Fingerprint to use for cache identity. Returns the per-request
%% snapshot if captured at admission; otherwise the current
%% effective fingerprint.
request_fp(#req{request_fp = undefined}, #data{effective_fp = FP}) -> FP;
request_fp(#req{request_fp = FP}, _Data) -> FP.

%% Per-seq kv_pack: prefer the seq-aware arity if the backend
%% implements it, otherwise fall back to the 2-arity (which is
%% seq_id=0 implicitly).
backend_kv_pack(Tokens, SeqId, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, kv_pack, 3) of
        true -> Mod:kv_pack(S, Tokens, SeqId);
        false -> Mod:kv_pack(S, Tokens)
    end.

%% Per-seq kv_unpack: prefer the seq-aware arity.
backend_kv_unpack(Bin, SeqId, #data{backend = Mod, backend_state = S}) ->
    case erlang:function_exported(Mod, kv_unpack, 3) of
        true -> Mod:kv_unpack(S, Bin, SeqId);
        false -> Mod:kv_unpack(S, Bin)
    end.

%% =============================================================================
%% Internal: backend dispatch
%% =============================================================================

backend_call(#data{backend = Mod, backend_state = S}, Fn, Args) ->
    apply(Mod, Fn, [S | Args]).

%% Tokenize via the backend's optional 3-arity callback (forwards
%% caller-supplied options like `parse_special'). Falls back to the
%% 2-arity callback when the backend hasn't been updated.
backend_tokenize_with_opts(Mod, S, Text, Opts) ->
    case erlang:function_exported(Mod, tokenize, 3) of
        true -> Mod:tokenize(S, Text, Opts);
        false -> Mod:tokenize(S, Text)
    end.

%% Detokenize via the backend's optional 3-arity callback (special
%% token rendering options). Backends without it fall back to the
%% plain arity-2 form, ignoring the options.
backend_detokenize_with_opts(Mod, S, Tokens, Opts) ->
    case erlang:function_exported(Mod, detokenize, 3) of
        true -> Mod:detokenize(S, Tokens, Opts);
        false -> Mod:detokenize(S, Tokens)
    end.

%% Bound for the synchronous evict / shutdown saves; app env
%% `evict_save_timeout_ms' (default 30 s).
save_timeout() ->
    application:get_env(erllama, evict_save_timeout_ms, 30000).

%% Resolve a model() reference to a Pid that gen_statem:call/2,3
%% accepts. Binary IDs go through the registry; pids pass through.
%% Crashes with `{noproc, {erllama_model, not_found, ModelId}}` if
%% the model is not registered, so callers do not have to special-
%% case that path - they get a useful error tag rather than a bare
%% `noproc`.
via(Pid) when is_pid(Pid) ->
    Pid;
via(ModelId) when is_binary(ModelId) ->
    case erllama_registry:whereis_name(ModelId) of
        Pid when is_pid(Pid) -> Pid;
        undefined -> exit({noproc, {?MODULE, not_found, ModelId}})
    end.

%% prime_logits/3 is gone: the warm-restore primer is now part of
%% the per-#req flow. On an exact hit setup_warm/5 drops the last KV
%% cell via warm_restore_primer/3 and the #req.prefill_cursor carries
%% `[Last]` so the next step_tick re-prefills the primer token; a
%% partial hit prefills the suffix directly at position N.
