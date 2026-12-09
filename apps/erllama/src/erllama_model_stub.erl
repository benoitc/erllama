%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_model_stub).
-moduledoc """
Deterministic test backend: no NIF, no GGUF, no hardware.

Load it with `backend => erllama_model_stub` to exercise your own code
against the full erllama API (completion, streaming, sessions, cache
tiers) in unit tests:

```erlang
{ok, M} = erllama:load_model(#{backend => erllama_model_stub}),
{ok, #{reply := Reply}} = erllama:complete(M, <<"hello world">>, #{response_tokens => 4}).
```

By default, tokenisation hashes whitespace-delimited words (`erlang:phash2/1`),
generation derives the next token from the context hash, so the same
prompt always yields the same tokens; `kv_pack`/`kv_unpack` serialise
the token list, so cache saves and restores work end to end. Chat
templates, embeddings-as-vectors and adapters behave as on a model
without those features (`{error, not_supported}` /
`{error, chat_not_supported}`).

Load-config keys specific to this backend: `step_delay_ms` (hold each
decode step that long, to make queueing observable), `stub_reply` (emit a fixed
UTF-8 reply, one character per token), `chat_template` (a standalone Jinja
template for the native chat parser), `thinking_capable`
(emit thinking events), and the failure knobs `fail_seq_rm_last` /
`fail_kv_unpack` (emulate a recurrent-model backend whose partial
KV removals / state restores fail, driving the engine's cold-fallback
paths).
""".
-behaviour(erllama_model_backend).

-export([
    init/1,
    terminate/1,
    shared_state/1,
    tokenize/2,
    detokenize/2,
    detokenize/3,
    prefill/2,
    decode_one/2,
    kv_pack/2,
    kv_pack/3,
    kv_unpack/2,
    kv_unpack/3,
    seq_rm/2,
    seq_cp/3,
    seq_cp_calls/0,
    reset_seq_cp_calls/0,
    step/2,
    sampler_new/2,
    sampler_free/1,
    apply_chat_template/2,
    chat_templates/1,
    embed/2,
    set_grammar/2,
    configure_sampler/2,
    clear_sampler/1,
    load_adapter/2,
    unload_adapter/2,
    apply_adapters/2,
    thinking_signature/3,
    reset_context/1,
    abort_handle/1,
    %% Test helpers: read back what the most recent configure_sampler
    %% / clear_sampler / apply_adapters call saw.
    last_sampler_cfg/1,
    cleared/1,
    applied_adapters/1,
    %% Test helper: force the next step/2 to return {error, Reason},
    %% simulating a wedged/aborted decode so recovery can be tested
    %% without a real backend.
    wedge_next_step/1,
    %% Test helper: the same, for the next speculative step only.
    wedge_next_spec_step/1,
    %% Test helpers: hold every step/2 call until released, so a test
    %% can keep a request (and a cancel of it) from finishing.
    hold_steps/0,
    release_steps/0,
    %% Test helpers: read / clear the list of cfgs passed to
    %% sampler_new/2 since the last reset.
    sampler_new_cfgs/0,
    reset_sampler_new_cfgs/0,
    %% Optional backend callback exercised by warm_restore_primer/3
    %% (range KV trim). Instrumented so tests can assert it was called.
    seq_rm_last/3,
    seq_rm_last_calls/0,
    reset_seq_rm_last_calls/0,
    %% Ngram-speculation callbacks. Deterministic: the stub's next
    %% token per (SeqId, Sampler) is constant and equals the last
    %% committed token, so `spec_draft => perfect' drafts always
    %% verify and `wrong' drafts always miss.
    extra_metadata/1,
    spec_supported/1,
    spec_new/2,
    spec_begin/4,
    spec_draft/5,
    spec_accept/4,
    spec_free/2,
    spec_step/4,
    spec_accept_calls/0,
    reset_spec_accept_calls/0,
    %% MTP (`speculative => #{type => mtp}'): the lone round goes
    %% through spec_step/4, the batched one through mtp_step_batch/4.
    %% Test helpers: refuse a sequence in batched rounds, and read back
    %% the rounds run since the last reset.
    mtp_step_batch/4,
    refuse_mtp_seq/2,
    mtp_calls/0,
    reset_mtp_calls/0,
    %% Multimodal: enabled with the `media_caps' load knob; prefill
    %% is deterministic (media_n_pos positions per item).
    media_caps/1,
    media_prefill/4
]).

%% Stub state.
%%
%% `sampler` is the currently-installed chain config (matches the real
%% backend's behaviour: it gets reset to #{} on clear_sampler/1).
%% `last_sampler` is the cfg the most recent configure_sampler/2 saw,
%% preserved across clear_sampler/1 so end-of-request cleanup doesn't
%% wipe out the value tests want to read.
-record(stub, {
    templates :: erllama_chat:templates_ref() | undefined,
    reply :: tuple() | undefined,
    sampler = #{} :: map(),
    last_sampler = #{} :: map(),
    cleared = false :: boolean(),
    %% Most recently applied adapter set, as the {Ref, Scale} list the
    %% model layer passed to apply_adapters/2. Tests read this back to
    %% assert the snapshot rules.
    applied = [] :: [{reference(), float()}],
    %% Opt-in: when true, the first two decode ops per sampler emit
    %% `{thinking_token, _}`, the next emits `thinking_end`. Per-sampler
    %% phase is tracked via the process dictionary because step/2 takes
    %% no mutable state argument.
    thinking_capable = false :: boolean(),
    %% Opt-in: hold each `step/2' call for N ms via timer:sleep/1
    %% before returning results. Lets server-side concurrency tests
    %% deterministically keep a holder request in-flight while other
    %% requests race for the queue (e.g. chat_busy_returns_429).
    %% Default 0 disables the hold, so the cache / integration tests
    %% that use the stub pay no `timer:sleep(0)' syscall in their hot
    %% path.
    step_delay_ms = 0 :: non_neg_integer(),
    %% Opt-in failure knobs emulating a recurrent / hybrid backend:
    %% `fail_seq_rm_last' makes seq_rm_last/3 return an error (a
    %% partial seq_rm the memory refused), `fail_kv_unpack' makes
    %% kv_unpack/2,3 return an error (a failed state restore), and
    %% `fail_seq_cp' makes seq_cp/3 fail (a fork the memory silently
    %% dropped). Each lets tests drive an engine fallback path.
    fail_seq_rm_last = false :: boolean(),
    fail_kv_unpack = false :: boolean(),
    fail_seq_cp = false :: boolean(),
    %% Speculation knobs: `spec_draft' picks what spec_draft/5
    %% returns (perfect drafts that verify fully, wrong drafts that
    %% miss on the first token, or none), `spec_draft_len' its
    %% length.
    draft_variant = none :: none | dspark,
    spec_draft = perfect :: perfect | wrong | none,
    spec_draft_len = 4 :: pos_integer(),
    %% Multimodal knobs: `media_caps' enables the media callbacks
    %% (#{vision, audio}); `media_n_pos' is the deterministic KV
    %% position count per media item; `fail_media_prefill' makes
    %% media_prefill fail (error-path testing).
    media_caps = undefined :: map() | undefined,
    media_n_pos = 4 :: pos_integer(),
    fail_media_prefill = false :: boolean()
}).

init(Config) ->
    maybe
        {ok, Templates} ?= init_templates(Config),
        {ok, Reply} ?= init_reply(Config),
        {ok, #stub{
            templates = Templates,
            reply = Reply,
            thinking_capable = bool_opt(thinking_capable, Config),
            step_delay_ms = step_delay_opt(step_delay_ms, Config),
            fail_seq_rm_last = bool_opt(fail_seq_rm_last, Config),
            fail_kv_unpack = bool_opt(fail_kv_unpack, Config),
            fail_seq_cp = bool_opt(fail_seq_cp, Config),
            draft_variant = maps:get(stub_draft_variant, Config, none),
            spec_draft = spec_draft_opt(Config),
            spec_draft_len = positive_opt(spec_draft_len, Config),
            media_caps = media_caps_opt(Config),
            media_n_pos = positive_opt(media_n_pos, Config),
            fail_media_prefill = bool_opt(fail_media_prefill, Config)
        }}
    end.

init_templates(#{chat_template := Source}) ->
    erllama_nif:chat_templates_init({<<>>, <<>>}, Source);
init_templates(_) ->
    {ok, undefined}.

init_reply(#{stub_reply := Reply}) ->
    case unicode:characters_to_list(Reply) of
        [_ | _] = Chars -> {ok, list_to_tuple(Chars)};
        _ -> {error, {invalid_config, stub_reply, Reply}}
    end;
init_reply(_) ->
    {ok, undefined}.

chat_templates(#stub{templates = undefined}) -> {error, chat_not_supported};
chat_templates(#stub{templates = T}) -> {ok, T}.

media_caps_opt(#{media_caps := Caps}) when is_map(Caps) -> Caps;
media_caps_opt(_) -> undefined.

positive_opt(Key, Config) ->
    case maps:get(Key, Config, 4) of
        N when is_integer(N), N > 0 -> N;
        _ -> 4
    end.

spec_draft_opt(Config) ->
    case maps:get(spec_draft, Config, perfect) of
        wrong -> wrong;
        none -> none;
        _ -> perfect
    end.

bool_opt(Key, Config) ->
    case Config of
        #{Key := true} -> true;
        _ -> false
    end.

step_delay_opt(Key, Config) ->
    case maps:get(Key, Config, 0) of
        N when is_integer(N), N >= 0 -> N;
        _ -> 0
    end.

terminate(_S) ->
    ok.

%% The stub's tokeniser is a pure function of the text.
shared_state(S) -> S.

tokenize(#stub{reply = R}, Text) when is_tuple(R) ->
    unicode:characters_to_list(Text);
tokenize(_S, Text) when is_binary(Text) ->
    [
        erlang:phash2(W) rem (1 bsl 32)
     || W <- binary:split(Text, <<" ">>, [global, trim_all]),
        W =/= <<>>
    ].

detokenize(#stub{reply = R}, Tokens) when is_tuple(R) ->
    unicode:characters_to_binary(Tokens);
detokenize(_S, Tokens) ->
    list_to_binary(
        lists:join(<<" ">>, [integer_to_binary(T) || T <- Tokens])
    ).

%% The stub vocabulary has no special tokens; the options are
%% accepted and ignored so the arity-3 dispatch path is exercised.
detokenize(S, Tokens, _Opts) ->
    detokenize(S, Tokens).

prefill(_S, _Tokens) ->
    ok.

decode_one(_S, ContextTokens) ->
    Token = erlang:phash2({decode, ContextTokens}) rem (1 bsl 32),
    {ok, Token}.

kv_pack(_S, Tokens) ->
    erllama_cache_key:encode_tokens(Tokens).

kv_pack(_S, Tokens, _SeqId) ->
    erllama_cache_key:encode_tokens(Tokens).

kv_unpack(#stub{fail_kv_unpack = true}, _Bin) ->
    {error, unpack_failed};
kv_unpack(_S, _Bin) ->
    ok.

kv_unpack(#stub{fail_kv_unpack = true}, _Bin, _SeqId) ->
    {error, unpack_failed};
kv_unpack(_S, _Bin, _SeqId) ->
    ok.

%% Drops the per-seq phase counter when the request scheduler releases a
%% seq's KV. Without this, a subsequent admission to the same
%% seq_id would inherit the prior request's state.
seq_rm(_S, SeqId) ->
    erlang:erase({stub_phase, SeqId}),
    ok.

%% Optional callback: session fork. The stub's only per-seq state is
%% the phase counter; copy it and record the call so tests can assert
%% the fork ran. `fail_seq_cp' emulates a memory that silently
%% dropped the copy.
seq_cp(S, SrcSeq, DstSeq) ->
    Prev = persistent_term:get({?MODULE, seq_cp_calls}, []),
    persistent_term:put({?MODULE, seq_cp_calls}, [{SrcSeq, DstSeq} | Prev]),
    case S of
        #stub{fail_seq_cp = true} ->
            {error, seq_cp_failed};
        _ ->
            case erlang:get({stub_phase, SrcSeq}) of
                undefined -> erlang:erase({stub_phase, DstSeq});
                Phase -> erlang:put({stub_phase, DstSeq}, Phase)
            end,
            ok
    end.

seq_cp_calls() ->
    lists:reverse(persistent_term:get({?MODULE, seq_cp_calls}, [])).

reset_seq_cp_calls() ->
    _ = persistent_term:erase({?MODULE, seq_cp_calls}),
    ok.

%% Optional callback: the engine calls this to trim a seq's KV to a
%% prefix (warm-restore primer, sticky-partial tail trim). The stub
%% holds no real KV, so it just records the call so tests can assert
%% the range-trim ran with the expected N; with `fail_seq_rm_last' it
%% then reports the failure a recurrent memory would.
seq_rm_last(S, SeqId, N) ->
    Prev = persistent_term:get({?MODULE, seq_rm_last_calls}, []),
    persistent_term:put({?MODULE, seq_rm_last_calls}, [{SeqId, N} | Prev]),
    case S of
        #stub{fail_seq_rm_last = true} -> {error, seq_rm_failed};
        _ -> ok
    end.

seq_rm_last_calls() ->
    lists:reverse(persistent_term:get({?MODULE, seq_rm_last_calls}, [])).

reset_seq_rm_last_calls() ->
    _ = persistent_term:erase({?MODULE, seq_rm_last_calls}),
    ok.

%% Per-tick batched step. Prefill rows just acknowledge. Decode rows
%% derive a deterministic next token from
%% `{decode_step_stub, SeqId, Sampler}` so two concurrent seqs with
%% different prompts produce different streams and the same seq fed
%% the same sampler keeps producing the same token (matching the
%% prior single-seq stub semantics for cache-integration tests).
step(S, Ops) ->
    step_delay(S),
    ok = wait_while_held(),
    case take_wedge() of
        undefined ->
            {ok, [stub_step_op(Op, S) || Op <- Ops]};
        Reason ->
            {error, Reason}
    end.

step_delay(#stub{step_delay_ms = D}) when D > 0 -> timer:sleep(D);
step_delay(_) -> ok.

%% Test knob: a one-shot wedge armed by wedge_next_spec_step/1 fails
%% the next speculative step; one armed by wedge_next_step/1 fails the
%% next step of either kind.
take_spec_wedge() ->
    case persistent_term:get({?MODULE, spec_wedge}, undefined) of
        undefined ->
            take_wedge();
        Reason ->
            persistent_term:erase({?MODULE, spec_wedge}),
            Reason
    end.

%% Test knob: consume a one-shot wedge armed by wedge_next_step/1
%% (shared by step/2 and spec_step/4).
take_wedge() ->
    case persistent_term:get({?MODULE, wedge}, undefined) of
        undefined ->
            undefined;
        Reason ->
            persistent_term:erase({?MODULE, wedge}),
            Reason
    end.

stub_step_op({SeqId, {prefill, _Tokens, _Sampler}}, #stub{thinking_capable = true}) ->
    {SeqId, prefilled};
stub_step_op({SeqId, {prefill, _Tokens, Sampler}}, State) ->
    stub_step_op({SeqId, {decode, Sampler}}, State);
stub_step_op({SeqId, {prefill, _Tokens}}, _S) ->
    {SeqId, prefilled};
stub_step_op({SeqId, {decode, Cursor}}, #stub{reply = R}) when is_tuple(R) ->
    I = atomics:add_get(Cursor, 1, 1),
    {SeqId, {token, element(min(I, tuple_size(R)), R), reply_eog(I, R)}};
stub_step_op({SeqId, {decode, Sampler}}, #stub{thinking_capable = false}) ->
    decode_token(SeqId, Sampler);
stub_step_op({SeqId, {decode, Sampler}}, #stub{thinking_capable = true}) ->
    Phase = next_phase(SeqId),
    advance_phase(SeqId, Sampler, Phase).

next_phase(SeqId) ->
    case erlang:get({stub_phase, SeqId}) of
        undefined -> thinking_emit_0;
        Other -> Other
    end.

advance_phase(SeqId, Sampler, thinking_emit_0) ->
    erlang:put({stub_phase, SeqId}, thinking_emit_1),
    T = erlang:phash2({thinking_stub, SeqId, Sampler, 0}) rem (1 bsl 32),
    {SeqId, {thinking_token, T}};
advance_phase(SeqId, Sampler, thinking_emit_1) ->
    erlang:put({stub_phase, SeqId}, thinking_end_due),
    T = erlang:phash2({thinking_stub, SeqId, Sampler, 1}) rem (1 bsl 32),
    {SeqId, {thinking_token, T}};
advance_phase(SeqId, _Sampler, thinking_end_due) ->
    erlang:put({stub_phase, SeqId}, thinking_done),
    {SeqId, thinking_end};
advance_phase(SeqId, Sampler, _) ->
    decode_token(SeqId, Sampler).

%% The constant decode-stream token for one (seq, sampler) pair.
stub_token(SeqId, Sampler) ->
    erlang:phash2({decode_step_stub, SeqId, Sampler}) rem (1 bsl 32).

decode_token(SeqId, Sampler) ->
    T = stub_token(SeqId, Sampler),
    case persistent_term:get({?MODULE, sampler_logprobs, Sampler}, 0) of
        0 ->
            {SeqId, {token, T, 0}};
        N ->
            %% Deterministic synthetic logprobs mirroring the real
            %% backend's 4-tuple shape: sampled logprob plus a
            %% descending top-N derived from the same hash.
            Top = [
                {(T + I) rem (1 bsl 32), -0.1 - 0.5 * I}
             || I <- lists:seq(0, N - 1)
            ],
            {SeqId, {token, T, 0, {-0.1, Top}}}
    end.

%% -----------------------------------------------------------------
%% Ngram speculation (deterministic)
%%
%% The stub's decode stream is the constant token
%% `phash2({decode_step_stub, SeqId, Sampler})`, so once one token is
%% committed, IdLast IS that constant: a perfect draft is IdLast
%% repeated, a wrong draft misses on its first token. spec_step
%% verifies against the same constant and mirrors the NIF contract
%% ({spec, Committed, Eog, NAcc}, committed = matched prefix plus
%% the correction/bonus token).
%% -----------------------------------------------------------------

extra_metadata(#stub{draft_variant = dspark}) -> #{draft_variant => dspark};
extra_metadata(#stub{}) -> #{}.

spec_supported(#stub{thinking_capable = TC}) ->
    not TC.

spec_new(_S, _Cfg) ->
    {ok, make_ref()}.

spec_begin(_S, _SpecRef, _SeqId, _PromptTokens) ->
    ok.

spec_draft(#stub{spec_draft = none}, _SpecRef, _SeqId, _IdLast, _Delta) ->
    {ok, []};
spec_draft(
    #stub{spec_draft = Mode, spec_draft_len = Len}, _SpecRef, _SeqId, IdLast, _Delta
) ->
    Tok =
        case Mode of
            perfect -> IdLast;
            wrong -> (IdLast + 1) rem (1 bsl 32)
        end,
    {ok, lists:duplicate(Len, Tok)}.

spec_accept(_S, _SpecRef, SeqId, NAcc) ->
    Calls = persistent_term:get({?MODULE, spec_accept_calls}, []),
    persistent_term:put({?MODULE, spec_accept_calls}, [{SeqId, NAcc} | Calls]),
    ok.

spec_free(_S, _SpecRef) ->
    ok.

spec_step(#stub{step_delay_ms = D} = S, Sampler, SeqId, Draft) when D > 0 ->
    timer:sleep(D),
    spec_step(S#stub{step_delay_ms = 0}, Sampler, SeqId, Draft);
spec_step(S, Sampler, SeqId, {dspark, Ref, N}) ->
    case spec_step(S, Sampler, SeqId, {mtp, Ref, N}) of
        {ok, {spec, Toks, Eog, Acc}} -> {ok, {spec, Toks, Eog, Acc, N}};
        {error, _} = E -> E
    end;
spec_step(#stub{reply = R}, Cursor, SeqId, {mtp, _SpecRef, MaxDraft}) when is_tuple(R) ->
    reply_round(R, Cursor, SeqId, MaxDraft);
spec_step(_S, Sampler, SeqId, {mtp, _SpecRef, MaxDraft}) ->
    case take_spec_wedge() of
        undefined ->
            %% The drafter guesses the stub's constant token, so every
            %% guess is accepted.
            record_mtp_call({lone, SeqId, MaxDraft}),
            T = stub_token(SeqId, Sampler),
            {ok, {spec, lists:duplicate(MaxDraft + 1, T), 0, MaxDraft}};
        Reason ->
            {error, Reason}
    end;
spec_step(_S, Sampler, SeqId, Draft) ->
    case take_spec_wedge() of
        undefined ->
            T = stub_token(SeqId, Sampler),
            Matched = matched_prefix(Draft, T),
            %% Matched drafts, then the correction (miss) or bonus
            %% (all matched) token - always T for the stub.
            Committed = Matched ++ [T],
            {ok, {spec, Committed, 0, length(Matched)}};
        Reason ->
            {error, Reason}
    end.

%% With a fixed reply every guess is the reply's next character, so a
%% lone MTP round commits the next MaxDraft + 1 of them.
reply_round(R, Cursor, SeqId, MaxDraft) ->
    record_mtp_call({lone, SeqId, MaxDraft}),
    I0 = atomics:get(Cursor, 1),
    N = max(1, min(MaxDraft + 1, tuple_size(R) - I0)),
    I = atomics:add_get(Cursor, 1, N),
    Toks = [element(J, R) || J <- lists:seq(I0 + 1, min(I, tuple_size(R)))],
    {ok, {spec, Toks, reply_eog(I, R), N - 1}}.

reply_eog(I, R) when I >= tuple_size(R) -> 1;
reply_eog(_I, _R) -> 0.

%% A batched MTP round. A sequence armed by refuse_mtp_seq/2 is refused
%% as the NIF does, before anything runs: `not_greedy' when it drafts,
%% `not_supported' whenever it joins.
mtp_step_batch(S, _SpecRef, Items, MaxDraft) ->
    step_delay(S),
    Refused = persistent_term:get({?MODULE, mtp_refuse}, #{}),
    Caps = [stub_mtp_item(Item, MaxDraft) || Item <- Items],
    Refusal = [
        {Reason, Seq}
     || {_, Seq, Cap, _} <- Caps,
        Reason <- [maps:get(Seq, Refused, none)],
        Reason =:= not_supported orelse (Reason =:= not_greedy andalso Cap > 0)
    ],
    case {Refusal, take_spec_wedge()} of
        {[First | _], _} ->
            record_mtp_call({refused, First}),
            {error, First};
        {[], undefined} ->
            record_mtp_call({batch, [{Seq, Cap} || {_, Seq, Cap, _} <- Caps]}),
            Results = [
                {Seq, [Known | lists:duplicate(Cap, stub_token(Seq, Sampler))], 0, Cap, Cap}
             || {Sampler, Seq, Cap, Known} <- Caps
            ],
            {ok, Results, #{}};
        {[], Reason} ->
            {error, Reason}
    end.

stub_mtp_item({Sampler, Seq, Drafts}, MaxDraft) ->
    {Sampler, Seq, mtp_cap(Drafts, MaxDraft), stub_token(Seq, Sampler)};
stub_mtp_item({Sampler, Seq, Drafts, Known}, MaxDraft) ->
    record_mtp_call({prefill_token, Seq, Known}),
    {Sampler, Seq, mtp_cap(Drafts, MaxDraft), Known}.

mtp_cap(auto, MaxDraft) -> MaxDraft;
mtp_cap({auto, Cap}, MaxDraft) -> min(Cap, MaxDraft);
mtp_cap(Forced, _MaxDraft) when is_list(Forced) -> length(Forced).

%% Test knob: refuse `Seq' in every batched MTP round from now on, with
%% `Reason' (not_greedy | not_supported), until reset_mtp_calls/0.
refuse_mtp_seq(Seq, Reason) when Reason =:= not_greedy; Reason =:= not_supported ->
    persistent_term:put(
        {?MODULE, mtp_refuse},
        maps:put(Seq, Reason, persistent_term:get({?MODULE, mtp_refuse}, #{}))
    ),
    ok.

record_mtp_call(Call) ->
    persistent_term:put({?MODULE, mtp_calls}, [Call | mtp_calls_newest_first()]).

mtp_calls_newest_first() ->
    persistent_term:get({?MODULE, mtp_calls}, []).

%% Test helper: the MTP rounds since the last reset, oldest first:
%% `{lone, Seq, MaxDraft}', `{batch, [{Seq, Guesses}]}' or
%% `{refused, {Reason, Seq}}'.
mtp_calls() ->
    lists:reverse(mtp_calls_newest_first()).

reset_mtp_calls() ->
    _ = persistent_term:erase({?MODULE, mtp_calls}),
    _ = persistent_term:erase({?MODULE, mtp_refuse}),
    ok.

matched_prefix(Draft, T) ->
    lists:takewhile(fun(D) -> D =:= T end, Draft).

%% Test helpers: spec_accept/4 calls since the last reset (newest
%% first).
spec_accept_calls() ->
    persistent_term:get({?MODULE, spec_accept_calls}, []).

reset_spec_accept_calls() ->
    persistent_term:put({?MODULE, spec_accept_calls}, []),
    ok.

%% -----------------------------------------------------------------
%% Multimodal (deterministic)
%% -----------------------------------------------------------------

media_caps(#stub{media_caps = Caps}) ->
    Caps.

media_prefill(#stub{media_caps = undefined}, _Prompt, _Media, _Opts) ->
    {error, no_mmproj};
media_prefill(#stub{fail_media_prefill = true}, _Prompt, _Media, _Opts) ->
    {error, media_decode_failed};
media_prefill(#stub{media_n_pos = PerItem} = S, Prompt, Media, _Opts) ->
    step_delay(S),
    TextTokens = length(tokenize(S, Prompt)),
    N = TextTokens + PerItem * length(Media),
    {ok, N, N}.

%% Deterministic per-seq stub signature. The stub ignores `Bytes`
%% and hashes the seq_id; real backends derive their signature from
%% the observed thinking text via HMAC.
thinking_signature(_S, SeqId, _Bytes) ->
    crypto:hash(sha256, <<"stub-thinking-sig-", (integer_to_binary(SeqId))/binary>>).

%% No real context to recreate; recovery just returns the same state.
reset_context(S) ->
    {ok, S}.

%% No interruptible context; the engine relies on the per-step budget.
abort_handle(_S) ->
    undefined.

%% Test knob: arm the next step/2 to return {error, Reason} once.
wedge_next_step(Reason) ->
    persistent_term:put({?MODULE, wedge}, Reason),
    ok.

%% Test knob: hold every step/2 call (it waits inside the backend, so
%% the model process is busy) until release_steps/0.
hold_steps() ->
    persistent_term:put({?MODULE, hold}, true),
    ok.

release_steps() ->
    _ = persistent_term:erase({?MODULE, hold}),
    ok.

wait_while_held() ->
    case persistent_term:get({?MODULE, hold}, false) of
        true ->
            timer:sleep(10),
            wait_while_held();
        false ->
            ok
    end.

%% Test knob: arm the next speculative step (spec_step/4) to return
%% {error, Reason} once; plain steps are left alone.
wedge_next_spec_step(Reason) ->
    persistent_term:put({?MODULE, spec_wedge}, Reason),
    ok.

%% Test helper: cfgs passed to sampler_new/2 since the last reset.
sampler_new_cfgs() ->
    persistent_term:get({?MODULE, sampler_new_cfgs}, []).

reset_sampler_new_cfgs() ->
    persistent_term:put({?MODULE, sampler_new_cfgs}, []),
    ok.

sampler_new(#stub{reply = Reply}, Cfg) ->
    %% Record the cfg so tests can assert which sampler chains the
    %% request scheduler built (e.g. the grammar-less greedy `#{temperature
    %% => 0.0}` chain vs a request chain carrying a grammar).
    Prev = persistent_term:get({?MODULE, sampler_new_cfgs}, []),
    persistent_term:put({?MODULE, sampler_new_cfgs}, Prev ++ [Cfg]),
    Ref =
        case Reply of
            undefined -> make_ref();
            _ -> atomics:new(1, [])
        end,
    case maps:get(logprobs, Cfg, 0) of
        N when is_integer(N), N > 0 ->
            persistent_term:put({?MODULE, sampler_logprobs, Ref}, N);
        _ ->
            ok
    end,
    {ok, Ref}.

sampler_free(Sampler) ->
    %% Stub state is now keyed on seq_id; cleanup happens in seq_rm.
    _ = persistent_term:erase({?MODULE, sampler_logprobs, Sampler}),
    ok.

%% Render a chat request as `system\nrole: content\nrole: content\n`
%% and tokenise via the same phash2 scheme as tokenize/2. Tools are
%% inlined into the system prefix. Deterministic and roundtrippable
%% enough for tests.
apply_chat_template(S, Request) when is_map(Request) ->
    Messages = maps:get(messages, Request, []),
    System = maps:get(system, Request, undefined),
    Tools = maps:get(tools, Request, undefined),
    Rendered = render(System, Tools, Messages),
    {ok, tokenize(S, Rendered)}.

%% A 16-dim hash-derived embedding vector. Deterministic per token
%% list. Useful for /v1/embeddings shape testing without a real model.
embed(_S, Tokens) when is_list(Tokens) ->
    Seed = erlang:phash2({embed, Tokens}),
    Vec = [
        float((Seed bsr (I * 4)) band 16#FFFF) / 65535.0
     || I <- lists:seq(0, 15)
    ],
    {ok, Vec}.

%% Stub backend doesn't sample (decode_one returns a phash2-derived
%% token deterministically), so grammar / sampler params are ignored.
%% The most recent config is recorded on the state so tests can read
%% it back via `last_sampler_cfg/1`.
set_grammar(#stub{sampler = Cfg} = S, Grammar) when is_binary(Grammar) ->
    NewCfg = Cfg#{grammar => Grammar},
    {ok, S#stub{sampler = NewCfg, last_sampler = NewCfg, cleared = false}};
set_grammar(#stub{} = S, undefined) ->
    {ok, S}.

configure_sampler(#stub{} = S, Cfg) when is_map(Cfg) ->
    {ok, S#stub{sampler = Cfg, last_sampler = Cfg, cleared = false}}.

clear_sampler(#stub{} = S) ->
    {ok, S#stub{sampler = #{}, cleared = true}}.

last_sampler_cfg(#stub{last_sampler = Cfg}) -> Cfg.
cleared(#stub{cleared = C}) -> C.
applied_adapters(#stub{applied = A}) -> A.

%% LoRA stubs: the adapter handle is a fresh reference per load so
%% tests can distinguish multiple adapters; unload is a no-op;
%% apply_adapters just records the call.
load_adapter(#stub{} = S, _Path) ->
    {ok, make_ref(), S}.

unload_adapter(#stub{} = S, _Ref) ->
    {ok, S}.

apply_adapters(#stub{} = S, Adapters) when is_list(Adapters) ->
    {ok, S#stub{applied = Adapters}}.

%% =============================================================================
%% Internal: chat-template rendering
%% =============================================================================

render(System, Tools, Messages) ->
    Header =
        case System of
            undefined -> [];
            <<>> -> [];
            _ -> [<<"system: ">>, System, <<"\n">>]
        end,
    ToolsBlob = render_tools(Tools),
    Body = [render_message(M) || M <- Messages],
    iolist_to_binary([Header, ToolsBlob, Body]).

render_tools(undefined) ->
    [];
render_tools([]) ->
    [];
render_tools(Tools) when is_list(Tools) ->
    Lines = [render_tool(T) || T <- Tools],
    [<<"tools:\n">>, Lines].

render_tool(#{name := Name} = T) ->
    Desc = maps:get(description, T, <<>>),
    [<<"  - ">>, Name, <<": ">>, Desc, <<"\n">>].

render_message(#{role := Role, content := Content}) when is_binary(Content) ->
    [Role, <<": ">>, Content, <<"\n">>];
render_message(#{role := Role, content := Blocks}) when is_list(Blocks) ->
    Texts = [B || #{type := <<"text">>, text := B} <- Blocks],
    [Role, <<": ">>, lists:join(<<" ">>, Texts), <<"\n">>];
render_message(_) ->
    <<>>.
