%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_model_tests).
-include_lib("eunit/include/eunit.hrl").
-include("erllama_cache.hrl").

%% =============================================================================
%% Fixtures
%% =============================================================================

with_model(PolicyOverrides, Body) ->
    with_model(PolicyOverrides, #{}, Body).

with_model(PolicyOverrides, ConfigOverrides, Body) ->
    ok = erllama_cache_counters:init(),
    erllama_cache_counters:reset(),
    {ok, _} = erllama_registry:start_link(),
    {ok, _} = erllama_inflight:start_link(),
    {ok, _} = erllama_cache_meta_srv:start_link(),
    {ok, _} = erllama_cache_ram:start_link(),
    {ok, _} = erllama_cache_writer:start_link(2),
    Dir = make_tmp_dir(),
    {ok, _} = erllama_cache_disk_srv:start_link(test_disk, Dir),
    Policy = maps:merge(default_policy(), PolicyOverrides),
    BaseConfig = #{
        tier_srv => test_disk,
        tier => disk,
        fingerprint => binary:copy(<<16#AA>>, 32),
        fingerprint_mode => safe,
        quant_type => f16,
        quant_bits => 16,
        ctx_params_hash => binary:copy(<<16#BB>>, 32),
        context_size => 4096,
        policy => Policy
    },
    Config = maps:merge(BaseConfig, ConfigOverrides),
    {ok, _} = erllama_model:start_link(<<"test_model">>, Config),
    try
        Body(Config)
    after
        erllama_test_helpers:stop_model_quiet(<<"test_model">>),
        erllama_test_helpers:stop_quiet(test_disk),
        erllama_test_helpers:stop_quiet(erllama_cache_writer),
        erllama_test_helpers:stop_quiet(erllama_cache_ram),
        erllama_test_helpers:stop_quiet(erllama_cache_meta_srv),
        erllama_test_helpers:stop_quiet(erllama_inflight),
        erllama_test_helpers:stop_quiet(erllama_registry),
        erllama_test_helpers:rm_rf(Dir)
    end.

default_policy() ->
    #{
        min_tokens => 4,
        cold_min_tokens => 4,
        cold_max_tokens => 1000,
        continued_interval => 2048,
        boundary_trim_tokens => 0,
        boundary_align_tokens => 1,
        session_resume_wait_ms => 50
    }.

short_prompt() -> <<"hi">>.

long_prompt() ->
    list_to_binary(string:join([integer_to_list(N) || N <- lists:seq(1, 12)], " ")).

%% The cache key (v2) is over the rendered prompt bytes. The stub
%% detokenises a token list to its space-joined decimals, so the key
%% is computed over those bytes.
key_for_tokens(Tokens, Cfg) ->
    erllama_cache_key:make(#{
        fingerprint => maps:get(fingerprint, Cfg),
        quant_type => maps:get(quant_type, Cfg),
        ctx_params_hash => maps:get(ctx_params_hash, Cfg),
        text => list_to_binary(stub_detokenize_decimal(Tokens))
    }).

prompt_tokens(Prompt) ->
    [
        erlang:phash2(W) rem (1 bsl 32)
     || W <- binary:split(Prompt, <<" ">>, [global, trim_all]),
        W =/= <<>>
    ].

wait_for_key(Key, TimeoutMs) ->
    Deadline = erlang:monotonic_time(millisecond) + TimeoutMs,
    wait_for_key_loop(Key, Deadline).

wait_for_key_loop(Key, Deadline) ->
    case erllama_cache_meta_srv:lookup_exact(Key) of
        {ok, _} = R ->
            R;
        miss ->
            case erlang:monotonic_time(millisecond) > Deadline of
                true ->
                    miss;
                false ->
                    timer:sleep(10),
                    wait_for_key_loop(Key, Deadline)
            end
    end.

%% =============================================================================
%% Lifecycle
%% =============================================================================

starts_in_idle_test() ->
    with_model(#{}, fun(_) ->
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

model_info_returns_map_test() ->
    with_model(#{}, fun(_) ->
        Info = erllama_model:model_info(<<"test_model">>),
        ?assertEqual(<<"test_model">>, maps:get(id, Info)),
        ?assertEqual(idle, maps:get(status, Info)),
        ?assert(is_pid(maps:get(pid, Info))),
        ?assertEqual(erllama_model_stub, maps:get(backend, Info)),
        ?assertEqual(4096, maps:get(context_size, Info)),
        ?assertEqual(f16, maps:get(quant_type, Info)),
        ?assertEqual(16, maps:get(quant_bits, Info)),
        ?assertEqual(disk, maps:get(tier, Info)),
        ?assertEqual(32, byte_size(maps:get(fingerprint, Info))),
        ?assertEqual(1, maps:get(n_seq_max, Info)),
        ?assertEqual(1, maps:get(available_seqs, Info))
    end).

model_info_via_pid_test() ->
    with_model(#{}, fun(_) ->
        Pid = erllama_registry:whereis_name(<<"test_model">>),
        Info = erllama_model:model_info(Pid),
        ?assertEqual(<<"test_model">>, maps:get(id, Info))
    end).

tokenize_returns_list_test() ->
    with_model(#{}, fun(_) ->
        {ok, Tokens} = erllama_model:tokenize(<<"test_model">>, <<"hello world">>),
        ?assert(is_list(Tokens)),
        ?assert(lists:all(fun is_integer/1, Tokens))
    end).

tokenize_empty_string_test() ->
    with_model(#{}, fun(_) ->
        {ok, Tokens} = erllama_model:tokenize(<<"test_model">>, <<>>),
        ?assertEqual([], Tokens)
    end).

detokenize_roundtrip_test() ->
    %% The stub backend is not roundtrippable (phash2-based), but the
    %% types should line up: tokenize -> [int], detokenize -> binary.
    with_model(#{}, fun(_) ->
        {ok, Tokens} = erllama_model:tokenize(<<"test_model">>, <<"hi there">>),
        {ok, Bin} = erllama_model:detokenize(<<"test_model">>, Tokens),
        ?assert(is_binary(Bin))
    end).

tokenize_concurrent_with_idle_test() ->
    with_model(#{}, fun(_) ->
        ?assertEqual(idle, erllama_model:status(<<"test_model">>)),
        {ok, _} = erllama_model:tokenize(<<"test_model">>, <<"x">>),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

unknown_model_is_not_loaded_test() ->
    with_model(#{}, fun(_) ->
        ?assertEqual({error, not_loaded}, erllama_model:status(<<"unknown">>)),
        ?assertEqual({error, not_loaded}, erllama_model:model_info(<<"unknown">>))
    end).

complete_returns_response_test() ->
    with_model(#{}, fun(_) ->
        {ok, Result} = erllama_model:complete(<<"test_model">>, short_prompt()),
        ?assert(is_map(Result)),
        ?assert(is_binary(maps:get(reply, Result))),
        Generated = maps:get(generated, Result),
        ?assert(length(Generated) > 0),
        ?assertEqual(length(Generated), maps:get(completion_tokens, maps:get(stats, Result))),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% =============================================================================
%% Cold save fires for prompts in [cold_min, cold_max]
%% =============================================================================

short_prompt_does_not_cold_save_test() ->
    with_model(
        #{min_tokens => 4, cold_min_tokens => 4, cold_max_tokens => 1000},
        fun(Cfg) ->
            {ok, _} = erllama_model:complete(<<"test_model">>, short_prompt()),
            %% Short prompt has 1 token; min is 4 -> no cold save.
            Tokens = prompt_tokens(short_prompt()),
            ColdKey = key_for_tokens(Tokens, Cfg),
            ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(ColdKey))
        end
    ).

long_prompt_fires_cold_save_test() ->
    with_model(#{}, fun(Cfg) ->
        {ok, _} = erllama_model:complete(<<"test_model">>, long_prompt()),
        Tokens = prompt_tokens(long_prompt()),
        ColdKey = key_for_tokens(Tokens, Cfg),
        ?assertMatch({ok, _Row}, wait_for_key(ColdKey, 1000))
    end).

ladder_fires_multiple_cold_saves_test() ->
    %% With max_ladder_rows > 0 a cold prefill writes a cold save at each
    %% ladder boundary below the trim, plus the trim boundary itself -
    %% more than the single legacy checkpoint.
    Policy = #{
        ladder_interval => 8,
        max_ladder_rows => 3,
        boundary_align_tokens => 1,
        cold_min_tokens => 4
    },
    Prompt = list_to_binary(
        string:join([integer_to_list(N) || N <- lists:seq(1, 40)], " ")
    ),
    with_model(Policy, fun(Cfg) ->
        Before = maps:get(saves_cold, erllama_cache:get_counters()),
        {ok, _} = erllama_model:complete(<<"test_model">>, Prompt, #{
            response_tokens => 2
        }),
        timer:sleep(100),
        After = maps:get(saves_cold, erllama_cache:get_counters()),
        %% ladder 8,16,24 + trim 40 = 4 cold saves (allow for a dropped
        %% async write under the 2-worker test writer).
        ?assert(After - Before >= 2),
        %% A head-boundary cold row (first 8 tokens) is reusable.
        HeadKey = key_for_tokens(lists:sublist(prompt_tokens(Prompt), 8), Cfg),
        ?assertMatch({ok, _Row}, wait_for_key(HeadKey, 1000))
    end).

%% =============================================================================
%% Finish save fires at end-of-stream when total is above min
%% =============================================================================

finish_save_fires_for_long_prompt_test() ->
    with_model(#{}, fun(Cfg) ->
        {ok, #{generated := Generated, finish_key := ReportedKey}} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 6}),
        FullTokens = prompt_tokens(long_prompt()) ++ Generated,
        FinishKey = key_for_tokens(FullTokens, Cfg),
        ?assertEqual(FinishKey, ReportedKey),
        ?assertMatch({ok, _Row}, wait_for_key(FinishKey, 1000))
    end).

%% =============================================================================
%% Cache hit on repeat
%% =============================================================================

repeat_prompt_hits_finish_save_path_test() ->
    with_model(#{}, fun(Cfg) ->
        {ok, #{generated := Gen1}} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 4}),
        FullKey1 = key_for_tokens(prompt_tokens(long_prompt()) ++ Gen1, Cfg),
        {ok, _} = wait_for_key(FullKey1, 1000),
        %% Second complete with the *same prompt + response continuation*:
        %% the cache row keyed on prompt-only doesn't yet exist (the
        %% first run only persisted the cold/finish keys), but a third
        %% turn that uses parent_key=FullKey1 will hit session resume.
        ?assertMatch({ok, _Row}, erllama_cache_meta_srv:lookup_exact(FullKey1))
    end).

%% =============================================================================
%% parent_key (session resume)
%% =============================================================================

parent_key_session_resume_test() ->
    with_model(#{}, fun(Cfg) ->
        %% Turn 1: prompt + response.
        {ok, #{generated := Gen1, finish_key := ReportedKey1}} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 4}),
        FullTokens1 = prompt_tokens(long_prompt()) ++ Gen1,
        FullKey1 = key_for_tokens(FullTokens1, Cfg),
        ?assertEqual(FullKey1, ReportedKey1),
        {ok, _} = wait_for_key(FullKey1, 1000),
        %% Turn 2: a longer prompt that strictly prefix-extends turn 1's
        %% live tokens. Use parent_key = FullKey1 to take the session
        %% resume path.
        Extension = list_to_binary(
            stub_detokenize_decimal(FullTokens1) ++ " more tokens for turn two"
        ),
        {ok, _} =
            erllama_model:complete(<<"test_model">>, Extension, #{
                parent_key => FullKey1,
                response_tokens => 2
            }),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% =============================================================================
%% Byte-addressed reuse (ds4-style)
%% =============================================================================

byte_prefix_resumes_across_retokenisation_test() ->
    %% The cache is content-addressed by rendered bytes. Turn 2's
    %% tokens diverge from the stored checkpoint at the same position,
    %% yet their rendered bytes share a prefix. The old token-prefix
    %% walk would miss; the byte-prefix lookup resumes (partial, not
    %% cold) with NO parent_key threaded.
    with_model(#{}, fun(Cfg) ->
        Stored = [10, 11, 12, 13],
        {ok, #{finish_key := StoredKey, cache_hit_kind := cold}} =
            erllama_model:prefill_only(<<"test_model">>, Stored),
        ?assertEqual(key_for_tokens(Stored, Cfg), StoredKey),
        {ok, _} = wait_for_key(StoredKey, 1000),
        %% "10 11 12 13" is a byte-prefix of "10 11 12 130 99", but
        %% [10,11,12,13] is NOT a token-prefix of [10,11,12,130,99].
        Turn2 = [10, 11, 12, 130, 99],
        StoredBytes = list_to_binary(stub_detokenize_decimal(Stored)),
        Turn2Bytes = list_to_binary(stub_detokenize_decimal(Turn2)),
        ?assertEqual(StoredBytes, binary:part(Turn2Bytes, 0, byte_size(StoredBytes))),
        ?assertNot(lists:prefix(Stored, Turn2)),
        {ok, #{cache_hit_kind := Kind, cache_delta := #{read := Read}}} =
            erllama_model:prefill_only(<<"test_model">>, Turn2),
        ?assertEqual(partial, Kind),
        ?assertEqual(length(Stored), Read)
    end).

%% A turn that ends on a stop string saves a finish row whose
%% prompt_text includes the stop-triggering token. That row simply
%% will not byte-prefix-match a trimmed next turn (it is not corrupt:
%% key, tokens and KV all describe the same with-stop prefix). The
%% prompt-prefix cold checkpoint - saved before generation, without
%% the stop bytes - is what serves next-turn reuse.
stop_sequence_finish_save_does_not_block_prefix_reuse_test() ->
    Digits = [
        <<"0">>,
        <<"1">>,
        <<"2">>,
        <<"3">>,
        <<"4">>,
        <<"5">>,
        <<"6">>,
        <<"7">>,
        <<"8">>,
        <<"9">>
    ],
    with_model(#{}, fun(Cfg) ->
        {ok, R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 8, stop_sequences => Digits}
        ),
        ?assertEqual(stop, maps:get(finish_reason, R1)),
        %% (a) The finish row is a valid, loadable checkpoint.
        FinishKey = maps:get(finish_key, R1),
        ?assertMatch({ok, _}, wait_for_key(FinishKey, 1000)),
        %% (b) The prompt-prefix cold checkpoint (no stop bytes) exists
        %% and a re-send of the same prompt warms from it (exact),
        %% independent of the stop-including finish row.
        PromptKey = key_for_tokens(prompt_tokens(long_prompt()), Cfg),
        ?assertMatch({ok, _}, wait_for_key(PromptKey, 1000)),
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        ?assertEqual(exact, maps:get(cache_hit_kind, R2))
    end).

%% =============================================================================
%% Static-prefix (agent_prefix) checkpoint + pin
%% =============================================================================

agent_prefix_checkpoint_fires_pinned_and_survives_evict_test() ->
    with_model(#{}, fun(Cfg) ->
        N = 6,
        Tokens = prompt_tokens(long_prompt()),
        Head = lists:sublist(Tokens, N),
        %% A verified static-prefix boundary at N forces an agent_prefix
        %% checkpoint of the first N tokens, independent of the cold band.
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{prefix_checkpoint_len => N, response_tokens => 4}
        ),
        AgentKey = key_for_tokens(Head, Cfg),
        {ok, _} = wait_for_key(AgentKey, 1000),
        ?assert(maps:get(saves_agent_prefix, erllama_cache:get_counters()) >= 1),
        %% The agent_prefix row is pinned (despite the async save / pin race).
        {ok, Row} = erllama_cache_meta_srv:dump(AgentKey),
        ?assertEqual(true, element(?POS_PINNED, Row)),
        %% A forced GC drops the unpinned cold/finish rows; the pinned
        %% static-prefix row survives.
        {evicted, _} = erllama_cache_meta_srv:gc(),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(AgentKey)),
        %% A later turn whose head matches resumes from the surviving
        %% pinned row (longest-byte-prefix), not cold.
        Before = maps:get(hits_longest_prefix, erllama_cache:get_counters()),
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        After = maps:get(hits_longest_prefix, erllama_cache:get_counters()),
        ?assert(After - Before >= 1)
    end).

%% build_cold_ladder/3 (pure): tags the cold segments with per-boundary
%% reasons and injects the agent_prefix boundary at N.
ladder_seg_parts(Tail) -> lists:append([S || {_R, S} <- Tail]).

build_cold_ladder_single_segment_injects_boundary_test() ->
    Tokens = lists:seq(1, 10),
    %% Out-of-band prompt: policy would return a single [Tokens] segment.
    {First, Tail} = erllama_model:build_cold_ladder(Tokens, [Tokens], 3),
    ?assertEqual(lists:seq(1, 3), First),
    ?assertEqual([{agent_prefix, lists:seq(4, 10)}], Tail),
    ?assertEqual(Tokens, First ++ ladder_seg_parts(Tail)).

build_cold_ladder_tags_only_N_agent_prefix_test() ->
    Tokens = lists:seq(1, 10),
    Plain = [lists:seq(1, 5), lists:seq(6, 10), []],
    {First, Tail} = erllama_model:build_cold_ladder(Tokens, Plain, 3),
    ?assertEqual(Tokens, First ++ ladder_seg_parts(Tail)),
    ?assertEqual(lists:seq(1, 3), First),
    ?assertMatch([{agent_prefix, _} | _], Tail),
    Reasons = [R || {R, _} <- Tail],
    ?assertEqual([agent_prefix], [R || R <- Reasons, R =:= agent_prefix]).

build_cold_ladder_no_boundary_all_cold_test() ->
    Tokens = lists:seq(1, 10),
    Plain = [lists:seq(1, 5), lists:seq(6, 10), []],
    {First, Tail} = erllama_model:build_cold_ladder(Tokens, Plain, undefined),
    ?assertEqual(Tokens, First ++ ladder_seg_parts(Tail)),
    ?assert(lists:all(fun({R, _}) -> R =:= cold end, Tail)).

%% A prompt with no verified boundary (no prefix_checkpoint_len) fires
%% no agent_prefix checkpoint.
no_agent_prefix_without_boundary_test() ->
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        timer:sleep(100),
        ?assertEqual(0, maps:get(saves_agent_prefix, erllama_cache:get_counters()))
    end).

%% =============================================================================
%% Continued saves during generation
%% =============================================================================

continued_save_fires_during_long_generation_test() ->
    %% Lower continued_interval so the fixture's prompt + response
    %% crosses the boundary at least once.
    with_model(
        #{continued_interval => 4, response_target => 8},
        fun(Cfg) ->
            PromptTokens = prompt_tokens(long_prompt()),
            {ok, #{generated := Generated}} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 8}
            ),
            %% A continued save fires when LiveTokens - LastSavedAt
            %% reaches continued_interval. With the cold save firing
            %% at 12 prompt tokens, last_save_at = 12. After 4 more
            %% generated tokens, a continued save fires for the
            %% first 16 tokens. Those tokens are
            %% PromptTokens ++ first 4 generated.
            FirstContinuedTokens =
                PromptTokens ++ lists:sublist(Generated, 4),
            FirstContinuedKey = key_for_tokens(FirstContinuedTokens, Cfg),
            ?assertMatch({ok, _Row}, wait_for_key(FirstContinuedKey, 1000))
        end
    ).

%% The cold ladder saves at its last boundary (8 of the 12 prompt
%% tokens, after the trim and alignment) and the remainder then drains:
%% the continued-save count starts from that save, so the first
%% decoded tokens do not save the whole context again.
first_token_does_not_save_after_a_cold_remainder_test() ->
    with_model(
        #{continued_interval => 8, boundary_trim_tokens => 2, boundary_align_tokens => 4},
        fun(_Cfg) ->
            Before = maps:get(saves_continued, erllama_cache:get_counters()),
            {ok, #{generated := [_, _, _]}} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 3}
            ),
            ?assertEqual(Before, maps:get(saves_continued, erllama_cache:get_counters()))
        end
    ).

%% A partial hit restores a cached prefix (8 tokens) and prefills the
%% rest: the continued-save count starts from the restored prefix, not
%% from zero, so 16 tokens do not reach the interval of 10.
first_token_does_not_save_after_a_warm_prefix_test() ->
    with_model(
        #{continued_interval => 10, boundary_trim_tokens => 2, boundary_align_tokens => 4},
        fun(_Cfg) ->
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 1}
            ),
            Before = erllama_cache:get_counters(),
            {ok, #{generated := [_, _]} = R} = erllama_model:complete(
                <<"test_model">>, <<(long_prompt())/binary, " 13 14">>, #{response_tokens => 2}
            ),
            ?assertNotEqual(cold, maps:get(cache_hit_kind, R)),
            ?assertEqual(
                maps:get(saves_continued, Before),
                maps:get(saves_continued, erllama_cache:get_counters())
            )
        end
    ).

%% A speculative round commits several tokens at once, and when it
%% returns the KV holds all of them. A continued save inside the round
%% would key fewer tokens than the cells it packs, so it waits for the
%% end of the round.
continued_save_waits_for_the_end_of_a_speculative_round_test() ->
    with_model(
        #{continued_interval => 3},
        fun(Cfg) ->
            ok = erllama_model_stub:reset_mtp_calls(),
            PromptTokens = prompt_tokens(long_prompt()),
            {ok, #{generated := Generated}} = erllama_model:complete(
                <<"test_model">>,
                long_prompt(),
                #{response_tokens => 16, speculative => #{type => mtp, n_max => 4}}
            ),
            Rounds = [N + 1 || {lone, _, N} <- erllama_model_stub:mtp_calls()],
            ?assert(length(Rounds) >= 2),
            %% Generated tokens at the end of each round; the tokens
            %% before the first round came from plain steps.
            Before = length(Generated) - lists:sum(Rounds),
            Ends = tl(lists:foldl(fun(R, [E | _] = Acc) -> [E + R | Acc] end, [Before], Rounds)),
            Saved = [
                K
             || K <- lists:seq(1, length(Generated) - 1),
                wait_for_key(
                    key_for_tokens(PromptTokens ++ lists:sublist(Generated, K), Cfg), 100
                ) =/= miss
            ],
            ?assertNotEqual([], Saved),
            ?assertEqual([], [K || K <- Saved, not lists:member(K, Ends)])
        end
    ).

%% =============================================================================
%% Evict save
%% =============================================================================

evict_idle_with_no_context_is_noop_test() ->
    with_model(#{}, fun(_Cfg) ->
        ok = erllama_model:evict(<<"test_model">>),
        ?assertEqual(0, length(erllama_cache_meta_srv:dump())),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

evict_during_generation_persists_live_state_test() ->
    %% Fire evict in the middle of a long generation. The model
    %% intercepts the call between decode_step events and writes
    %% an evict save with whatever tokens are live.
    with_model(#{response_target => 200, continued_interval => 100000}, fun(_Cfg) ->
        Parent = self(),
        spawn(fun() ->
            Parent !
                {done,
                    erllama_model:complete(
                        <<"test_model">>, long_prompt(), #{response_tokens => 200}
                    )}
        end),
        %% The reply binding (above) is now a map; downstream just
        %% receives the whole {ok, Map} tuple as `_` since this test
        %% only cares about save side-effects.
        %% Give the gen_statem a beat to enter generating.
        timer:sleep(0),
        ok = erllama_model:evict(<<"test_model">>),
        %% Wait for the request to complete (the finish save fires too,
        %% so we expect at least an evict row plus cold + finish).
        receive
            {done, _} -> ok
        after 5000 -> erlang:error(timeout)
        end,
        timer:sleep(50),
        ?assert(length(erllama_cache_meta_srv:dump()) >= 2)
    end).

%% =============================================================================
%% Shutdown save
%% =============================================================================

shutdown_idle_with_no_context_is_noop_test() ->
    with_model(#{}, fun(_Cfg) ->
        ok = erllama_model:shutdown(<<"test_model">>),
        ?assertEqual(0, length(erllama_cache_meta_srv:dump())),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% =============================================================================
%% Counters move under traffic
%% =============================================================================

counters_track_misses_and_saves_test() ->
    with_model(#{}, fun(_Cfg) ->
        Before = erllama_cache:get_counters(),
        {ok, _} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 4}),
        timer:sleep(50),
        After = erllama_cache:get_counters(),
        %% A fresh prompt is a miss, fires cold + finish saves.
        ?assert(maps:get(misses, After) > maps:get(misses, Before)),
        ?assert(maps:get(saves_cold, After) > maps:get(saves_cold, Before)),
        ?assert(maps:get(saves_finish, After) > maps:get(saves_finish, Before))
    end).

%% =============================================================================
%% Concurrency
%% =============================================================================

concurrent_complete_rejects_with_busy_test() ->
    with_model(#{}, fun(_Cfg) ->
        Parent = self(),
        %% Spawn a slow caller that keeps the gen_statem busy.
        spawn(fun() ->
            Parent ! {first, erllama_model:complete(<<"test_model">>, long_prompt())}
        end),
        timer:sleep(0),
        %% Try a second complete; the gen_statem is in prefilling/
        %% generating and rejects.
        Result = erllama_model:complete(<<"test_model">>, short_prompt()),
        receive
            {first, _} -> ok
        after 5000 -> erlang:error(first_caller_timeout)
        end,
        case Result of
            %% raced and got there first/after
            {ok, _} -> ok;
            %% busy as expected
            {error, busy} -> ok
        end
    end).

%% =============================================================================
%% PR1: completion_result map shape
%% =============================================================================

complete_returns_finish_key_matching_full_tokens_test() ->
    with_model(#{}, fun(Cfg) ->
        {ok, #{
            generated := Generated,
            context_tokens := ContextTokens,
            finish_key := FinishKey,
            cache_hit_kind := HitKind
        }} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 4}),
        ExpectedTokens = prompt_tokens(long_prompt()) ++ Generated,
        ?assertEqual(ExpectedTokens, ContextTokens),
        ?assertEqual(key_for_tokens(ContextTokens, Cfg), FinishKey),
        ?assertEqual(cold, HitKind)
    end).

complete_finish_key_undefined_when_below_min_tokens_test() ->
    %% min_tokens default 4; the short prompt produces 1 + a small
    %% generation. Force a higher threshold so the finish save is
    %% suppressed and finish_key comes back as undefined.
    with_model(#{min_tokens => 10_000}, fun(_Cfg) ->
        {ok, #{finish_key := FinishKey}} =
            erllama_model:complete(<<"test_model">>, short_prompt(), #{
                response_tokens => 2
            }),
        ?assertEqual(undefined, FinishKey)
    end).

complete_committed_tokens_equals_context_tokens_length_test() ->
    with_model(#{}, fun(_Cfg) ->
        {ok, #{context_tokens := Ctx, committed_tokens := N}} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 4}),
        ?assertEqual(length(Ctx), N)
    end).

complete_stop_sequence_trims_reply_and_reports_match_test() ->
    %% Stub backend's detokenize produces space-separated decimals.
    %% Stopping on any digit guarantees an early match.
    AllDigits = [
        <<"0">>,
        <<"1">>,
        <<"2">>,
        <<"3">>,
        <<"4">>,
        <<"5">>,
        <<"6">>,
        <<"7">>,
        <<"8">>,
        <<"9">>
    ],
    with_model(#{}, fun(_Cfg) ->
        {ok, Result} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 8, stop_sequences => AllDigits}
        ),
        Match = maps:get(stop_sequence, Result),
        ?assert(is_binary(Match)),
        ?assert(lists:member(Match, AllDigits)),
        ?assertEqual(stop, maps:get(finish_reason, Result)),
        ?assertEqual(stop, maps:get(finish_reason, maps:get(stats, Result))),
        ?assertEqual(Match, maps:get(stop_sequence, maps:get(stats, Result))),
        %% reply is trimmed at the first occurrence of the matched stop.
        Reply = maps:get(reply, Result),
        ?assertEqual(nomatch, binary:match(Reply, Match))
    end).

complete_stop_sequence_absent_when_no_match_test() ->
    with_model(#{}, fun(_Cfg) ->
        {ok, Result} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 1, stop_sequences => [<<"unmatchable-xyz">>]}
        ),
        ?assertNot(maps:is_key(stop_sequence, Result)),
        ?assertNot(maps:is_key(stop_sequence, maps:get(stats, Result)))
    end).

%% =============================================================================
%% cache_delta accounting (Anthropic-style)
%% =============================================================================

complete_cache_delta_cold_test() ->
    with_model(#{}, fun(_Cfg) ->
        {ok, Result} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        Delta = maps:get(cache_delta, Result),
        ?assertEqual(0, maps:get(read, Delta)),
        Committed = maps:get(committed_tokens, Result),
        ?assertEqual(Committed, maps:get(created, Delta)),
        %% Stats carry the same delta for streaming callers.
        ?assertEqual(Delta, maps:get(cache_delta, maps:get(stats, Result)))
    end).

complete_cache_delta_exact_warm_test() ->
    with_model(#{}, fun(Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        %% First call: cold; cold save fires on the prompt prefix.
        {ok, _R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        ColdKey = key_for_tokens(Tokens, Cfg),
        {ok, _} = wait_for_key(ColdKey, 1000),
        %% Second call with the same prompt: exact hit on the cold-save key.
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        ?assertEqual(exact, maps:get(cache_hit_kind, R2)),
        Delta = maps:get(cache_delta, R2),
        ?assertEqual(length(Tokens), maps:get(read, Delta)),
        Generated = length(maps:get(generated, R2)),
        ?assertEqual(Generated, maps:get(created, Delta))
    end).

%% The default `ram` tier saves and restores: a repeated prompt is an
%% exact hit and an extended one resumes from the saved prefix, with
%% no disk tier configured.
ram_tier_saves_and_restores_test() ->
    with_model(#{}, #{tier => ram, tier_srv => erllama_cache_ram}, fun(Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        Before = erllama_cache:get_counters(),
        {ok, R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        ?assertEqual(cold, maps:get(cache_hit_kind, R1)),
        Key = key_for_tokens(Tokens, Cfg),
        {ok, Row} = wait_for_key(Key, 1000),
        ?assertEqual(ram, element(?POS_TIER, Row)),
        ?assertMatch({ok, _}, erllama_cache_ram:load(Key)),
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 4}
        ),
        ?assertEqual(exact, maps:get(cache_hit_kind, R2)),
        Extended = <<(long_prompt())/binary, " 13 14 15">>,
        {ok, R3} = erllama_model:complete(
            <<"test_model">>, Extended, #{response_tokens => 4}
        ),
        ?assertEqual(partial, maps:get(cache_hit_kind, R3)),
        After = erllama_cache:get_counters(),
        ?assert(maps:get(saves_cold, After) > maps:get(saves_cold, Before)),
        ?assert(erllama_cache_ram:size_bytes() > 0)
    end).

%% A zero RAM budget turns RAM saves off: requests stay cold and the
%% dropped saves are counted.
ram_tier_zero_budget_saves_nothing_test() ->
    application:set_env(erllama, ram_tier_budget, 0),
    try
        with_model(#{}, #{tier => ram, tier_srv => erllama_cache_ram}, fun(_Cfg) ->
            Before = erllama_cache:get_counters(),
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 4}
            ),
            {ok, R2} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 4}
            ),
            ?assertEqual(cold, maps:get(cache_hit_kind, R2)),
            After = erllama_cache:get_counters(),
            ?assert(maps:get(saves_dropped, After) > maps:get(saves_dropped, Before)),
            ?assertEqual(0, erllama_cache_ram:size_bytes())
        end)
    after
        application:unset_env(erllama, ram_tier_budget)
    end.

warm_exact_primer_failure_falls_back_cold_test() ->
    %% A recurrent-style backend refuses the exact-hit primer's
    %% 1-token seq_rm: the admission must fall back to cold (full
    %% seq clear + full prefill) and bump restore_failed instead of
    %% duplicating the last prompt token.
    with_model(#{}, #{fail_seq_rm_last => true}, fun(Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        {ok, _R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        {ok, _} = wait_for_key(key_for_tokens(Tokens, Cfg), 1000),
        ok = erllama_model_stub:reset_seq_rm_last_calls(),
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        ?assertEqual(cold, maps:get(cache_hit_kind, R2)),
        ?assertEqual(0, maps:get(read, maps:get(cache_delta, R2))),
        %% The primer was attempted before the fallback.
        ?assertMatch([_ | _], erllama_model_stub:seq_rm_last_calls()),
        ?assertEqual(1, erllama_cache_counters:get(?C_RESTORE_FAILED))
    end).

warm_unpack_failure_falls_back_cold_test() ->
    %% A failed state restore (kv_unpack error) must not crash the
    %% model process: the row is treated as a miss, restore_failed is
    %% bumped, and the admission goes cold.
    with_model(#{}, #{fail_kv_unpack => true}, fun(Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        {ok, _R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        {ok, _} = wait_for_key(key_for_tokens(Tokens, Cfg), 1000),
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        ?assertEqual(cold, maps:get(cache_hit_kind, R2)),
        ?assert(erllama_cache_counters:get(?C_RESTORE_FAILED) >= 1),
        %% The model process survived the failed restore.
        ?assertMatch(
            {ok, _},
            erllama_model:complete(<<"test_model">>, long_prompt(), #{response_tokens => 1})
        )
    end).

unrestorable_row_is_replaced_test() ->
    %% A row whose payload fails to restore is dropped, so the cold
    %% run that follows republishes it instead of having its save
    %% refused as already_present. Left in place, every later request
    %% for the prompt would fail the restore again.
    with_model(#{}, #{fail_kv_unpack => true}, fun(Cfg) ->
        Key = key_for_tokens(prompt_tokens(long_prompt()), Cfg),
        {ok, _R1} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        {ok, _} = wait_for_key(Key, 1000),
        Before = erllama_cache:get_counters(),
        {ok, R2} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        ?assertEqual(cold, maps:get(cache_hit_kind, R2)),
        {ok, _} = wait_for_key(Key, 1000),
        After = erllama_cache:get_counters(),
        Delta = fun(K) -> maps:get(K, After) - maps:get(K, Before) end,
        ?assert(Delta(restore_failed) >= 1),
        %% Every failed restore dropped its row.
        ?assertEqual(Delta(restore_failed), Delta(evictions)),
        ?assert(Delta(saves_cold) >= 1),
        %% The row under Key is the one the second run wrote: the old
        %% row was checked out (hit count >= 1), a fresh row starts at 0.
        {ok, Row} = erllama_cache_meta_srv:dump(Key),
        ?assertEqual(0, element(?POS_HITS, Row))
    end).

warm_partial_hit_prefills_suffix_without_primer_test() ->
    %% A partial hit resumes on freshly unpacked KV that holds exactly
    %% the checkpoint prefix; prefilling the suffix regenerates the
    %% logits, so no seq_rm primer must run (recurrent models refuse
    %% it, and it costs one redundant re-decoded token elsewhere).
    with_model(#{}, fun(_Cfg) ->
        Prefix = prompt_tokens(long_prompt()),
        Suffix = prompt_tokens(short_prompt()),
        {ok, #{finish_key := PrefixKey}} =
            erllama_model:prefill_only(<<"test_model">>, Prefix),
        {ok, _} = wait_for_key(PrefixKey, 1000),
        ok = erllama_model_stub:reset_seq_rm_last_calls(),
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            Prefix ++ Suffix,
            #{response_tokens => 2},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(partial, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(length(Prefix), maps:get(read, maps:get(cache_delta, Stats))),
        ?assertEqual([], erllama_model_stub:seq_rm_last_calls()),
        ?assertEqual(0, erllama_cache_counters:get(?C_RESTORE_FAILED))
    end).

complete_cache_delta_finish_suppressed_test() ->
    with_model(#{min_tokens => 10_000}, fun(_Cfg) ->
        {ok, Result} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        Delta = maps:get(cache_delta, Result),
        ?assertEqual(0, maps:get(read, Delta)),
        ?assertEqual(0, maps:get(created, Delta))
    end).

prefill_only_cache_delta_test() ->
    with_model(#{}, fun(_Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        {ok, Result} = erllama_model:prefill_only(<<"test_model">>, Tokens),
        Delta = maps:get(cache_delta, Result),
        ?assertEqual(0, maps:get(read, Delta)),
        ?assertEqual(length(Tokens), maps:get(created, Delta))
    end).

prefill_only_returns_finish_key_and_warm_resumes_test() ->
    with_model(#{}, fun(Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        {ok, #{
            context_tokens := Ctx,
            committed_tokens := N,
            finish_key := FinishKey,
            cache_hit_kind := HitKind
        }} = erllama_model:prefill_only(<<"test_model">>, Tokens),
        ?assertEqual(Tokens, Ctx),
        ?assertEqual(length(Tokens), N),
        ?assertEqual(cold, HitKind),
        ?assertEqual(key_for_tokens(Tokens, Cfg), FinishKey),
        ?assertMatch({ok, _Row}, wait_for_key(FinishKey, 1000)),
        %% Now resume from FinishKey; the cache should report exact hit.
        {ok, #{cache_hit_kind := exact}} =
            erllama_model:complete(
                <<"test_model">>, long_prompt(), #{
                    parent_key => FinishKey,
                    response_tokens => 2
                }
            )
    end).

prefill_only_with_parent_key_chains_warm_contexts_test() ->
    %% Warm a prefix via prefill_only/2, then extend it via
    %% prefill_only/3 with parent_key. The second call takes the
    %% session-resume path (cache_hit_kind = partial), prefilling only
    %% the suffix. The byte boundary lands on a token boundary of the
    %% extended prompt (Prefix's rendered bytes are a clean prefix), so
    %% resume stays token-exact: the rejoined context is the original
    %% Extended and a fresh finish_key for the prefix-plus-suffix row.
    with_model(#{}, fun(Cfg) ->
        Prefix = prompt_tokens(long_prompt()),
        Suffix = prompt_tokens(short_prompt()),
        Extended = Prefix ++ Suffix,
        {ok, #{finish_key := PrefixKey}} =
            erllama_model:prefill_only(<<"test_model">>, Prefix),
        ?assertEqual(key_for_tokens(Prefix, Cfg), PrefixKey),
        {ok, _} = wait_for_key(PrefixKey, 1000),
        {ok, #{
            cache_hit_kind := Kind,
            context_tokens := ExtCtx,
            committed_tokens := ExtN,
            finish_key := ExtendedKey,
            cache_delta := #{read := Read, created := Created}
        }} = erllama_model:prefill_only(
            <<"test_model">>, Extended, #{parent_key => PrefixKey}
        ),
        %% Session resume from parent_key is reported as `partial`
        %% (only a prefix of the prompt was in cache); only an
        %% identical prompt produces `exact`.
        ?assertEqual(partial, Kind),
        ?assertEqual(Extended, ExtCtx),
        ?assertEqual(length(Extended), ExtN),
        ?assertEqual(key_for_tokens(Extended, Cfg), ExtendedKey),
        %% Read = checkpoint prefix length restored from cache;
        %% Created = the suffix tokens added by this call.
        ?assertEqual(length(Prefix), Read),
        ?assertEqual(length(Suffix), Created)
    end).

%% =============================================================================
%% sticky-seq (session_id) admission
%% =============================================================================

%% Two first turns of one new session in flight at once each take a
%% sequence. When both finish the session keeps one pin and the other
%% sequence returns to the pool: none is lost until unload.
concurrent_first_turns_of_a_session_keep_every_seq_test_() ->
    {timeout, 30, fun() ->
        SessionId = make_ref(),
        with_model(
            #{},
            #{context_opts => #{n_seq_max => 2}, step_delay_ms => 20},
            fun(_Cfg) ->
                Opts = #{response_tokens => 3, session_id => SessionId},
                {ok, A} = erllama_model:infer(
                    <<"test_model">>, prompt_tokens(long_prompt()), Opts, self()
                ),
                {ok, B} = erllama_model:infer(
                    <<"test_model">>, prompt_tokens(<<"another first turn">>), Opts, self()
                ),
                _ = drain_done(A, 5000),
                _ = drain_done(B, 5000),
                Info = erllama_model:model_info(<<"test_model">>),
                ?assertEqual(
                    {2, 1},
                    {
                        maps:get(available_seqs, Info) + maps:get(pinned_idle_seqs, Info),
                        maps:get(pinned_idle_seqs, Info)
                    }
                ),
                ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId)),
                ?assertEqual(
                    2, maps:get(available_seqs, erllama_model:model_info(<<"test_model">>))
                )
            end
        )
    end}.

sticky_seq_continues_on_same_session_test() ->
    %% Two requests with the same session_id. The second sees
    %% cache_hit_kind = sticky: the stored prefix is taken from
    %% live KV (no warm-restore) and only the new suffix runs
    %% through the prefill pipeline.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        NewSuffix = prompt_tokens(<<"continue please">>),
        FullTokens = Turn1Tokens ++ NewSuffix,
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            FullTokens,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(sticky, maps:get(cache_hit_kind, Stats)),
        Delta = maps:get(cache_delta, Stats),
        ?assertEqual(length(Turn1Tokens), maps:get(read, Delta)),
        ?assert(maps:get(created, Delta) >= length(NewSuffix)),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId)),
        %% Idempotent: a second end_session on the same id is a no-op.
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

sticky_partial_reuses_common_prefix_on_divergence_test() ->
    %% Same session, but turn 2 is NOT a strict extension of turn 1's
    %% committed tokens (re-render / mid-history edit). The engine reuses
    %% the longest common prefix of the pinned seq's live KV
    %% (cache_hit_kind = partial) instead of admitting cold.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        ok = erllama_model_stub:reset_seq_rm_last_calls(),
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        L = length(Turn1Tokens) - 2,
        Shared = lists:sublist(Turn1Tokens, L),
        Divergent = prompt_tokens(<<"a completely different tail here now">>),
        FullTokens = Shared ++ Divergent,
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            FullTokens,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(partial, maps:get(cache_hit_kind, Stats)),
        Delta = maps:get(cache_delta, Stats),
        ?assertEqual(L, maps:get(read, Delta)),
        %% The stale tail [L, inf) was trimmed (seq_rm_last carries the
        %% kept token count, so the recorded N is L + 1) and the
        %% divergent suffix prefilled directly - no [L-1, inf) primer.
        Calls = erllama_model_stub:seq_rm_last_calls(),
        ?assert(lists:any(fun({_SeqId, N}) -> N =:= L + 1 end, Calls))
    end).

sticky_partial_prompt_prefix_of_stored_runs_primer_test() ->
    %% Turn 2's prompt is a strict PREFIX of turn 1's committed tokens:
    %% no suffix to prefill, so the engine trims [L-1, inf) and
    %% re-prefills cell L-1 to regenerate logits (primer path).
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        L = length(Turn1Tokens) - 2,
        Shorter = lists:sublist(Turn1Tokens, L),
        ok = erllama_model_stub:reset_seq_rm_last_calls(),
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            Shorter,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(partial, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(L, maps:get(read, maps:get(cache_delta, Stats))),
        %% Primer trim: [L-1, inf) removed, so the recorded N is L.
        Calls = erllama_model_stub:seq_rm_last_calls(),
        ?assert(lists:any(fun({_SeqId, N}) -> N =:= L end, Calls))
    end).

sticky_partial_trim_failure_falls_back_cold_test() ->
    %% A recurrent-style backend refuses the partial trim: the sticky
    %% partial admission must fall back to a cold admit (full seq
    %% clear) and bump restore_failed, not corrupt the seq.
    SessionId = make_ref(),
    with_model(#{}, #{fail_seq_rm_last => true}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        Shared = lists:sublist(Turn1Tokens, length(Turn1Tokens) - 2),
        Divergent = prompt_tokens(<<"a completely different tail here now">>),
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            Shared ++ Divergent,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(cold, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(0, maps:get(read, maps:get(cache_delta, Stats))),
        ?assertEqual(1, erllama_cache_counters:get(?C_RESTORE_FAILED))
    end).

sticky_partial_below_floor_admits_cold_test() ->
    %% A common prefix shorter than max(1, min_tokens) is not worth a
    %% partial reuse: fall back to a full cold admit (which clears the
    %% pinned stale KV).
    SessionId = make_ref(),
    with_model(#{min_tokens => 8}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 2, session_id => SessionId}
        ),
        Shared = lists:sublist(prompt_tokens(long_prompt()), 2),
        Divergent = prompt_tokens(<<"zzz yyy xxx www different entirely">>),
        FullTokens = Shared ++ Divergent,
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            FullTokens,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(cold, maps:get(cache_hit_kind, Stats))
    end).

%% =============================================================================
%% fork_session
%% =============================================================================

fork_session_continues_on_both_branches_test() ->
    with_model(#{}, #{context_opts => #{n_seq_max => 2}}, fun(_Cfg) ->
        ok = erllama_model_stub:reset_seq_cp_calls(),
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => a}
        ),
        Turn1 = prompt_tokens(long_prompt()) ++ Gen1,
        ok = erllama_model:fork_session(<<"test_model">>, a, b),
        ?assertMatch([{_, _}], erllama_model_stub:seq_cp_calls()),
        %% The fork continues the stored transcript: sticky hit with
        %% the full stored prefix read from live KV.
        SufB = prompt_tokens(<<"branch b suffix">>),
        {ok, RefB} = erllama_model:infer(
            <<"test_model">>, Turn1 ++ SufB, #{response_tokens => 2, session_id => b}, self()
        ),
        StatsB = drain_done(RefB, 5000),
        ?assertEqual(sticky, maps:get(cache_hit_kind, StatsB)),
        ?assertEqual(length(Turn1), maps:get(read, maps:get(cache_delta, StatsB))),
        %% The source session is untouched and continues too.
        SufA = prompt_tokens(<<"branch a suffix">>),
        {ok, RefA} = erllama_model:infer(
            <<"test_model">>, Turn1 ++ SufA, #{response_tokens => 2, session_id => a}, self()
        ),
        StatsA = drain_done(RefA, 5000),
        ?assertEqual(sticky, maps:get(cache_hit_kind, StatsA)),
        ?assertEqual(length(Turn1), maps:get(read, maps:get(cache_delta, StatsA)))
    end).

fork_session_error_paths_test() ->
    with_model(#{}, #{context_opts => #{n_seq_max => 2}}, fun(_Cfg) ->
        ?assertEqual(
            {error, no_session},
            erllama_model:fork_session(<<"test_model">>, nope, b)
        ),
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => a}
        ),
        %% Forking onto an existing session id (the source itself
        %% included) is rejected.
        ?assertEqual(
            {error, session_exists},
            erllama_model:fork_session(<<"test_model">>, a, a)
        )
    end).

fork_session_busy_source_test() ->
    with_model(
        #{},
        #{context_opts => #{n_seq_max => 2}, step_delay_ms => 50},
        fun(_Cfg) ->
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => a}
            ),
            Turn1 = prompt_tokens(long_prompt()),
            {ok, Ref} = erllama_model:infer(
                <<"test_model">>,
                Turn1 ++ prompt_tokens(<<"more">>),
                #{response_tokens => 4, session_id => a},
                self()
            ),
            %% The source seq is in flight: fork must refuse.
            ?assertEqual(
                {error, sticky_busy},
                erllama_model:fork_session(<<"test_model">>, a, b)
            ),
            _ = drain_done(Ref, 5000)
        end
    ).

fork_session_capacity_test() ->
    %% n_seq_max = 1: the only seq is pinned by the source, and the
    %% source is never reclaimed, so fork reports capacity.
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => a}
        ),
        ?assertEqual(
            {error, seq_capacity},
            erllama_model:fork_session(<<"test_model">>, a, b)
        )
    end).

fork_session_reclaims_other_pin_not_source_test() ->
    %% Pool exhausted by two pinned sessions; the fork reclaims the
    %% LRU idle pin but never its own source, even when the source is
    %% the older pin.
    with_model(#{}, #{context_opts => #{n_seq_max => 2}}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => a}
        ),
        {ok, _} = erllama_model:complete(
            <<"test_model">>,
            <<"another prompt entirely for session c">>,
            #{response_tokens => 2, session_id => c}
        ),
        %% Source `a` is the LRU pin; reclaim must evict `c`.
        ok = erllama_model:fork_session(<<"test_model">>, a, b),
        Info = erllama_model:model_info(<<"test_model">>),
        ?assertEqual(0, maps:get(available_seqs, Info)),
        %% `c` was evicted; `a` and `b` remain.
        ?assertEqual(
            {error, no_session},
            erllama_model:fork_session(<<"test_model">>, c, d)
        )
    end).

fork_session_copy_failure_returns_seq_test() ->
    with_model(
        #{},
        #{context_opts => #{n_seq_max => 2}, fail_seq_cp => true},
        fun(_Cfg) ->
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => a}
            ),
            Before = maps:get(available_seqs, erllama_model:model_info(<<"test_model">>)),
            ?assertEqual(
                {error, seq_cp_failed},
                erllama_model:fork_session(<<"test_model">>, a, b)
            ),
            After = maps:get(available_seqs, erllama_model:model_info(<<"test_model">>)),
            %% The allocated seq went back to the pool.
            ?assertEqual(Before, After),
            ?assertEqual(
                {error, no_session},
                erllama_model:fork_session(<<"test_model">>, b, c)
            )
        end
    ).

sticky_seq_does_not_affect_non_session_callers_test() ->
    %% Sessions only kick in when session_id is set; callers that
    %% omit it see the existing one-shot path bit-identically.
    with_model(#{}, fun(_Cfg) ->
        {ok, #{cache_hit_kind := HitKind1}} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{response_tokens => 2}
        ),
        ?assert(HitKind1 =:= cold orelse HitKind1 =:= exact)
    end).

end_session_unknown_is_noop_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, make_ref()))
    end).

%% available_seqs reflects the live free-list head. With n_seq_max=1
%% (the default in with_model/2), a single in-flight infer drives it
%% to 0 and a cancel restores it to 1.
model_info_available_seqs_decrements_with_inflight_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            Info0 = erllama_model:model_info(<<"test_model">>),
            ?assertEqual(1, maps:get(available_seqs, Info0)),
            {ok, Ref} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 10000},
                self()
            ),
            %% Wait for first token so we know the seq has been taken
            %% off the idle list and is in req_table.
            receive
                {erllama, Ref, {token, _}} -> ok;
                {erllama, Ref, {token_id, _}} -> ok
            after 2000 -> erlang:error(no_first_token)
            end,
            Info1 = erllama_model:model_info(<<"test_model">>),
            ?assertEqual(0, maps:get(available_seqs, Info1)),
            ok = erllama_model:cancel(Ref),
            receive
                {erllama, Ref, {done, _}} -> ok
            after 5000 -> erlang:error(timeout_drain)
            end,
            Info2 = erllama_model:model_info(<<"test_model">>),
            ?assertEqual(1, maps:get(available_seqs, Info2))
        end)
    end}.

%% An embedding decodes on the context requests generate on: refused
%% while one is in flight, served once it ends.
embed_is_busy_while_a_request_generates_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, #{step_delay_ms => 50}, fun(_Cfg) ->
            {ok, Ref} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 1000},
                self()
            ),
            wait_first_token(Ref),
            ?assertEqual({error, busy}, erllama_model:embed(<<"test_model">>, [1, 2, 3])),
            ?assertEqual({error, busy}, erllama_model:embed_batch(<<"test_model">>, [[1, 2, 3]])),
            ok = erllama_model:cancel(Ref),
            receive
                {erllama, Ref, {done, _}} -> ok
            after 5000 -> erlang:error(timeout_drain)
            end,
            ?assertMatch({ok, [_ | _]}, erllama_model:embed(<<"test_model">>, [1, 2, 3]))
        end)
    end}.

reset_session_unknown_returns_not_found_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual(
            {ok, not_found},
            erllama:reset_session(<<"test_model">>, make_ref())
        )
    end).

reset_session_idle_session_returns_recovered_test() ->
    %% Pin a session with a completed turn so session_seq holds the
    %% mapping but req_table is empty. reset_session must reclaim
    %% the seq cleanly and the next session lookup must miss.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 2, session_id => SessionId}
        ),
        ?assertEqual(
            {ok, recovered},
            erllama:reset_session(<<"test_model">>, SessionId)
        ),
        %% Second call: session has been dropped, so not_found.
        ?assertEqual(
            {ok, not_found},
            erllama:reset_session(<<"test_model">>, SessionId)
        )
    end).

reset_session_in_flight_signals_caller_and_recovers_test() ->
    %% Mirror the wedge: a streaming infer is in req_table when the
    %% recovery call arrives. The caller must be signalled with
    %% {erllama, Ref, {error, engine_reset}}, the seq must return to
    %% idle, and a fresh infer on the same session_id must admit.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        NewSuffix = prompt_tokens(<<"continue please">>),
        Turn2Tokens = Turn1Tokens ++ NewSuffix,
        {ok, Ref1} = erllama_model:infer(
            <<"test_model">>,
            Turn2Tokens,
            #{response_tokens => 10000, session_id => SessionId},
            self()
        ),
        %% Wait for the first token so we know the seq is in req_table.
        receive
            {erllama, Ref1, {token, _}} -> ok;
            {erllama, Ref1, {token_id, _}} -> ok
        after 2000 -> erlang:error(no_first_token)
        end,
        ?assertEqual(
            {ok, recovered},
            erllama:reset_session(<<"test_model">>, SessionId)
        ),
        receive
            {erllama, Ref1, {error, engine_reset}} -> ok
        after 2000 -> erlang:error(no_engine_reset)
        end,
        %% Drain any tokens emitted between the reset call and the
        %% reset taking effect; they're harmless.
        drain_stream_messages(Ref1),
        %% Seq returned to idle pool: a fresh infer on the same
        %% session_id admits without sticky_busy and without queueing.
        {ok, Ref2} = erllama_model:infer(
            <<"test_model">>,
            Turn2Tokens,
            #{response_tokens => 2, session_id => SessionId},
            self()
        ),
        _Stats = drain_done(Ref2, 5000),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

drain_stream_messages(Ref) ->
    receive
        {erllama, Ref, {token, _}} -> drain_stream_messages(Ref);
        {erllama, Ref, {token_id, _}} -> drain_stream_messages(Ref);
        {erllama, Ref, {thinking_end, _}} -> drain_stream_messages(Ref);
        {erllama_tool_call_end, Ref, _} -> drain_stream_messages(Ref);
        {erllama, Ref, {done, _}} -> drain_stream_messages(Ref);
        {erllama, Ref, {error, _}} -> drain_stream_messages(Ref)
    after 50 -> ok
    end.

%% Drain a stream collecting the {erllama, _, {token_id, _}} ids in
%% order; returns {Stats, CollectedIds} at the done message.
drain_done_collecting_ids(Ref, TimeoutMs) ->
    drain_done_collecting_ids(Ref, TimeoutMs, []).

drain_done_collecting_ids(Ref, TimeoutMs, Acc) ->
    receive
        {erllama, Ref, {done, Stats}} ->
            {Stats, lists:reverse(Acc)};
        {erllama, Ref, {token_id, Id}} ->
            drain_done_collecting_ids(Ref, TimeoutMs, [Id | Acc]);
        {erllama, Ref, {token, _}} ->
            drain_done_collecting_ids(Ref, TimeoutMs, Acc);
        {erllama, Ref, {thinking_end, _}} ->
            drain_done_collecting_ids(Ref, TimeoutMs, Acc);
        {erllama_tool_call_end, Ref, _} ->
            drain_done_collecting_ids(Ref, TimeoutMs, Acc)
    after TimeoutMs ->
        erlang:error({timeout, drain_done_collecting_ids})
    end.

%% #3: the erllama_done Stats map carries the exact generated token
%% ids, in order, matching the {erllama, _, {token_id, _}} stream.
infer_stats_carries_generated_token_ids_test() ->
    with_model(#{}, fun(_Cfg) ->
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>,
            prompt_tokens(long_prompt()),
            #{response_tokens => 4},
            self()
        ),
        {Stats, StreamedIds} = drain_done_collecting_ids(Ref, 5000),
        Generated = maps:get(generated, Stats),
        ?assert(is_list(Generated)),
        ?assertEqual(length(Generated), maps:get(completion_tokens, Stats)),
        ?assertEqual(StreamedIds, Generated)
    end).

%% #5: on_full => error fails fast with {error, seq_capacity} when no
%% seq is free, instead of blocking. Default still queues.
admit_on_full_error_returns_seq_capacity_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            %% Take the only seq (n_seq_max defaults to 1) with a
            %% long-running streaming infer.
            {ok, Ref1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 10000},
                self()
            ),
            receive
                {erllama, Ref1, {token, _}} -> ok;
                {erllama, Ref1, {token_id, _}} -> ok
            after 2000 -> erlang:error(no_first_token)
            end,
            %% Second admit with on_full => error must fail fast.
            ?assertEqual(
                {error, seq_capacity},
                erllama_model:complete(
                    <<"test_model">>,
                    long_prompt(),
                    #{response_tokens => 2, on_full => error}
                )
            ),
            ok = erllama_model:cancel(Ref1),
            receive
                {erllama, Ref1, {done, _}} -> ok
            after 5000 -> erlang:error(timeout_drain)
            end,
            drain_stream_messages(Ref1)
        end)
    end}.

%% #5: default on_full (block) still queues — the second admit
%% completes once the first frees its seq.
admit_default_blocks_and_queues_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            {ok, Ref1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 10000},
                self()
            ),
            receive
                {erllama, Ref1, {token, _}} -> ok;
                {erllama, Ref1, {token_id, _}} -> ok
            after 2000 -> erlang:error(no_first_token)
            end,
            %% Queue a second infer (default block) from a helper proc
            %% so we don't deadlock the test process on gen_statem:call.
            Parent = self(),
            _ = spawn(fun() ->
                R = erllama_model:infer(
                    <<"test_model">>,
                    prompt_tokens(long_prompt()),
                    #{response_tokens => 2},
                    Parent
                ),
                Parent ! {second_admit, R}
            end),
            %% Free the first seq so the queued admit dispatches.
            ok = erllama_model:cancel(Ref1),
            receive
                {second_admit, {ok, Ref2}} ->
                    _ = drain_stream_messages(Ref2),
                    ok;
                {second_admit, Other} ->
                    erlang:error({unexpected_admit, Other})
            after 5000 -> erlang:error(queued_admit_never_dispatched)
            end,
            drain_stream_messages(Ref1)
        end)
    end}.

%% =============================================================================
%% Idle sticky-seq pin reclamation under capacity pressure
%% =============================================================================

wait_first_token(Ref) ->
    receive
        {erllama, Ref, {token, _}} -> ok;
        {erllama, Ref, {token_id, _}} -> ok
    after 2000 -> erlang:error(no_first_token)
    end.

%% A full pool of IDLE pins must not lock out a new session: the
%% least-recently-used idle pin is reclaimed so the new session admits,
%% instead of a permanent {error, seq_capacity}.
reclaim_lru_idle_pin_admits_new_session_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, #{context_opts => #{n_seq_max => 2, n_batch => 64}}, fun(_Cfg) ->
            A = make_ref(),
            B = make_ref(),
            C = make_ref(),
            %% Pin two sessions with completed turns (A pinned before B).
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => A}
            ),
            {ok, _} = erllama_model:complete(
                <<"test_model">>, long_prompt(), #{response_tokens => 2, session_id => B}
            ),
            %% Pool full (n_seq_max=2). A third session with on_full=error must
            %% reclaim the LRU idle pin (A) and SUCCEED, not seq_capacity.
            ?assertMatch(
                {ok, _},
                erllama_model:complete(
                    <<"test_model">>,
                    long_prompt(),
                    #{response_tokens => 2, session_id => C, on_full => error}
                )
            ),
            %% Black-box (the #data{} is private): A (LRU) was reclaimed, B kept.
            ?assertEqual({ok, not_found}, erllama:reset_session(<<"test_model">>, A)),
            ?assertEqual({ok, recovered}, erllama:reset_session(<<"test_model">>, B))
        end)
    end}.

%% When every seq is genuinely in flight (no idle pin to reclaim), a new
%% on_full=error admit still fails fast with seq_capacity.
reclaim_skips_in_flight_seqs_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, #{context_opts => #{n_seq_max => 2, n_batch => 64}}, fun(_Cfg) ->
            {ok, R1} = erllama_model:infer(
                <<"test_model">>, prompt_tokens(long_prompt()), #{response_tokens => 10000}, self()
            ),
            wait_first_token(R1),
            {ok, R2} = erllama_model:infer(
                <<"test_model">>, prompt_tokens(long_prompt()), #{response_tokens => 10000}, self()
            ),
            wait_first_token(R2),
            ?assertEqual(
                {error, seq_capacity},
                erllama_model:complete(
                    <<"test_model">>, long_prompt(), #{response_tokens => 2, on_full => error}
                )
            ),
            ok = erllama_model:cancel(R1),
            ok = erllama_model:cancel(R2),
            _ = drain_stream_messages(R1),
            _ = drain_stream_messages(R2)
        end)
    end}.

%% A request queued (block) while all seqs are active is dispatched once
%% an active sticky request finishes and PINS its seq: the dispatcher
%% reclaims the idle pin instead of parking the queued caller forever.
queued_block_request_dispatched_after_pin_reclaim_test_() ->
    {timeout, 30, fun() ->
        %% n_seq_max defaults to 1: one seq, occupied by a sticky request.
        with_model(#{}, fun(_Cfg) ->
            S1 = make_ref(),
            {ok, R1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 10, session_id => S1},
                self()
            ),
            wait_first_token(R1),
            %% Queue a non-sticky block request from a helper proc (it parks
            %% on gen_statem:call until dispatched). R1 holds the only seq, so
            %% it queues with no idle pin available at enqueue time.
            Parent = self(),
            _ = spawn(fun() ->
                R = erllama_model:infer(
                    <<"test_model">>,
                    prompt_tokens(long_prompt()),
                    #{response_tokens => 2},
                    Parent
                ),
                Parent ! {second_admit, R}
            end),
            %% R1 finishes its 10 tokens and PINS S1 (idle pin); the dispatch
            %% path must reclaim it for the queued caller.
            _ = drain_stream_messages(R1),
            receive
                {second_admit, {ok, Ref2}} ->
                    _ = drain_stream_messages(Ref2),
                    ok;
                {second_admit, Other} ->
                    erlang:error({unexpected_admit, Other})
            after 5000 -> erlang:error(queued_request_never_dispatched)
            end
        end)
    end}.

%% =============================================================================
%% #1: bounded/interruptible decode + in-place recovery
%% =============================================================================

%% A wedged/aborted decode (forced via the stub) recovers the context
%% in place: the in-flight caller is failed, the gen_statem stays
%% alive (no supervisor restart), and a fresh infer admits and runs.
decode_timeout_recovers_in_place_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            Pid = erllama_registry:whereis_name(<<"test_model">>),
            ok = erllama_model_stub:wedge_next_step(decode_timeout),
            {ok, Ref1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 4},
                self()
            ),
            %% The bare reason, wrapped once.
            receive
                {erllama, Ref1, {error, Reason}} -> ?assertEqual(decode_timeout, Reason)
            after 5000 -> erlang:error(no_error_on_wedge)
            end,
            %% Same gen_statem pid: recovered in place, not restarted.
            ?assertEqual(Pid, erllama_registry:whereis_name(<<"test_model">>)),
            ?assertEqual(idle, erllama_model:status(<<"test_model">>)),
            %% Fresh infer works (wedge already consumed by the stub).
            {ok, Ref2} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 2},
                self()
            ),
            _ = drain_done(Ref2, 5000),
            ?assertEqual(idle, erllama_model:status(<<"test_model">>))
        end)
    end}.

%% A hard llama_decode failure (e.g. "no KV slot" from an over-long
%% prompt) recovers in place like a timeout, rather than crash-looping
%% the model.
decode_failed_recovers_in_place_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            Pid = erllama_registry:whereis_name(<<"test_model">>),
            ok = erllama_model_stub:wedge_next_step({decode_failed, 1}),
            {ok, Ref1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 4},
                self()
            ),
            receive
                {erllama, Ref1, {error, Reason}} -> ?assertEqual({decode_failed, 1}, Reason)
            after 5000 -> erlang:error(no_error_on_decode_failed)
            end,
            %% Same pid: recovered in place, not restarted.
            ?assertEqual(Pid, erllama_registry:whereis_name(<<"test_model">>)),
            ?assertEqual(idle, erllama_model:status(<<"test_model">>)),
            {ok, Ref2} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 2},
                self()
            ),
            _ = drain_done(Ref2, 5000),
            ?assertEqual(idle, erllama_model:status(<<"test_model">>))
        end)
    end}.

%% A synchronous complete/3 caller in flight when the decode fails must
%% get an {error,_} reply. Recovery keeps the gen_statem alive, so without
%% the notify_failure/2 sync-reply fix the call would hang to its timeout.
decode_failed_sync_caller_replies_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            ok = erllama_model_stub:wedge_next_step({decode_failed, 1}),
            ?assertEqual(
                {error, {decode_failed, 1}},
                erllama_model:complete(
                    <<"test_model">>, long_prompt(), #{response_tokens => 4}
                )
            ),
            ?assertEqual(idle, erllama_model:status(<<"test_model">>))
        end)
    end}.

%% A decode timeout reaches a synchronous caller as {error,
%% decode_timeout}, and the recovered model completes the next request.
decode_timeout_sync_caller_gets_the_reason_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            ok = erllama_model_stub:wedge_next_step(decode_timeout),
            ?assertEqual(
                {error, decode_timeout},
                erllama_model:complete(
                    <<"test_model">>, long_prompt(), #{response_tokens => 4}
                )
            ),
            ?assertMatch(
                {ok, #{generated := [_, _]}},
                erllama_model:complete(
                    <<"test_model">>, long_prompt(), #{response_tokens => 2}
                )
            )
        end)
    end}.

%% A caller queued behind the only sequence when the decode times out
%% gets the same {error, decode_timeout} as the request in flight, and
%% the recovered model then serves a new request.
decode_timeout_fails_queued_admission_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, #{step_delay_ms => 50}, fun(_Cfg) ->
            {ok, R1} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 1000},
                self()
            ),
            wait_first_token(R1),
            Parent = self(),
            _ = spawn(fun() ->
                Parent !
                    {queued,
                        erllama_model:complete(
                            <<"test_model">>, long_prompt(), #{response_tokens => 2}
                        )}
            end),
            ok = wait_pending(<<"test_model">>, 1, 5000),
            ok = erllama_model_stub:wedge_next_step(decode_timeout),
            receive
                {erllama, R1, {error, Reason}} -> ?assertEqual(decode_timeout, Reason)
            after 5000 -> erlang:error(no_error_on_wedge)
            end,
            receive
                {queued, Queued} -> ?assertEqual({error, decode_timeout}, Queued)
            after 5000 -> erlang:error(queued_caller_not_failed)
            end,
            _ = drain_stream_messages(R1),
            ?assertMatch(
                {ok, #{generated := [_, _]}},
                erllama_model:complete(
                    <<"test_model">>, long_prompt(), #{response_tokens => 2}
                )
            )
        end)
    end}.

wait_pending(Model, N, Timeout) when Timeout =< 0 ->
    {timeout, N, erllama:pending_len(Model)};
wait_pending(Model, N, Timeout) ->
    case erllama:pending_len(Model) of
        {ok, N} ->
            ok;
        _ ->
            timer:sleep(10),
            wait_pending(Model, N, Timeout - 10)
    end.

%% Recovery clears sticky sessions: after a wedge the seq pool is fully
%% available again and the old session is gone.
recover_in_place_clears_sessions_test_() ->
    {timeout, 30, fun() ->
        SessionId = make_ref(),
        with_model(#{}, fun(_Cfg) ->
            {ok, _} = erllama_model:complete(
                <<"test_model">>,
                long_prompt(),
                #{response_tokens => 2, session_id => SessionId}
            ),
            Info0 = erllama_model:model_info(<<"test_model">>),
            ?assertEqual(0, maps:get(available_seqs, Info0)),
            ok = erllama_model_stub:wedge_next_step(decode_aborted),
            {ok, Ref} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()) ++ prompt_tokens(<<"more">>),
                #{response_tokens => 2, session_id => SessionId},
                self()
            ),
            receive
                {erllama, Ref, {error, _}} -> ok
            after 5000 -> erlang:error(no_error_on_wedge)
            end,
            Info1 = erllama_model:model_info(<<"test_model">>),
            ?assertEqual(
                maps:get(n_seq_max, Info1), maps:get(available_seqs, Info1)
            ),
            ?assertEqual(
                {ok, not_found},
                erllama:reset_session(<<"test_model">>, SessionId)
            )
        end)
    end}.

%% cancel/1 on an in-flight request lands within a bounded time and the
%% caller receives a terminal message.
cancel_bounded_test_() ->
    {timeout, 30, fun() ->
        with_model(#{}, fun(_Cfg) ->
            {ok, Ref} = erllama_model:infer(
                <<"test_model">>,
                prompt_tokens(long_prompt()),
                #{response_tokens => 10000},
                self()
            ),
            receive
                {erllama, Ref, {token, _}} -> ok;
                {erllama, Ref, {token_id, _}} -> ok
            after 2000 -> erlang:error(no_first_token)
            end,
            ok = erllama_model:cancel(Ref),
            receive
                {erllama, Ref, {done, _}} -> ok;
                {erllama, Ref, {error, _}} -> ok
            after 5000 -> erlang:error(cancel_did_not_land)
            end,
            drain_stream_messages(Ref)
        end)
    end}.

%% =============================================================================
%% continue/3 — caller-asserted continuation on a pinned sticky session
%% =============================================================================

continue_extends_session_without_prefix_check_test() ->
    %% Turn 1 pins a session. Turn 2 calls continue/3 with a Suffix
    %% that has NO byte-for-byte relationship with what the chat
    %% template would have rendered — exactly the case where the
    %% sticky path in infer/4 would have evicted the seq. continue/3
    %% must accept the tail anyway, prefill it on the live KV, and
    %% report cache_hit_kind = continuation with the correct delta.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        %% Caller-asserted tail: deliberately not derivable from any
        %% re-rendering of the prior prompt + reply.
        Suffix = [12345, 67890, 11111],
        {ok, Ref} = erllama:continue(
            <<"test_model">>,
            Suffix,
            #{
                session_id => SessionId,
                to => self(),
                response_tokens => 2
            }
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(continuation, maps:get(cache_hit_kind, Stats)),
        Delta = maps:get(cache_delta, Stats),
        ?assertEqual(length(Turn1Tokens), maps:get(read, Delta)),
        ?assert(maps:get(created, Delta) >= length(Suffix)),
        %% prompt_tokens reflects the logical input (stored prefix +
        %% new tail), matching infer/4 semantics for HTTP-layer
        %% input-token reporting.
        ?assertEqual(
            length(Turn1Tokens) + length(Suffix),
            maps:get(prompt_tokens, Stats)
        ),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

%% expect_committed matching the session's stored tokens admits as
%% usual.
continue_with_matching_committed_admits_test() ->
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        {ok, Ref} = erllama:continue(
            <<"test_model">>,
            [12345, 67890],
            #{
                session_id => SessionId,
                to => self(),
                response_tokens => 2,
                expect_committed => Turn1Tokens
            }
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(continuation, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

%% A divergent expect_committed fails fast without prefilling and
%% leaves the session pinned so a follow-up continue still admits.
continue_with_wrong_committed_rejects_test() ->
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        Wrong = Turn1Tokens ++ [999999],
        Result = erllama:continue(
            <<"test_model">>,
            [12345],
            #{
                session_id => SessionId,
                to => self(),
                response_tokens => 2,
                expect_committed => Wrong
            }
        ),
        ?assertMatch({error, {transcript_mismatch, _}}, Result),
        {error, {transcript_mismatch, Detail}} = Result,
        ?assertEqual(length(Turn1Tokens), maps:get(stored_len, Detail)),
        ?assertEqual(length(Wrong), maps:get(expected_len, Detail)),
        ?assertEqual(length(Turn1Tokens), maps:get(diverge_at, Detail)),
        %% Seq not consumed: a follow-up continue without the guard
        %% still admits and completes.
        {ok, Ref} = erllama:continue(
            <<"test_model">>,
            [12345],
            #{session_id => SessionId, to => self(), response_tokens => 2}
        ),
        _ = drain_done(Ref, 5000),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

%% Without expect_committed the historical "trust the tail" path is
%% unchanged.
continue_without_committed_unchanged_test() ->
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        {ok, Ref} = erllama:continue(
            <<"test_model">>,
            [12345, 67890],
            #{session_id => SessionId, to => self(), response_tokens => 2}
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(continuation, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

continue_returns_no_session_for_unknown_session_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual(
            {error, no_session},
            erllama:continue(
                <<"test_model">>,
                [1, 2, 3],
                #{session_id => make_ref(), to => self()}
            )
        )
    end).

continue_returns_missing_option_when_session_id_missing_test() ->
    %% Opts must carry session_id explicitly. An Opts map without it
    %% is a malformed call; reject before reaching the gen_statem so
    %% a stray caller can't bounce off the model.
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual(
            {error, {missing_option, session_id}},
            erllama:continue(
                <<"test_model">>,
                [1, 2, 3],
                #{to => self()}
            )
        )
    end).

continue_returns_sticky_busy_when_seq_in_flight_test() ->
    %% Establish the session with a finished turn so session_seq is
    %% populated, then launch a long-running streaming infer that
    %% extends the stored prefix (so the sticky path keeps the
    %% session alive and the seq lands in req_table). The third
    %% call — continue/3 on the same session — must reject with
    %% sticky_busy without enqueueing.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, #{generated := Gen1}} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        Turn1Tokens = prompt_tokens(long_prompt()) ++ Gen1,
        NewSuffix = prompt_tokens(<<"continue please">>),
        Turn2Tokens = Turn1Tokens ++ NewSuffix,
        {ok, Ref1} = erllama_model:infer(
            <<"test_model">>,
            Turn2Tokens,
            #{response_tokens => 10000, session_id => SessionId},
            self()
        ),
        receive
            {erllama, Ref1, {token, _}} -> ok;
            {erllama, Ref1, {token_id, _}} -> ok
        after 2000 -> erlang:error(no_first_token)
        end,
        ?assertEqual(
            {error, sticky_busy},
            erllama:continue(
                <<"test_model">>,
                [99],
                #{session_id => SessionId, to => self()}
            )
        ),
        ok = erllama_model:cancel(Ref1),
        receive
            {erllama, Ref1, {done, _}} -> ok
        after 5000 -> erlang:error(timeout_drain)
        end,
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

continue_with_empty_suffix_generates_from_current_kv_test() ->
    %% Edge case: empty Suffix means prefill_cursor=undefined and
    %% generation runs immediately from the existing KV. The path
    %% must not blow up on `lists:nthtail` style assumptions.
    SessionId = make_ref(),
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(
            <<"test_model">>,
            long_prompt(),
            #{response_tokens => 3, session_id => SessionId}
        ),
        {ok, Ref} = erllama:continue(
            <<"test_model">>,
            [],
            #{
                session_id => SessionId,
                to => self(),
                response_tokens => 1
            }
        ),
        Stats = drain_done(Ref, 5000),
        ?assertEqual(continuation, maps:get(cache_hit_kind, Stats)),
        ?assertEqual(ok, erllama:end_session(<<"test_model">>, SessionId))
    end).

%% Drain streaming until the done message and return its Stats map.
drain_done(Ref, TimeoutMs) ->
    receive
        {erllama, Ref, {done, Stats}} -> Stats;
        {erllama, Ref, {token, _}} -> drain_done(Ref, TimeoutMs);
        {erllama, Ref, {token_id, _}} -> drain_done(Ref, TimeoutMs);
        {erllama, Ref, {thinking_end, _}} -> drain_done(Ref, TimeoutMs);
        {erllama_tool_call_end, Ref, _} -> drain_done(Ref, TimeoutMs)
    after TimeoutMs ->
        erlang:error({timeout, drain_done})
    end.

%% =============================================================================
%% PR2: per-model observability snapshot (phase / pending_len /
%% last_cache_hit) readable lock-free from outside the gen_statem
%% =============================================================================

phase_starts_idle_and_reflects_state_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual({ok, idle}, erllama:phase(<<"test_model">>)),
        {ok, _} = erllama_model:complete(<<"test_model">>, short_prompt()),
        %% Back to idle after the synchronous complete returns.
        ?assertEqual({ok, idle}, erllama:phase(<<"test_model">>))
    end).

phase_unknown_model_returns_not_loaded_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual({error, not_loaded}, erllama:phase(<<"never_loaded">>))
    end).

pending_len_zero_when_idle_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual({ok, 0}, erllama:pending_len(<<"test_model">>))
    end).

pending_len_increments_when_queued_test() ->
    %% Streaming infer with a huge response_tokens keeps the
    %% gen_statem in `generating` long enough to admit a queued
    %% second request. The pending_len read must come back
    %% instantly without serialising behind the in-flight decode —
    %% that's the whole point of the obs ETS table.
    with_model(#{}, fun(_Cfg) ->
        {ok, PromptTokens} = erllama_model:tokenize(<<"test_model">>, <<"hi">>),
        {ok, Ref1} = erllama_model:infer(
            <<"test_model">>, PromptTokens, #{response_tokens => 10000}, self()
        ),
        %% Wait for the first token so we know the model is past
        %% prefill and actively decoding.
        receive
            {erllama, Ref1, {token, _}} -> ok;
            {erllama, Ref1, {token_id, _}} -> ok
        after 2000 -> erlang:error(no_first_token)
        end,
        %% Issue a second infer from a separate process — the
        %% gen_statem:call for a queued request blocks until that
        %% request is dispatched, which only happens after Ref1
        %% finishes. From a worker we can fire the call and read
        %% pending_len on the test process while the worker waits.
        Parent = self(),
        spawn_link(fun() ->
            R2 =
                erllama_model:infer(
                    <<"test_model">>, PromptTokens, #{response_tokens => 1}, Parent
                ),
            Parent ! {worker_returned, R2}
        end),
        %% Give the second call a beat to enter the gen_statem
        %% mailbox and land in `handle_common -> enqueue`.
        ok = wait_for_pending_len(<<"test_model">>, 1, 2000),
        %% Drain: cancel Ref1, then expect Ref2 to dispatch.
        ok = erllama_model:cancel(Ref1),
        receive
            {erllama, Ref1, {done, _}} -> ok
        after 5000 -> erlang:error(timeout_first)
        end,
        Ref2 =
            receive
                {worker_returned, {ok, R}} -> R
            after 5000 -> erlang:error(worker_timeout)
            end,
        receive
            {erllama, Ref2, {done, _}} -> ok
        after 5000 -> erlang:error(timeout_second)
        end,
        ?assertEqual({ok, 0}, erllama:pending_len(<<"test_model">>))
    end).

%% Poll pending_len until it reaches Expected or Timeout expires.
%% Returns ok on success, raises on timeout. Used by the queue
%% observability test where the second infer call blocks until the
%% first finishes, so we cannot assert pending_len synchronously
%% after a `{ok, Ref}` return.
wait_for_pending_len(ModelId, Expected, TimeoutMs) ->
    Deadline = erlang:monotonic_time(millisecond) + TimeoutMs,
    wait_for_pending_len_loop(ModelId, Expected, Deadline).

wait_for_pending_len_loop(ModelId, Expected, Deadline) ->
    case erllama:pending_len(ModelId) of
        {ok, Expected} ->
            ok;
        _ ->
            case erlang:monotonic_time(millisecond) > Deadline of
                true ->
                    erlang:error({pending_len_timeout, ModelId, Expected});
                false ->
                    timer:sleep(10),
                    wait_for_pending_len_loop(ModelId, Expected, Deadline)
            end
    end.

last_cache_hit_undefined_before_any_request_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertEqual({ok, undefined}, erllama:last_cache_hit(<<"test_model">>))
    end).

last_cache_hit_after_cold_admission_reports_cold_test() ->
    %% Cold admission populates the obs row with kind=cold and
    %% prefix_len=0. Distinct from `undefined` (model never
    %% admitted anything) so external routers can tell them apart.
    with_model(#{}, fun(_Cfg) ->
        {ok, _} = erllama_model:complete(<<"test_model">>, long_prompt(), #{
            response_tokens => 2
        }),
        ?assertEqual(
            {ok, #{kind => cold, prefix_len => 0}},
            erllama:last_cache_hit(<<"test_model">>)
        )
    end).

last_cache_hit_after_warm_resume_test() ->
    with_model(#{}, fun(_Cfg) ->
        Tokens = prompt_tokens(long_prompt()),
        {ok, #{finish_key := FinishKey}} =
            erllama_model:prefill_only(<<"test_model">>, Tokens),
        ?assertMatch({ok, _Row}, wait_for_key(FinishKey, 1000)),
        %% Resume from FinishKey: the exact key for `Tokens` is now
        %% in the cache, so lookup_or_resume hits the exact path
        %% before consulting parent_key.
        {ok, _} = erllama_model:complete(
            <<"test_model">>, long_prompt(), #{
                parent_key => FinishKey,
                response_tokens => 2
            }
        ),
        {ok, Hit} = erllama:last_cache_hit(<<"test_model">>),
        ?assertMatch(#{kind := exact, prefix_len := _}, Hit),
        #{prefix_len := PrefixLen} = Hit,
        ?assertEqual(length(Tokens), PrefixLen)
    end).

model_info_carries_phase_and_pending_len_test() ->
    with_model(#{}, fun(_Cfg) ->
        Info = erllama_model:model_info(<<"test_model">>),
        ?assertEqual(idle, maps:get(phase, Info)),
        ?assertEqual(0, maps:get(pending_len, Info)),
        ?assertEqual(undefined, maps:get(last_cache_hit, Info)),
        %% Existing keys preserved.
        ?assertEqual(idle, maps:get(status, Info))
    end).

%% =============================================================================
%% Helpers
%% =============================================================================

%% =============================================================================
%% Multi-sequence scheduler (n_seq_max > 1)
%% =============================================================================

concurrent_admissions_share_one_tick_test() ->
    with_model(#{}, #{context_opts => #{n_seq_max => 4}}, fun(_) ->
        Pid = erllama_registry:whereis_name(<<"test_model">>),
        ok = sys:log(Pid, {true, 100}),
        ok = sys:suspend(Pid),
        Requests =
            try
                [
                    gen_statem:send_request(Pid, {complete, <<"hi">>, #{response_tokens => 1}})
                 || _ <- lists:seq(1, 4)
                ]
            after
                ok = sys:resume(Pid)
            end,
        [?assertMatch({reply, {ok, _}}, gen_statem:receive_response(R, 1000)) || R <- Requests],
        ?assertEqual(idle, erllama_model:status(Pid)),
        {ok, Events} = sys:log(Pid, get),
        %% One prefill and one decode for the whole batch. A second tick chain
        %% drains into idle after all four requests have already finished.
        ?assertEqual([running, running], [State || {in, {cast, tick}, State} <- Events])
    end).

%% Two concurrent complete/3 calls with n_seq_max=2 should both
%% return their own results. The gen_statem dispatches them to
%% seq_ids 0 and 1, co-batches their decode through one step/2
%% call per tick, and replies to each caller at its own finish.
two_concurrent_completes_each_return_own_result_test_() ->
    {timeout, 10, fun two_concurrent_completes_each_return_own_result_/0}.

two_concurrent_completes_each_return_own_result_() ->
    ConfigOverrides = #{
        context_opts => #{n_seq_max => 2, n_batch => 64}
    },
    with_model(#{}, ConfigOverrides, fun(_Cfg) ->
        Parent = self(),
        Pid1 = spawn_link(fun() ->
            Parent !
                {one,
                    erllama_model:complete(
                        <<"test_model">>, <<"hi">>, #{response_tokens => 2}
                    )}
        end),
        Pid2 = spawn_link(fun() ->
            Parent !
                {two,
                    erllama_model:complete(
                        <<"test_model">>, <<"yo">>, #{response_tokens => 2}
                    )}
        end),
        Reply1 =
            receive
                {one, R} -> R
            after 5000 -> erlang:error(timeout_one)
            end,
        Reply2 =
            receive
                {two, R2} -> R2
            after 5000 -> erlang:error(timeout_two)
            end,
        ?assertMatch({ok, #{reply := _}}, Reply1),
        ?assertMatch({ok, #{reply := _}}, Reply2),
        %% Drain link signals.
        _ = Pid1,
        _ = Pid2,
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% Once a request finishes its seq_id must return to the idle pool
%% so a subsequent admission can reuse it.
seq_id_freed_on_finish_test_() ->
    {timeout, 10, fun seq_id_freed_on_finish_/0}.

seq_id_freed_on_finish_() ->
    ConfigOverrides = #{
        context_opts => #{n_seq_max => 2, n_batch => 64}
    },
    with_model(#{}, ConfigOverrides, fun(_Cfg) ->
        %% Run three sequential completes against an n_seq_max=2
        %% model. If finish doesn't recycle seq_ids, the third call
        %% would block forever.
        lists:foreach(
            fun(_) ->
                {ok, _} = erllama_model:complete(
                    <<"test_model">>, <<"hi">>, #{response_tokens => 2}
                )
            end,
            lists:seq(1, 3)
        ),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% Once n_seq_max admits are in flight, the next admit queues in
%% pending. Fire 3 concurrent infers against an n_seq_max=2 model;
%% the third must queue and only dispatch after one of the first
%% two finishes.
pending_fifo_fills_when_seq_ids_exhausted_test_() ->
    {timeout, 10, fun pending_fifo_fills_when_seq_ids_exhausted_/0}.

pending_fifo_fills_when_seq_ids_exhausted_() ->
    ConfigOverrides = #{
        context_opts => #{n_seq_max => 2, n_batch => 64}
    },
    with_model(#{}, ConfigOverrides, fun(_Cfg) ->
        {ok, Tokens} = erllama_model:tokenize(<<"test_model">>, <<"hi">>),
        %% Three concurrent admits. With n_seq_max=2 the third is
        %% queued. All three should ultimately return their refs
        %% and emit a done message.
        Parent = self(),
        Spawn = fun(N) ->
            spawn_link(fun() ->
                R = erllama_model:infer(
                    <<"test_model">>, Tokens, #{response_tokens => 2}, Parent
                ),
                Parent ! {ref, N, R}
            end)
        end,
        _ = [Spawn(N) || N <- [a, b, c]],
        Refs = lists:map(
            fun(_N) ->
                receive
                    {ref, _, {ok, Ref}} -> Ref
                after 5000 -> erlang:error(no_ref)
                end
            end,
            [a, b, c]
        ),
        %% Each Ref should emit at least one erllama_done.
        lists:foreach(
            fun(Ref) ->
                receive
                    {erllama, Ref, {done, _}} -> ok
                after 5000 -> erlang:error({no_done, Ref})
                end
            end,
            Refs
        ),
        %% Drain any stray token messages.
        drain_messages()
    end).

%% =============================================================================
%% Chunked prefill (PR5)
%% =============================================================================

%% A small prefill_chunk_size forces the slicer to split a 12-token
%% prompt across multiple ticks. The cursor advance must track the
%% actual slice length sent each tick: if it over- or under-counts,
%% the final context_tokens diverges from prompt ++ generated, the
%% finish key changes, and this test fails.
prefill_cursor_advances_in_chunks_test() ->
    with_model(#{prefill_chunk_size => 2}, fun(Cfg) ->
        {ok, #{generated := Gen, finish_key := FinishKey}} =
            erllama_model:complete(<<"test_model">>, long_prompt(), #{
                response_tokens => 3
            }),
        FullTokens = prompt_tokens(long_prompt()) ++ Gen,
        ExpectedKey = key_for_tokens(FullTokens, Cfg),
        ?assertEqual(ExpectedKey, FinishKey),
        ?assertEqual(3, length(Gen)),
        ?assertEqual(idle, erllama_model:status(<<"test_model">>))
    end).

%% Cold save must fire only when the trimmed prefix is fully
%% prefilled, not after each chunk. With prefill_chunk_size=2 the
%% trim is split across several ticks; the cold save fires once at
%% the end, capturing exactly the trim tokens.
prefill_chunks_cold_save_at_trim_boundary_test() ->
    with_model(#{prefill_chunk_size => 2}, fun(Cfg) ->
        {ok, _} = erllama_model:complete(<<"test_model">>, long_prompt(), #{
            response_tokens => 2
        }),
        Tokens = prompt_tokens(long_prompt()),
        ColdKey = key_for_tokens(Tokens, Cfg),
        ?assertMatch({ok, _Row}, wait_for_key(ColdKey, 1000))
    end).

%% Default prefill_chunk_size is max(64, n_batch div 4).
prefill_chunk_size_default_test() ->
    ConfigOverrides = #{context_opts => #{n_batch => 1024}},
    with_model(#{}, ConfigOverrides, fun(_Cfg) ->
        Policy = erllama_model:get_policy(<<"test_model">>),
        ?assertEqual(256, maps:get(prefill_chunk_size, Policy))
    end).

prefill_chunk_size_default_floor_test() ->
    ConfigOverrides = #{context_opts => #{n_batch => 64}},
    with_model(#{}, ConfigOverrides, fun(_Cfg) ->
        Policy = erllama_model:get_policy(<<"test_model">>),
        ?assertEqual(64, maps:get(prefill_chunk_size, Policy))
    end).

drain_messages() ->
    receive
        _ -> drain_messages()
    after 0 -> ok
    end.

stub_detokenize_decimal(Tokens) ->
    string:join([integer_to_list(T) || T <- Tokens], " ").

make_tmp_dir() ->
    Base = os:getenv("TMPDIR", "/tmp"),
    Dir = filename:join(
        Base,
        "erllama_model_tests_" ++
            integer_to_list(erlang:unique_integer([positive]))
    ),
    ok = file:make_dir(Dir),
    Dir.

%% =============================================================================
%% Tokenising from the caller's process
%% =============================================================================

%% A model that is generating spends most of its time in a decode
%% step. Tokenising only reads the vocabulary, so it must not wait for
%% that step: the stub sleeps 400 ms per step here.
tokenize_does_not_wait_for_a_decode_step_test() ->
    with_model(#{}, #{step_delay_ms => 400}, fun(_Cfg) ->
        {ok, Ref} = erllama_model:infer(
            <<"test_model">>, prompt_tokens(long_prompt()), #{response_tokens => 6}, self()
        ),
        receive
            {erllama, Ref, {token, _}} -> ok
        after 5000 -> erlang:error(no_first_token)
        end,
        Text = <<"one two three">>,
        T0 = erlang:monotonic_time(millisecond),
        Tok = erllama_model:tokenize(<<"test_model">>, Text),
        TokOpts = erllama_model:tokenize(<<"test_model">>, Text, #{add_special => false}),
        Detok = erllama_model:detokenize(<<"test_model">>, [1, 2, 3]),
        DetokOpts = erllama_model:detokenize(<<"test_model">>, [1, 2, 3], #{}),
        Elapsed = erlang:monotonic_time(millisecond) - T0,
        Expected = erllama_model_stub:tokenize(undefined, Text),
        ?assertEqual({ok, Expected}, Tok),
        ?assertEqual({ok, Expected}, TokOpts),
        ?assertEqual({ok, <<"1 2 3">>}, Detok),
        ?assertEqual({ok, <<"1 2 3">>}, DetokOpts),
        ?assert(Elapsed < 200, {tokenize_waited_for_the_step, Elapsed}),
        ok = erllama_model:cancel(Ref),
        _ = drain_done(Ref, 10000)
    end).

%% A pid goes through the model process and gives the same answer.
tokenize_by_pid_matches_by_id_test() ->
    with_model(#{}, fun(_Cfg) ->
        Pid = erllama_registry:whereis_name(<<"test_model">>),
        Text = <<"alpha beta">>,
        ?assertEqual(
            erllama_model:tokenize(<<"test_model">>, Text),
            erllama_model:tokenize(Pid, Text)
        ),
        ?assertEqual(
            erllama_model:detokenize(<<"test_model">>, [7, 8]),
            erllama_model:detokenize(Pid, [7, 8])
        )
    end).

%% Once the model is stopped its shared state is gone with it, and
%% tokenising answers as for any model that is not loaded.
tokenize_after_stop_is_not_loaded_test() ->
    with_model(#{}, fun(_Cfg) ->
        ?assertMatch({_, _}, erllama_registry:shared(<<"test_model">>)),
        erllama_test_helpers:stop_model_quiet(<<"test_model">>),
        wait_until(fun() -> erllama_registry:shared(<<"test_model">>) =:= undefined end, 2000),
        ?assertEqual({error, not_loaded}, erllama_model:tokenize(<<"test_model">>, <<"x">>)),
        ?assertEqual({error, not_loaded}, erllama_model:detokenize(<<"test_model">>, [1]))
    end).

wait_until(Fun, TimeoutMs) when TimeoutMs =< 0 ->
    ?assert(Fun());
wait_until(Fun, TimeoutMs) ->
    case Fun() of
        true ->
            ok;
        false ->
            timer:sleep(10),
            wait_until(Fun, TimeoutMs - 10)
    end.
