%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% Opt-in, on CUDA hosts (ERLLAMA_TP_HOSTS) with their GPUs free: MTP
%% speculative decoding of GLM-5.3-Flash, split over the group or on one
%% host. Rank 0 drafts with the model's MTP head on its own GPU; a
%% rejected guess is taken back with the recurrent-state snapshots
%% (n_rs_seq 2 on every rank).
%%
%% Cases:
%%
%%   mtp_decode             four fixed prompts, one stream, with and
%%                          without drafting: rate, acceptance, timings
%%   divergence_margin      where MTP output first differs, the margin
%%                          of the ordinary run's top two there
%%   rollback_state_matches every row after rounds against a fresh
%%                          prefill of the same tokens
%%   drafter_follows_seq_rm a request after a finished one still drafts:
%%                          the finished one's cells left the drafter
%%   mtp_batch              batched rounds for several sequences:
%%                          forced accept and reject, cancel, the
%%                          checkpoint regression, then speed
%%   mtp_scheduler          four requests through erllama_model: tokens
%%                          against decoding without MTP
%%   server_bench           one and four streams through erllama_server, with
%%                          and without MTP (needs the bench client)
%%   cache_multiturn        two turns over HTTP with the KV cache: the
%%                          second restores the checkpoint and drafts
%%   mtp_batch_repeated_sampler  one sampler for two sequences is badarg
%%   mtp_batch_refusal_names_sequence  mixed samplers: each refusal
%%                          names its sequence, the greedy one drafts on
%%
%% The last two run on one host's GPU (ERLLAMA_TP_GLM_ONE) and skip
%% without it.
%%
%% Environment:
%%
%%   ERLLAMA_TP_GLM          the GGUF to serve (first part of a split one)
%%   ERLLAMA_TP_GLM_MTP      the companion MTP GGUF, on the first host
%%   ERLLAMA_TP_GLM_ONE      a GLM GGUF that fits one GPU (last two cases)
%%   ERLLAMA_TP_MTP_SPLIT    optional shares per rank (e.g. "0.46,0.54"),
%%                           to leave rank 0 room for the MTP head
%%   ERLLAMA_TP_BENCH_CLIENT scripts/glm_serving/bench_client.py, for
%%                           server_bench
%%   ERLLAMA_TP_BENCH_OUT    where the speed cases write their JSON
%%                           (default: the case's priv_dir)
%%   ERLLAMA_TP_BATCH_SPEED  "0" skips mtp_batch's speed part
%%   ERLLAMA_TP_RESUME_ONE   "1" stops mtp_batch after the one-request
%%                           checkpoint compare
%%
%% Paths are relative to the hosts' home. internals/hardware-suites.md
%% lists every opt-in suite.
-module(erllama_tp_mtp_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([mtp_batch/1, mtp_scheduler/1, server_bench/1, cache_multiturn/1]).
-export([mtp_batch_repeated_sampler/1, mtp_batch_refusal_names_sequence/1]).
-export([early_stream_http/1, refused_trim_keeps_group/1, drafter_follows_seq_rm/1]).
-export([expert_dispatch/1, expert_dispatch_tokens/1, expert_dispatch_http/1]).
-export([all/0, init_per_suite/1, end_per_suite/1]).
-export([mtp_decode/1, divergence_margin/1, rollback_state_matches/1, verify_profile/1]).
-export([kernel_profile/1, quality_nll/1, quality_set/1, mtp_guesses/1, prefill_sweep/1]).

-define(NO_CACHE, #{
    min_tokens => infinity, cold_min_tokens => infinity, continued_interval => infinity
}).
-define(MOPTS, #{n_gpu_layers => 999, load_mode => direct_io}).
-define(COPTS, #{
    n_ctx => 4096,
    n_batch => 1024,
    flash_attn => enabled,
    n_rs_seq => 2,
    n_seq_max => 2,
    kv_unified => true
}).
-define(MTP, #{speculative => #{type => mtp, n_max => 2}}).
%% mtp_scheduler: a token's lead (top logprob minus the next) under which
%% a difference is numerics; the tokens each request must agree on.
-define(CLEAR_LEAD, 1.0).
%% cache_multiturn: a cold save at the largest 64-token boundary of a
%% prompt of 128 tokens or more, and a finish save (as in
%% erllama_tp_checkpoint_SUITE).
-define(CACHE_POLICY, #{
    max_ladder_rows => 0,
    min_tokens => 64,
    cold_min_tokens => 128,
    cold_max_tokens => 1536,
    boundary_trim_tokens => 32,
    boundary_align_tokens => 64,
    continued_interval => infinity
}).
-define(MIN_SAME, 4).
-define(TOKENS, 250).

all() ->
    [
        mtp_decode,
        divergence_margin,
        rollback_state_matches,
        refused_trim_keeps_group,
        drafter_follows_seq_rm,
        mtp_batch,
        mtp_scheduler,
        server_bench,
        cache_multiturn,
        mtp_batch_repeated_sampler,
        mtp_batch_refusal_names_sequence,
        verify_profile,
        kernel_profile,
        expert_dispatch,
        expert_dispatch_tokens,
        expert_dispatch_http,
        early_stream_http,
        prefill_sweep,
        quality_nll
    ].

init_per_suite(Config) ->
    case {erllama_tp_hosts:hosts(), os:getenv("ERLLAMA_TP_GLM"), os:getenv("ERLLAMA_TP_GLM_MTP")} of
        {false, _, _} -> {skip, "set ERLLAMA_TP_HOSTS to the CUDA hosts"};
        {_, false, _} -> {skip, "set ERLLAMA_TP_GLM to a GLM-5.3-Flash GGUF"};
        {_, _, false} -> {skip, "set ERLLAMA_TP_GLM_MTP to its MTP GGUF"};
        {Hosts, Model, Mtp} -> [{hosts, Hosts}, {model, Model}, {mtp, Mtp} | Config]
    end.

end_per_suite(_Config) ->
    ok.

%% TensorFold's four fixed prompts (docs/dec.py of its recipe) through
%% the chat template, thinking off, greedy, 250 tokens, one stream:
%% each one without drafting, then with MTP, in the same context. The
%% decode rate is taken after the first token, as for the ordinary
%% decoding figures. Reports acceptance, draft, verify and rollback
%% time a round, and whether the drafter's context ended where the
%% target's does after every round (it resumes from the accepted
%% position). Then one erllama:complete with and without MTP.
mtp_decode(Config) ->
    serve(Config, fun(S, G, R0) ->
        Prompts = [chat(S, G, T) || T <- dec_prompts()],
        _ = run(S, G, hd(Prompts), 16, #{}),
        _ = run(S, G, hd(Prompts), 16, ?MTP),
        Rows = [prompt_case(S, G, R0, I, P) || {I, P} <- lists:enumerate(Prompts)],
        Plain = [maps:get(plain, R) || R <- Rows],
        Mtp = [maps:get(mtp, R) || R <- Rows],
        ct:pal(
            "over the four prompts: ordinary ~.1f tokens/s, MTP ~.1f tokens/s (mean of the per-prompt rates)",
            [mean(Plain), mean(Mtp)]
        ),
        [?assertEqual(0, maps:get(misaligned, R)) || R <- Rows],
        complete_case(S, G),
        ok
    end).

prompt_case(S, G, R0, I, Prompt) ->
    A = run(S, G, Prompt, ?TOKENS, #{}),
    K0 = mtp_stats(S, R0),
    B = run(S, G, Prompt, ?TOKENS, ?MTP),
    K = diff(mtp_stats(S, R0), K0),
    #{rounds := Rounds, drafted := Drafted, accepted := Acc} = K,
    Same = binary:longest_common_prefix([maps:get(text, A), maps:get(text, B)]),
    PerRound = fun(Key) -> maps:get(Key, K) / max(1, Rounds) / 1000 end,
    ct:pal(
        "prompt ~b: ordinary ~.1f tokens/s (first token ~.1f ms); MTP ~.1f tokens/s (first token ~.1f ms), ~b tokens, ~p~n"
        "  rounds ~b, drafted ~b, accepted ~b (~.3f a draft, ~.2f tokens a round); after a rejection ~b rounds accepted ~b (~.3f a draft)~n"
        "  a round: draft ~.2f ms, verify ~.2f ms (of which the drafter's catch-up ~.2f ms), rollback ~.2f ms; misaligned ~b, catch-up failures ~b~n"
        "  target graphs reused ~b of ~b decodes; request stats ~p; same text for ~b of ~b bytes",
        [
            I,
            rate(A),
            maps:get(ttft_ms, A),
            rate(B),
            maps:get(ttft_ms, B),
            maps:get(tokens, B),
            maps:get(ended, B),
            Rounds,
            Drafted,
            Acc,
            Acc / max(1, Drafted),
            (Rounds + Acc) / max(1, Rounds),
            maps:get(after_reject_rounds, K),
            maps:get(after_reject_accepted, K),
            maps:get(after_reject_accepted, K) / max(1, 2 * maps:get(after_reject_rounds, K)),
            PerRound(draft_us),
            PerRound(verify_us),
            maps:get(process_us, K) / max(1, maps:get(process_calls, K)) / 1000,
            PerRound(rollback_us),
            maps:get(misaligned, K),
            maps:get(process_failures, K),
            maps:get(target_reused, K, 0),
            maps:get(target_evals, K, 0),
            maps:get(speculative, maps:get(stats, B, #{}), none),
            Same,
            byte_size(maps:get(text, A))
        ]
    ),
    ?assert(Rounds > 0),
    #{plain => rate(A), mtp => rate(B), misaligned => maps:get(misaligned, K)}.

%% erllama:complete, the plain-text path, with and without MTP.
complete_case(S, #{id := Id}) ->
    Prompt = <<"The history of ocean navigation begins with">>,
    Opts = #{response_tokens => 64, temperature => 0.0},
    {ok, #{generated := A}} = peer:call(S, erllama, complete, [Id, Prompt, Opts], 600000),
    {ok, #{generated := B} = St} = peer:call(
        S, erllama, complete, [Id, Prompt, maps:merge(Opts, ?MTP)], 600000
    ),
    Common = length(lists:takewhile(fun({X, Y}) -> X =:= Y end, lists:zip(A, B, trim))),
    ct:pal("erllama:complete, 64 tokens: ~b of ~b tokens the same with MTP; ~p", [
        Common, length(A), maps:get(speculative, St, none)
    ]),
    ?assertMatch(#{drafted := D} when D > 0, maps:get(speculative, St)).

%% Where the MTP output first differs from ordinary decoding, the top
%% two candidates of the ordinary run at that token: a small margin and
%% the MTP token being the runner-up says the 3-row verify batch only
%% rounds differently from a 1-row decode (as batching does on one GPU
%% too); a large margin says a rollback went wrong.
divergence_margin(Config) ->
    serve(Config, fun(S, #{id := Id}, _R0) ->
        Prompts = [<<"The history of ocean navigation begins with">> | dec_prompts()],
        Opts = #{response_tokens => 250, temperature => 0.0},
        Rows = [
            begin
                {ok, #{generated := A, logprobs := Lps}} =
                    peer:call(S, erllama, complete, [Id, P, Opts#{logprobs => 2}], 600000),
                {ok, #{generated := B}} =
                    peer:call(S, erllama, complete, [Id, P, maps:merge(Opts, ?MTP)], 600000),
                N = length(lists:takewhile(fun({X, Y}) -> X =:= Y end, lists:zip(A, B, trim))),
                case N < min(length(A), length(B)) of
                    true ->
                        #{top := Top, logprob := Lp} = lists:nth(N + 1, Lps),
                        {I, N, lists:nth(N + 1, A), lists:nth(N + 1, B), Lp, Top};
                    false ->
                        {I, N, same}
                end
            end
         || {I, P} <- lists:enumerate(Prompts)
        ],
        ct:pal(
            "{prompt, tokens the same, ordinary token, MTP token, its logprob, the ordinary run's top two}:~n~p",
            [Rows]
        )
    end).

%% Replay the recorded batch widths and trims for an exact comparison. A second
%% context sees only accepted inputs and never rolls back. Its different batch
%% widths can perturb logits, so it uses the original numerical tolerances.
rollback_state_matches(Config) ->
    Live = serve(Config, fun(S, G, R0) ->
        Prompts = [chat(S, G, T) || T <- dec_prompts()],
        %% The drafter exists from the first MTP request.
        _ = run(S, G, hd(Prompts), 16, ?MTP),
        [live_rounds(S, G, R0, P) || P <- Prompts]
    end),
    with_group(Config, ?COPTS, fun(G) ->
        lists:foreach(
            fun({P, Generated, Rounds, Targets}) ->
                ?assert(lists:any(fun({_, After, _, _}) -> After end, Targets)),
                [check_replay(G, P, Generated, Rounds, Target) || Target <- Targets]
            end,
            Live
        )
    end).

%% The prompt, the MTP run's tokens and the rounds to check: the one
%% whose row chose the first token that differs from ordinary decoding,
%% and the first three that follow a rejected draft.
live_rounds(S, G, R0, P) ->
    #{stats := #{generated := A}} = run(S, G, P, ?TOKENS, #{}),
    [ok] = trace(S, R0, on),
    #{stats := #{generated := B}} = run(S, G, P, ?TOKENS, ?MTP),
    [Rounds] = trace(S, R0, read),
    [ok] = trace(S, R0, off),
    L = length(P),
    Indexed = lists:zip([undefined | lists:droplast(Rounds)], Rounds),
    Rejected = fun
        (undefined) -> false;
        (#{tokens := Ts, n_acc := Kept}) -> Kept < length(Ts) - 1
    end,
    N = length(lists:takewhile(fun({X, Y}) -> X =:= Y end, lists:zip(A, B, trim))),
    Div = [
        {divergence, Rejected(Prev), R, L + N - 1 - Pos}
     || N < min(length(A), length(B)),
        {Prev, #{pos := Pos, n_acc := Acc} = R} <- Indexed,
        Pos =< L + N - 1,
        L + N - 1 =< Pos + Acc
    ],
    After = lists:sublist(
        [{after_rejection, true, R, Acc} || {Prev, #{n_acc := Acc} = R} <- Indexed, Rejected(Prev)],
        3
    ),
    {P, B, Rounds, Div ++ After}.

check_replay(G, Prompt, Generated, Rounds, {Why, _, Target, Row}) ->
    #{pos := Pos, tokens := Verify, rows := LiveRows, n_acc := Accepted} = Target,
    History = Prompt ++ Generated,
    ?assertEqual(
        lists:sublist(History, Pos + 1, Accepted + 1), lists:sublist(Verify, Accepted + 1)
    ),
    Prior = lists:takewhile(fun(#{pos := Start}) -> Start < Pos end, Rounds),
    Live = lists:nth(Row + 1, LiveRows),
    [{Winner, First}, {_, Second} | _] = Live,
    Recorded = replay_row(G, recorded, Prompt, History, Prior, Target, Row),
    ?assertEqual(Live, [{Id, logit(Recorded, Id)} || {Id, _} <- Live], {Why, Pos, Row}),
    ?assertEqual(Winner, argmax(Recorded), {Why, Pos, Row}),
    Kept = replay_row(G, committed, Prompt, History, Prior, Target, Row),
    Diff = lists:max([abs(Value - logit(Kept, Id)) || {Id, Value} <- Live]),
    ?assert(Diff =< 2.0, {Why, Pos, Row, Diff}),
    ?assert(
        Winner =:= argmax(Kept) orelse First - Second =< 0.5, {Why, Pos, Row, Winner, argmax(Kept)}
    ).

replay_row(G, Mode, Prompt, History, Prior, #{pos := Pos, tokens := Tokens}, Row) ->
    {_, ok} = op(G, {drop, 0}),
    {_, {ok, _}} = op(G, {decode, 0, Prompt, false}),
    Next = lists:foldl(
        fun(Round, Start) ->
            replay_round(G, Mode, History, Round, Start)
        end,
        length(Prompt),
        Prior
    ),
    replay_gap(G, History, Next, Pos),
    {_, {ok, Bin}} = op(G, {decode, 0, Tokens, true}),
    lists:nth(Row + 1, rows(Bin, length(Tokens))).

replay_round(G, Mode, History, #{pos := Pos, tokens := Tokens, n_acc := Accepted}, Start) ->
    replay_gap(G, History, Start, Pos),
    Keep = Accepted + 1,
    Kept = lists:sublist(Tokens, Keep),
    ?assertEqual(lists:sublist(History, Pos + 1, Keep), Kept),
    Inputs =
        case Mode of
            recorded -> Tokens;
            committed -> Kept
        end,
    {_, {ok, _}} = op(G, {decode, 0, Inputs, true}),
    Next = Pos + Keep,
    case length(Inputs) > Keep of
        true -> {_, ok} = op(G, {trim, 0, Next});
        false -> ok
    end,
    ?assertEqual(Next - 1, element(2, op(G, {pos_max, 0}))),
    Next.

%% Ordinary steps between speculative rounds do not appear in the MTP trace.
replay_gap(G, History, Start, Stop) ->
    ?assert(Start =< Stop),
    [
        {_, {ok, _}} = op(G, {decode, 0, [Token], false})
     || Token <- lists:sublist(History, Start + 1, Stop - Start)
    ],
    ok.

%% Where the verify batch's time goes, in a fresh group, one sequence
%% after a 100-token prompt: a 1-row decode, a 3-row one with the last
%% row's logits only, and a 3-row one with every row's (the MTP verify),
%% with the nextn embeddings the drafter reads off and on, and with
%% recurrent-state snapshots (n_rs_seq 2) and without (0). For each: the
%% step's wall time (the slowest rank), each rank's llama_decode and the
%% logits sum over the group, graph reuse, and in a separate profiled
%% pass (which waits on the GPU around every in-graph reduction, so it is
%% slower) the compute before the reductions and the reductions. Then the
%% latency of a reduction as small as a top-1 exchange against the full
%% 3-row logits sum.
verify_profile(Config) ->
    %% ERLLAMA_TP_PROFILE_RS: the n_rs_seq values to profile (default
    %% "2,0").
    Rss = [
        list_to_integer(V)
     || V <- string:lexemes(os:getenv("ERLLAMA_TP_PROFILE_RS", "2,0"), ",")
    ],
    Rows = lists:append([
        with_group(Config, maps:put(n_rs_seq, Rs, ?COPTS), fun(G) -> profile_group(G, Rs) end)
     || Rs <- Rss
    ]),
    ct:pal(
        "{n_rs_seq, nextn, {rows, distinct tokens}, all rows out, wall ms, decode ms per rank, logits sum ms (rank 0), graphs reused/decodes, reductions a decode, profiled: compute ms per rank, reductions ms per rank, wall ms; wall ms without the reductions}:~n~p",
        [[R || R <- Rows, is_tuple(R), tuple_size(R) =:= 13]]
    ),
    ct:pal("reduction latency (mean us per rank) {values, us}: ~p", [
        [R || {latency, _, _} = R <- Rows]
    ]).

profile_group(#{peer0 := P0, path := Path, ranks := Ranks} = G, Rs) ->
    Text = iolist_to_binary(lists:duplicate(10, hd(dec_prompts()))),
    Prompt = lists:sublist(peer:call(P0, erllama_tp_glm_ref, tokenize, [Path, Text]), 100),
    {_, {ok, L0}} = op(G, {decode, 0, Prompt, false}),
    T = argmax(L0),
    NVocab = byte_size(L0) div 4,
    %% `same': one token repeated (every row routes to the same experts);
    %% `distinct': three different tokens, as a verify batch has.
    Distinct = lists:sublist(lists:usort(Prompt), 3),
    Shapes = [
        profile_shape(G, Rs, Nextn, N, All, Toks)
     || Nextn <- [nextn0, nextn1],
        {N, All, Toks} <- [
            {1, false, [T]},
            {3, false, [T, T, T]},
            {3, true, [T, T, T]},
            {3, false, Distinct},
            {3, true, Distinct}
        ]
    ],
    _ = op(G, {diag, nextn0}),
    Lat = [
        {latency, V,
            erllama_tp_hosts:parallel([
                fun() -> peer:call(P, erllama_tp_rank, time_reduce, [R, V, 50], 600000) end
             || {P, R} <- Ranks
            ])}
     || V <- [8, 3 * NVocab]
    ],
    Shapes ++ Lat.

profile_shape(#{ranks := Ranks} = G, Rs, Nextn, N, All, Toks) ->
    {_, ok} = op(G, {diag, Nextn}),
    _ = [timed_decode(G, Toks, All) || _ <- lists:seq(1, 3)],
    Pa = perf_ranks(G),
    Runs = [timed_decode(G, Toks, All) || _ <- lists:seq(1, 20)],
    Pb = perf_ranks(G),
    Reused = lists:min([
        maps:get(n_reused, B) - maps:get(n_reused, A)
     || {A, B} <- lists:zip(Pa, Pb)
    ]),
    Ka = rank_stats(Ranks),
    _ = [
        {_, ok} = peer:call(P, erllama_tp_rank, seq_op, [R, {profile, true}], 60000)
     || {P, R} <- Ranks
    ],
    Prof = [timed_decode(G, Toks, All) || _ <- lists:seq(1, 10)],
    _ = [
        {_, ok} = peer:call(P, erllama_tp_rank, seq_op, [R, {profile, false}], 60000)
     || {P, R} <- Ranks
    ],
    Kb = rank_stats(Ranks),
    _ = [
        {_, ok} = peer:call(P, erllama_tp_rank, seq_op, [R, {profile, skip}], 60000)
     || {P, R} <- Ranks
    ],
    Skip = [timed_decode(G, Toks, All) || _ <- lists:seq(1, 10)],
    _ = [
        {_, ok} = peer:call(P, erllama_tp_rank, seq_op, [R, {profile, false}], 60000)
     || {P, R} <- Ranks
    ],
    D = [maps:map(fun(K, V) -> (V - maps:get(K, A)) / 10 end, B) || {A, B} <- lists:zip(Ka, Kb)],
    {
        Rs,
        Nextn,
        {N, length(lists:usort(Toks))},
        All,
        median([W || {W, _, _} <- Runs]),
        [median([lists:nth(I, Ds) || {_, Ds, _} <- Runs]) || I <- lists:seq(1, length(Ranks))],
        median([Rd || {_, _, Rd} <- Runs]),
        {Reused, 20},
        maps:get(reductions, hd(D)),
        [round1(maps:get(compute_us, X) / 1000) || X <- D],
        [round1(maps:get(reduce_us, X) / 1000) || X <- D],
        median([W || {W, _, _} <- Prof]),
        median([W || {W, _, _} <- Skip])
    }.

%% Six lengths of the same greedy continuation. Every decode starts
%% from the same 100-token prefix (copied from a
%% reference sequence, dropped after), reductions on, graphs warmed.
%% Three groups, so no instrumentation overlaps the timing: a plain one
%% for the wall time, one whose rank nodes run under `nsys launch' for
%% both ranks' GPU timelines (nsys_summary.py), and one with
%% `diag_inputs' for the experts each MoE layer's rows select.
kernel_profile(Config) ->
    {ok, Py} = file:read_file(filename:join(?config(data_dir, Config), "nsys_summary.py")),
    os:unsetenv("ERLLAMA_TP_NSYS"),
    Wall = with_group(Config, ?COPTS, fun(G) ->
        [{Name, kp_wall(G, Toks, All)} || {Name, Toks, All} <- kp_shapes(G)]
    end),
    %% ERLLAMA_TP_KP_TRACES=0: wall time and routing only.
    {Traces, Gguf} =
        case os:getenv("ERLLAMA_TP_KP_TRACES", "1") of
            "0" ->
                {[{N, [none, none]} || {N, _} <- Wall], none};
            _ ->
                os:putenv("ERLLAMA_TP_NSYS", "1"),
                try
                    with_group(Config, ?COPTS, fun(G) ->
                        kp_traces(G, Py, ?config(model, Config))
                    end)
                after
                    os:unsetenv("ERLLAMA_TP_NSYS")
                end
        end,
    Routes = with_group(Config, maps:put(diag_inputs, true, ?COPTS), fun(G) ->
        [{Name, kp_route(G, Toks, All)} || {Name, Toks, All} <- kp_shapes(G)]
    end),
    ct:pal("weights (nsys_summary.py gguf): ~p", [Gguf]),
    [
        ct:pal(
            "~p: uninstrumented wall ~p ms, decode per rank ~p ms~n  experts selected per MoE layer (rank 0: mean, min, max; ranks agree ~p): ~p~n  rank 0 trace: ~p~n  rank 1 trace: ~p",
            [
                Name,
                element(1, proplists:get_value(Name, Wall)),
                element(2, proplists:get_value(Name, Wall)),
                element(2, proplists:get_value(Name, Routes)),
                element(1, proplists:get_value(Name, Routes)),
                hd(proplists:get_value(Name, Traces, [none])),
                lists:last(proplists:get_value(Name, Traces, [none]))
            ]
        )
     || {Name, _} <- Wall
    ],
    Points = [
        begin
            {true, {Layers, MeanExperts, MinExperts, MaxExperts}} = proplists:get_value(N, Routes),
            Reports = proplists:get_value(N, Traces, []),
            [
                ?assertMatch(#{<<"decodes">> := 10}, Report)
             || Report <- Reports, Report =/= none
            ],
            #{
                rows => N,
                wall_ms => W,
                rank_decode_ms => Ds,
                traces => Reports,
                routing => #{
                    layers => Layers, mean => MeanExperts, min => MinExperts, max => MaxExperts
                }
            }
        end
     || {N, {W, Ds}} <- Wall
    ],
    XMean = lists:sum([N - 1 || {N, _} <- Wall]) / length(Wall),
    YMean = lists:sum([W || {_, {W, _}} <- Wall]) / length(Wall),
    XY = lists:sum([(N - 1 - XMean) * (W - YMean) || {N, {W, _}} <- Wall]),
    XX = lists:sum([math:pow(N - 1 - XMean, 2) || {N, _} <- Wall]),
    B = XY / XX,
    write_profile(Config, "kernel_profile.json", #{
        prefix_tokens => 100,
        points => Points,
        intercept_ms => YMean - B * XMean,
        ms_per_extra_row => B
    }).

%% One catalog of nested inputs per build so the comparison can check
%% the kernels saw the same tokens at every width.
expert_dispatch(Config) ->
    with_group(Config, ?COPTS, fun(G) ->
        Rows = [
            begin
                {Wall, Ranks} = kp_wall(G, Toks, All),
                #{rows => N, token_ids => Toks, wall_ms => Wall, rank_decode_ms => Ranks}
            end
         || {N, Toks, All} <- kp_shapes(G, lists:seq(1, 12))
        ],
        write_profile(Config, "expert_dispatch.json", Rows)
    end).

expert_dispatch_tokens(Config) ->
    serve(Config, fun(S, G, R0) ->
        ok = erllama_tp_hosts:load_module(S, erllama_tp_mtp_bench),
        Ctx = peer:call(S, erllama_tp_mtp_bench, setup, [R0, [0]], 600000),
        Replies = [
            begin
                Prompt = chat(S, G, Text),
                #{tokens := #{0 := Ids}} = peer:call(
                    S, erllama_tp_mtp_bench, ordinary, [R0, Ctx, [{0, Prompt}], ?TOKENS], 600000
                ),
                ?assertEqual(?TOKENS, length(Ids)),
                #{prompt_ids => Prompt, generated_ids => Ids}
            end
         || Text <- dec_prompts()
        ],
        write_profile(Config, "expert_dispatch_tokens.json", Replies)
    end).

%% Compare the same 4096 prompt tokens with only the logical batch size changed.
prefill_sweep(Config) ->
    Rows = [
        with_group(Config, maps:put(n_batch, N, ?COPTS), fun(#{peer0 := P, path := Path} = G) ->
            Text = iolist_to_binary(lists:duplicate(512, hd(dec_prompts()))),
            Tokens = lists:sublist(peer:call(P, erllama_tp_glm_ref, tokenize, [Path, Text]), 4096),
            ?assertEqual(4096, length(Tokens)),
            Slices = [lists:sublist(Tokens, Pos, N) || Pos <- lists:seq(1, length(Tokens), N)],
            Run = fun() ->
                {_, ok} = op(G, {drop, 0}),
                Times = [element(1, timed_decode(G, Slice, false)) || Slice <- Slices],
                lists:sum(Times)
            end,
            _ = Run(),
            Ms = median([Run() || _ <- lists:seq(1, 3)]),
            #{n_batch => N, tokens => length(Tokens), wall_ms => Ms, tokens_s => 4096000 / Ms}
        end)
     || N <- [512, 2048, 4096]
    ],
    write_profile(Config, "prefill_sweep.json", Rows).

write_profile(Config, File, Results) ->
    Dir = os:getenv("ERLLAMA_TP_BENCH_OUT", ?config(priv_dir, Config)),
    ok = file:write_file(filename:join(Dir, File), json:encode(Results)).

%% Quality on fixed held-out text (heldout.txt: the project's guides,
%% not a speed prompt): 8 chunks of 512 tokens, each in a fresh
%% sequence, the first 256 as context and the next 256 scored (every
%% scored token sees at least 256 before it). Mean negative
%% log-likelihood (nats), perplexity and how often the argmax is the
%% next token, on the same tokens for every model.
quality_nll(Config) ->
    {ok, Text} = file:read_file(filename:join(?config(data_dir, Config), "heldout.txt")),
    with_group(Config, ?COPTS, fun(#{peer0 := P0, path := Path} = G) ->
        Toks = peer:call(P0, erllama_tp_glm_ref, tokenize, [Path, Text]),
        ?assert(length(Toks) >= 8 * 512),
        Chunks = [lists:sublist(Toks, 1 + I * 512, 512) || I <- lists:seq(0, 7)],
        Scores = [
            begin
                {_, ok} = op(G, {drop, 0}),
                {_, {ok, _}} = op(G, {decode, 0, lists:sublist(C, 256), false}),
                Scored = lists:nthtail(256, C),
                {Nll, N, Hits} = nll(G, Scored, tl(Scored) ++ [-1]),
                {Nll, N, Hits}
            end
         || C <- Chunks
        ],
        {_, ok} = op(G, {drop, 0}),
        Nll = lists:sum([X || {X, _, _} <- Scores]),
        N = lists:sum([X || {_, X, _} <- Scores]),
        Hits = lists:sum([X || {_, _, X} <- Scores]),
        ct:pal(
            "~s: held-out mean NLL ~.4f nats over ~b tokens (perplexity ~.3f), argmax is the next token ~.2f%; per chunk ~p",
            [
                ?config(model, Config),
                Nll / N,
                N,
                math:exp(Nll / N),
                100 * Hits / N,
                [round(X / Y * 10000) / 10000 || {X, Y, _} <- Scores]
            ]
        )
    end).

%% tp_nll on every rank (op/2 would take its answer for a decode's),
%% every rank answering the same: the summed NLL of the scored rows, how
%% many, and how many were the argmax.
nll(#{ranks := Ranks}, Toks, Targets) ->
    [First | Rest] = erllama_tp_hosts:parallel([
        fun() ->
            element(2, peer:call(P, erllama_tp_rank, seq_op, [R, {nll, 0, Toks, Targets}], 600000))
        end
     || {P, R} <- Ranks
    ]),
    [?assertEqual(First, X) || X <- Rest],
    {ok, NllBin, HitBin} = First,
    Rows = [
        {V, H}
     || {<<V:64/float-native>>, H} <- lists:zip(
            [<<X:64/float-native>> || <<X:64/float-native>> <= NllBin], binary_to_list(HitBin)
        ),
        H =/= 255
    ],
    {lists:sum([V || {V, _} <- Rows]), length(Rows), length([1 || {_, 1} <- Rows])}.

%% The frozen held-out set (quality_set.json, see
%% scripts/glm_quality/build_set.py): chat, code, multilingual and long
%% documents, tokenized by erllama_tp_quality with the model's
%% vocabulary, scored on the split model (long ones in a context of
%% 16,640 tokens). Per document: the token hash, the summed NLL, the
%% scored tokens and the argmax hits, written as JSON to
%% ERLLAMA_TP_QUALITY_OUT (default: the run's private directory). The
%% comparison between GGUFs is made from two such files.
quality_set(Config) ->
    {ok, Json} = file:read_file(filename:join(?config(data_dir, Config), "quality_set.json")),
    Score = fun(Docs) ->
        fun(#{peer0 := P0, path := Path} = G) ->
            ok = erllama_tp_hosts:load_module(P0, erllama_tp_quality),
            All = peer:call(P0, erllama_tp_quality, docs, [Path, Json], 600000),
            [score_doc(G, D) || #{workload := W} = D <- All, Docs(W)]
        end
    end,
    Short = with_group(Config, ?COPTS, Score(fun(W) -> W =/= <<"long">> end)),
    Long = with_group(
        Config, maps:put(n_ctx, 16640, ?COPTS), Score(fun(W) -> W =:= <<"long">> end)
    ),
    Results = Short ++ Long,
    Out = filename:join(
        os:getenv("ERLLAMA_TP_QUALITY_OUT", ?config(priv_dir, Config)),
        filename:basename(?config(model, Config), ".gguf") ++ ".quality.json"
    ),
    ok = file:write_file(
        Out, json:encode(#{model => list_to_binary(?config(model, Config)), docs => Results})
    ),
    [
        ct:pal("~s: ~b documents, ~b scored tokens, mean NLL ~.4f", [
            W,
            length(Rs),
            lists:sum([maps:get(n, R) || R <- Rs]),
            lists:sum([maps:get(nll, R) || R <- Rs]) /
                max(1, lists:sum([maps:get(n, R) || R <- Rs]))
        ])
     || W <- [<<"chat">>, <<"code">>, <<"multilingual">>, <<"long">>],
        Rs <- [[R || #{workload := W1} = R <- Results, W1 =:= W]]
    ],
    ct:pal("results: ~s", [Out]).

%% One document from a fresh sequence: unscored stretches decoded 1,024
%% tokens at a time without logits, scored ones 512 at a time.
score_doc(G, #{id := Id, workload := W, sha := Sha, tokens := Toks, targets := Targets}) ->
    {_, ok} = op(G, {drop, 0}),
    {Nll, N, Hits} = score_pieces(G, Toks, Targets, {0.0, 0, 0}),
    {_, ok} = op(G, {drop, 0}),
    #{id => Id, workload => W, sha => Sha, nll => Nll, n => N, hits => Hits}.

score_pieces(_G, [], [], Acc) ->
    Acc;
score_pieces(G, Toks, Targets, {S, N, H}) ->
    Free = length(lists:takewhile(fun(X) -> X < 0 end, lists:sublist(Targets, 1024))),
    case Free of
        F when F >= 1 ->
            {T1, T2} = lists:split(F, Toks),
            {_, {ok, _}} = op(G, {decode, 0, T1, false}),
            score_pieces(G, T2, lists:nthtail(F, Targets), {S, N, H});
        0 ->
            K = min(512, length(Toks)),
            {T1, T2} = lists:split(K, Toks),
            {X1, X2} = lists:split(K, Targets),
            {S1, N1, H1} = nll(G, T1, X1),
            score_pieces(G, T2, X2, {S + S1, N + N1, H + H1})
    end.

%% Ordinary decoding, one guess and two guesses a round, on TensorFold's
%% four prompts (250 greedy tokens, one stream), in the same context:
%% tokens/s after the first token, tokens committed a round, verify time
%% and acceptance (rank 0's drafter counters).
mtp_guesses(Config) ->
    serve(Config, fun(S, G, R0) ->
        Prompts = [chat(S, G, T) || T <- dec_prompts()],
        Cfg = fun(N) -> #{speculative => #{type => mtp, n_max => N}} end,
        _ = run(S, G, hd(Prompts), 16, #{}),
        Rows = [
            begin
                A = run(S, G, P, ?TOKENS, #{}),
                [
                    {N, guess_run(S, G, R0, P, Cfg(N))}
                 || N <- [1, 2]
                ] ++ [{0, #{rate => rate(A), ttft => maps:get(ttft_ms, A)}}]
            end
         || P <- Prompts
        ],
        [
            ct:pal("prompt ~b: ordinary ~.1f tokens/s; ~s", [
                I,
                maps:get(rate, proplists:get_value(0, R)),
                lists:join("; ", [
                    io_lib:format(
                        "~b guess(es): ~.1f tokens/s, ~.2f tokens a round, accepted ~.3f a draft, verify ~.2f ms, draft ~.2f ms a round",
                        [
                            N,
                            maps:get(rate, M),
                            maps:get(per_round, M),
                            maps:get(accept, M),
                            maps:get(verify, M),
                            maps:get(draft, M)
                        ]
                    )
                 || {N, M} <- R, N > 0
                ])
            ])
         || {I, R} <- lists:enumerate(Rows)
        ],
        Mean = fun(N) -> mean([maps:get(rate, proplists:get_value(N, R)) || R <- Rows]) end,
        ct:pal("over the four prompts: ordinary ~.1f, one guess ~.1f, two guesses ~.1f tokens/s", [
            Mean(0), Mean(1), Mean(2)
        ])
    end).

guess_run(S, G, R0, P, Opts) ->
    _ = run(S, G, P, 16, Opts),
    K0 = mtp_stats(S, R0),
    B = run(S, G, P, ?TOKENS, Opts),
    #{rounds := Rounds, drafted := Dr, accepted := Acc} = K = diff(mtp_stats(S, R0), K0),
    #{
        rate => rate(B),
        per_round => (Rounds + Acc) / max(1, Rounds),
        accept => Acc / max(1, Dr),
        verify => maps:get(verify_us, K) / max(1, Rounds) / 1000,
        draft => maps:get(draft_us, K) / max(1, Rounds) / 1000
    }.

%% The prefix on sequence 1, and the shapes to decode after it.
kp_shapes(G) ->
    kp_shapes(G, [1, 2, 3, 4, 8, 11]).

kp_shapes(#{peer0 := P0, path := Path} = G, Widths) ->
    Text = iolist_to_binary(lists:duplicate(10, hd(dec_prompts()))),
    Prompt = lists:sublist(peer:call(P0, erllama_tp_glm_ref, tokenize, [Path, Text]), 100),
    {_, ok} = op(G, {drop, 1}),
    {_, {ok, L0}} = op(G, {decode, 1, Prompt, false}),
    {_, ok} = op(G, {cp, 1, 0}),
    Tokens = kp_continuation(G, argmax(L0), lists:max(Widths)),
    {_, ok} = op(G, {drop, 0}),
    [{N, lists:sublist(Tokens, N), true} || N <- Widths].

kp_continuation(_G, Token, 1) ->
    [Token];
kp_continuation(G, Token, N) ->
    {_, {ok, Next}} = op(G, {decode, 0, [Token], false}),
    [Token | kp_continuation(G, argmax(Next), N - 1)].

%% One decode of `Toks' from the prefix: copy it to sequence 0, decode,
%% drop sequence 0.
kp_once(G, Toks, All) ->
    {_, ok} = op(G, {cp, 1, 0}),
    R = timed_decode(G, Toks, All),
    {_, ok} = op(G, {drop, 0}),
    R.

kp_wall(G, Toks, All) ->
    _ = [kp_once(G, Toks, All) || _ <- lists:seq(1, 3)],
    Runs = [kp_once(G, Toks, All) || _ <- lists:seq(1, 20)],
    {
        median([W || {W, _, _} <- Runs]),
        [median([lists:nth(I, Ds) || {_, Ds, _} <- Runs]) || I <- [1, 2]]
    }.

kp_traces(#{ranks := Ranks, peer0 := P0} = G, Py, Model) ->
    Indexed = lists:enumerate(0, Ranks),
    Stamp = erlang:system_time(microsecond),
    [ok = peer:call(P, file, write_file, ["/tmp/erllama_nsys_summary.py", Py]) || {P, _} <- Ranks],
    Traces = [
        begin
            _ = [kp_once(G, Toks, All) || _ <- lists:seq(1, 3)],
            [
                nsys(
                    P,
                    I,
                    "start --session=erllama_tp~b -o /tmp/erllama_prof_~b_~brows_r~b",
                    [I, Stamp, Name, I]
                )
             || {I, {P, _}} <- Indexed
            ],
            _ = [kp_once(G, Toks, All) || _ <- lists:seq(1, 10)],
            [nsys(P, I, "stop --session=erllama_tp~b", [I]) || {I, {P, _}} <- Indexed],
            {Name, [
                summary(
                    P,
                    io_lib:format("trace /tmp/erllama_prof_~b_~brows_r~b.nsys-rep", [Stamp, Name, I])
                )
             || {I, {P, _}} <- Indexed
            ]}
        end
     || {Name, Toks, All} <- kp_shapes(G), lists:member(Name, [1, 3])
    ],
    Base = erllama_tp_hosts:home(P0, filename:dirname(Model)),
    Files = lists:sort(
        peer:call(P0, filelib, wildcard, [filename:join(Base, "GLM-5.3-Flash-Q4_K-*.gguf")])
    ),
    {Traces, summary(P0, ["gguf" | [[" ", F] || F <- Files]])}.

nsys(P, _I, Fmt, Args) ->
    Cmd = "nsys " ++ lists:flatten(io_lib:format(Fmt, Args)) ++ " 2>&1 && echo capture_ok",
    Out = peer:call(P, os, cmd, [Cmd], 600000),
    case lists:suffix("capture_ok\n", Out) of
        true -> ok;
        false -> ct:fail({nsys, Cmd, Out})
    end.

summary(P, Args) ->
    Out = peer:call(
        P,
        os,
        cmd,
        [
            "$HOME/erllama-tp/venv/bin/python -I /tmp/erllama_nsys_summary.py " ++
                lists:flatten(Args)
        ],
        600000
    ),
    %% A summary that does not parse is reported as is; the reports stay
    %% in /tmp on the hosts.
    try
        json:decode(list_to_binary(lists:last([L || L <- string:lexemes(Out, "\n"), L =/= []])))
    catch
        _:_ -> {unparsed, Out}
    end.

%% The experts each MoE layer's rows select in one decode from the
%% prefix, on each rank.
kp_route(#{ranks := Ranks} = G, Toks, All) ->
    {_, ok} = op(G, {cp, 1, 0}),
    {_, ok} = op(G, {diag, moe_on}),
    _ = timed_decode(G, Toks, All),
    Per = [
        element(2, peer:call(P, erllama_tp_rank, seq_op, [R, {diag, moe_rd}], 60000))
     || {P, R} <- Ranks
    ],
    {_, ok} = op(G, {drop, 0}),
    %% Each rank reads its own copy of the router's selection: the same
    %% experts for every layer and token, or the layers that differ.
    [R0 | Rest] = Per,
    Differ = lists:usort([
        L
     || Rk <- Rest, {{L, _, _, _, A}, {L, _, _, _, B}} <- lists:zip(R0, Rk), A =/= B
    ]),
    ct:pal(
        "routing, ~b tokens: rank 0 layer ~b selects ~p; layers whose selections differ between ranks: ~p",
        [
            length(Toks), element(1, hd(R0)), element(5, hd(R0)), Differ
        ]
    ),
    Distinct = [D || {_, _, _, D, _} <- R0],
    Stats =
        case Distinct of
            [] -> none;
            _ -> {length(Distinct), mean(Distinct), lists:min(Distinct), lists:max(Distinct)}
        end,
    ?assert(R0 =/= []),
    ?assert(lists:all(fun({_, N, _, _, _}) -> N =:= length(Toks) end, R0)),
    ?assertEqual([R0], lists:usort(Per)),
    {true, Stats}.

%% One decode on every rank: the slowest rank's wall ms, each rank's
%% llama_decode ms, rank 0's logits-sum ms.
timed_decode(#{ranks := Ranks}, Toks, All) ->
    Res = erllama_tp_hosts:parallel([
        fun() -> peer:call(P, erllama_tp_rank, seq_op, [R, {decode, 0, Toks, All}], 600000) end
     || {P, R} <- Ranks
    ]),
    ?assertEqual(length(Ranks), length([ok || {_, {ok, _, _, _}} <- Res])),
    [{_, {ok, _, _, Red0}} | _] = Res,
    {
        round1(lists:max([Ms || {Ms, _} <- Res])),
        [round1(Du / 1000) || {_, {ok, _, Du, _}} <- Res],
        round1(Red0 / 1000)
    }.

rank_stats(Ranks) ->
    [
        maps:with(
            [reductions, compute_us, reduce_us],
            element(2, peer:call(P, erllama_tp_rank, stats, [R], 60000))
        )
     || {P, R} <- Ranks
    ].

perf_ranks(#{ranks := Ranks}) ->
    [
        element(2, peer:call(P, erllama_tp_rank, seq_op, [R, {diag, perf}], 60000))
     || {P, R} <- Ranks
    ].

round1(X) -> round(X * 10) / 10.

trace(S, R0, Op) ->
    peer:call(S, gen_server, call, [R0, {hosting, {mtp, Op}}, 60000], 70000).

with_group(Config, COpts, Fun) ->
    Hosts = ?config(hosts, Config),
    Model = ?config(model, Config),
    erllama_tp_hosts:with_serving(Hosts, fun(S) ->
        #{rank_peers := Peers, rank_pids := Pids} = erllama_tp_hosts:form(Hosts, S, 2),
        Ranks = lists:zip(Peers, Pids),
        try
            [
                ok = R
             || R <- erllama_tp_hosts:parallel([
                    fun() ->
                        peer:call(
                            P,
                            erllama_tp_rank,
                            load,
                            [R, erllama_tp_hosts:home(P, Model), {model_opts(), COpts}],
                            3600000
                        )
                    end
                 || {P, R} <- Ranks
                ])
            ],
            ok = erllama_tp_hosts:load_module(hd(Peers), erllama_tp_glm_ref),
            Fun(#{
                ranks => Ranks, peer0 => hd(Peers), path => erllama_tp_hosts:home(hd(Peers), Model)
            })
        after
            erllama_tp_hosts:stop_ranks(Ranks),
            [
                try
                    peer:stop(P)
                catch
                    _:_ -> ok
                end
             || P <- Peers
            ]
        end
    end).

%% Every rank makes the call and must answer the same.
op(#{ranks := Ranks}, Op) ->
    Res = erllama_tp_hosts:parallel([
        fun() -> peer:call(P, erllama_tp_rank, seq_op, [R, Op], 600000) end
     || {P, R} <- Ranks
    ]),
    Norm = [
        case X of
            {Ms, {ok, Bin, _, _}} -> {Ms, {ok, Bin}};
            Other -> Other
        end
     || X <- Res
    ],
    [{_, First} | _] = Norm,
    [?assertEqual(First, Y, Op) || {_, Y} <- Norm],
    {lists:max([Ms || {Ms, _} <- Norm]), First}.

rows(Bin, K) ->
    Sz = byte_size(Bin) div K,
    [binary:part(Bin, I * Sz, Sz) || I <- lists:seq(0, K - 1)].

logit(Row, Id) ->
    <<V:32/float-native>> = binary:part(Row, Id * 4, 4),
    V.

argmax(Bin) -> erllama_tp_glm_ref:argmax(Bin).

%% Prototype: four greedy requests, one MTP guess each, every request's
%% token and guess verified in one 8-row batch and kept or taken back on
%% its own (erllama_tp_mtp_bench, on the serving node, calling rank 0 as
%% the scheduler does). First correctness: one request forced to accept
%% and another to reject in the same round, against ordinary decoding;
%% the rejected one's next token must be the reference's; a request
%% cancelled mid-generation while the other three go on; the checkpoint
%% regression (regression/3), one request alone and four. Then speed:
%% ordinary co-batched steps against batched MTP rounds, 250 tokens a
%% request, three repeats in alternating order. Written as JSON to
%% ERLLAMA_TP_BENCH_OUT.
mtp_batch(Config) ->
    serve(Config, maps:put(n_seq_max, 4, ?COPTS), fun(S, G, R0) ->
        [
            ok = erllama_tp_hosts:load_module(S, M)
         || M <- [erllama_tp_mtp_bench, erllama_kv_seq_state]
        ],
        Seqs = [0, 1, 2, 3],
        Prompts = lists:zip(Seqs, [chat(S, G, T) || T <- dec_prompts()]),
        Ctx = peer:call(S, erllama_tp_mtp_bench, setup, [R0, Seqs], 600000),
        Call = fun(F, A) -> peer:call(S, erllama_tp_mtp_bench, F, [R0, Ctx | A], 3600000) end,
        ok = Call(known_first_round, [Prompts]),
        _ = Call(ordinary, [Prompts, 16]),
        _ = Call(mtp, [Prompts, 16, #{}]),
        %% The checkpoint regression, one request alone in the cache: its
        %% restored cells land where the live ones were, so every check
        %% is byte for byte.
        [ok = peer:call(S, erllama_tp_rank, backend, [R0, seq_rm, [Q]]) || Q <- Seqs],
        #{resumed := At1, resume_info := One} = Call(mtp, [[hd(Prompts)], 64, #{resume => 3}]),
        ct:pal("checkpoint regression, one request, after round ~p: ~p", [At1, One]),
        ok = regression(One, [0], exact),
        os:getenv("ERLLAMA_TP_RESUME_ONE") =:= "1" andalso
            exit({skip, "one-request resume compare only"}),
        K0 = mtp_stats(S, R0),
        %% Correctness. Round 1 samples each request's second token K and
        %% guesses its third: the reference's third for request 0, a wrong
        %% one for request 1.
        #{tokens := Ref} = Call(ordinary, [Prompts, 64]),
        Third = fun(Q) -> lists:nth(3, maps:get(Q, Ref)) end,
        Forced = #{1 => #{0 => [Third(0)], 1 => [Third(1) + 1]}},
        #{tokens := A, rounds := [R1, R2 | _]} = Call(mtp, [Prompts, 64, #{forced => Forced}]),
        Acc = fun(Rd, Q) -> hd([N || {Q1, _, _, N, _} <- maps:get(results, Rd), Q1 =:= Q]) end,
        Head = fun(Rd, Q) -> hd(hd([C || {Q1, C, _, _, _} <- maps:get(results, Rd), Q1 =:= Q])) end,
        ct:pal(
            "forced round: request 0 accepted ~b (expect 1), request 1 accepted ~b (expect 0); request 1's next token ~b, reference ~b; tokens the same as ordinary decoding: ~p",
            [
                Acc(R1, 0),
                Acc(R1, 1),
                Head(R2, 1),
                Third(1),
                [{Q, common(maps:get(Q, A), maps:get(Q, Ref))} || Q <- Seqs]
            ]
        ),
        ?assertEqual(1, Acc(R1, 0)),
        ?assertEqual(0, Acc(R1, 1)),
        ?assertEqual(Third(1), Head(R2, 1)),
        #{tokens := U} = Call(mtp, [Prompts, 64, #{}]),
        #{tokens := Cn} = Call(mtp, [Prompts, 64, #{cancel => {10, 2}}]),
        ct:pal(
            "cancel request 2 after round 10: the others' tokens, the same as without the cancel: ~p",
            [
                [
                    {Q, length(maps:get(Q, Cn)), common(maps:get(Q, Cn), maps:get(Q, U))}
                 || Q <- [0, 1, 3]
                ]
            ]
        ),
        ?assertNot(maps:is_key(2, Cn)),
        [?assertEqual(64, length(maps:get(Q, Cn))) || Q <- [0, 1, 3]],
        %% The checkpoint regression, four requests: with a rollback
        %% pending, the restore lays the cells out otherwise, so the
        %% continuation is compared on tokens with a clear lead.
        #{resumed := At4, resume_info := Four} = Call(mtp, [Prompts, 64, #{resume => 5}]),
        ct:pal("checkpoint regression, four requests, after round ~p: ~p", [At4, Four]),
        ok = regression(Four, Seqs, placement_changes),
        ?assertEqual(0, maps:get(misaligned, diff(mtp_stats(S, R0), K0))),
        %% Speed (ERLLAMA_TP_BATCH_SPEED=0 skips it).
        Reps =
            case os:getenv("ERLLAMA_TP_BATCH_SPEED") of
                "0" -> [];
                _ -> [1, 2, 3]
            end,
        Legs = lists:append([
            [
                {Rep, Mode, Call(Mode, [Prompts, 250 | [#{} || Mode =:= mtp]])}
             || Mode <-
                    case Rep rem 2 of
                        1 -> [ordinary, mtp];
                        0 -> [mtp, ordinary]
                    end
            ]
         || Rep <- Reps
        ]),
        Rows = [batch_row(Rep, Mode, Run) || {Rep, Mode, Run} <- Legs],
        [ct:pal("~p", [R]) || R <- Rows],
        OutFile = filename:join(
            os:getenv("ERLLAMA_TP_BENCH_OUT", ?config(priv_dir, Config)), "mtp_batch.json"
        ),
        ok = file:write_file(OutFile, json:encode(#{rows => Rows})),
        ct:pal("results: ~s", [OutFile])
    end).

%% The checkpoint regression's results (erllama_tp_mtp_bench:resume/3):
%% every restore gives the checkpoint back (the same state by token
%% position, on every rank), with or without a rollback pending; with
%% none pending the first step leaves the same bytes; with one pending,
%% the same bytes too for a request alone (`exact'), and for several the
%% same greedy tokens while the live path's lead is clear.
regression(Results, Seqs, Mode) ->
    [
        begin
            #{pending := P, none_pending := NP} = maps:get(Q, Results),
            [?assertEqual(true, St) || #{state := St} <- maps:get(saved_restored, P)],
            [?assertEqual(true, St) || #{state := St} <- maps:get(saved_restored, NP)],
            [?assert(Bytes) || #{bytes := Bytes} <- maps:get(first_step, NP)],
            case Mode of
                exact -> [?assert(Bytes) || #{bytes := Bytes} <- maps:get(first_step, P)];
                placement_changes -> ok
            end,
            ?assertMatch({ok, _}, maps:get(continuation, P))
        end
     || Q <- Seqs
    ],
    ok.

batch_row(Rep, Mode, #{tokens := Toks, wall_ms := Wall} = Run) ->
    N = lists:sum([min(250, length(T)) || T <- maps:values(Toks)]),
    Base = #{
        repeat => Rep,
        mode => Mode,
        tokens => N,
        lengths => [length(T) || T <- maps:values(Toks)],
        tokens_per_s => N / Wall * 1000,
        wall_ms => Wall
    },
    case Mode of
        ordinary ->
            St = maps:get(steps_ms, Run),
            Base#{
                steps => length(St),
                step_ms => median(St),
                tokens_per_step => N / max(1, length(St))
            };
        mtp ->
            Rs = maps:get(rounds, Run),
            Committed = lists:sum([length(C) || R <- Rs, {_, C, _, _, _} <- maps:get(results, R)]),
            Times = [maps:get(times, R) || R <- Rs],
            Mean = fun(K) -> mean([maps:get(K, T) || T <- Times]) / 1000 end,
            Base#{
                rounds => length(Rs),
                round_ms => median([maps:get(wall_ms, R) || R <- Rs]),
                committed_per_round => Committed / max(1, length(Rs)),
                draft_rounds_per_request => maps:from_list([
                    {Q, length([1 || R <- Rs, lists:member(Q, maps:get(drafted, R))])}
                 || Q <- maps:keys(Toks)
                ]),
                accepted_per_draft =>
                    lists:sum([A || R <- Rs, {_, _, _, A, _} <- maps:get(results, R)]) /
                    max(1, lists:sum([length(maps:get(drafted, R)) || R <- Rs])),
                draft_ms => Mean(draft_us),
                verify_ms => Mean(verify_us),
                rollback_ms => Mean(rollback_us)
            }
    end.

median(L) -> lists:nth((length(L) + 1) div 2, lists:sort(L)).

common(A, B) -> length(lists:takewhile(fun({X, Y}) -> X =:= Y end, lists:zip(A, B, trim))).

%% Four concurrent requests through erllama's public API, three of them
%% drafting with MTP: a request with eight tokens to go (it has no
%% guess near its end while the others have one), one cancelled after
%% 12 tokens whose sequence a new request then takes, and one without
%% MTP (it joins every shared verify with no guess). Each request's
%% tokens against the same prompt decoded without MTP (four requests
%% co-batched, with logprobs): the same tokens, up to a first difference
%% that may only come where the reference's top token leads the next by
%% less than ?CLEAR_LEAD nats (a skipped or repeated token, or a wrong
%% row, differs where the lead is clear); every drafting request drafts;
%% every request ends as asked; the group serves another request after.
mtp_scheduler(Config) ->
    serve(Config, maps:put(n_seq_max, 4, ?COPTS), fun(S, #{id := Id} = G, _R0) ->
        ok = erllama_tp_hosts:load_module(S, erllama_tp_mtp_sched),
        [P0, P1, P2, P3] = [chat(S, G, T) || T <- dec_prompts()],
        Mtp = #{speculative => #{type => mtp, n_max => 1}},
        Run = fun(Specs) -> peer:call(S, erllama_tp_mtp_sched, run, [Id, Specs], 1800000) end,
        Ref = Run([
            {I, P, #{response_tokens => 48, logprobs => 2}, none}
         || {I, P} <- lists:enumerate(0, [P0, P1, P2, P3])
        ]),
        Got = Run([
            {a, P0, Mtp#{response_tokens => 48}, none},
            {b, P1, Mtp#{response_tokens => 8}, none},
            {c, P2, Mtp#{response_tokens => 48},
                {cancel_after, 12, {d, P0, Mtp#{response_tokens => 48}, none}}},
            {e, P3, #{response_tokens => 48}, none}
        ]),
        Against = #{a => 0, b => 1, c => 2, d => 0, e => 3},
        Rows = [
            begin
                #{tokens := Ts, ending := End} = R = maps:get(Name, Got),
                #{tokens := RefTs, logprobs := RefLps} = maps:get(maps:get(Name, Against), Ref),
                #{
                    request => Name,
                    ending => End,
                    tokens => length(Ts),
                    against_reference => against(Ts, RefTs, RefLps),
                    mtp_rounds => maps:get(rounds, speculative(R), 0),
                    accepted => maps:get(accepted, speculative(R), 0),
                    ttft_ms => maps:get(ttft_ms, R)
                }
            end
         || Name <- [a, b, c, d, e]
        ],
        [ct:pal("~p", [Row]) || Row <- Rows],
        [?assertMatch({ok, N} when N >= ?MIN_SAME, A) || #{against_reference := A} <- Rows],
        [?assertEqual(done, E) || #{request := Q, ending := E} <- Rows, Q =/= c],
        ?assertEqual(cancelled, maps:get(ending, maps:get(c, Got))),
        [?assert(N > 0) || #{request := Q, mtp_rounds := N} <- Rows, lists:member(Q, [a, b, d])],
        ?assertMatch(
            #{tokens := [_ | _], ending := done},
            maps:get(z, Run([{z, P0, #{response_tokens => 4}, none}]))
        )
    end).

%% `{ok, Same}': the tokens agree with the reference up to the end, or
%% up to a first difference where the reference's lead is not clear
%% (Same tokens before it); `{differs_at, Pos, Lead}' where it is.
against(Ts, RefTs, RefLps) ->
    Pairs = lists:zip3(
        lists:sublist(Ts, length(RefTs)),
        lists:sublist(RefTs, length(Ts)),
        lists:sublist(RefLps, min(length(Ts), length(RefTs)))
    ),
    against(Pairs, 0).

against([], Same) ->
    {ok, Same};
against([{T, T, _} | More], Same) ->
    against(More, Same + 1);
against([{_, _, #{top := Top}} | _], Same) ->
    case lead(Top) of
        L when L >= ?CLEAR_LEAD -> {differs_at, Same + 1, L};
        _ -> {ok, Same}
    end.

lead([{_, L1}, {_, L2} | _]) -> L1 - L2;
lead(_) -> 0.0.

speculative(#{stats := #{speculative := Sp}}) -> Sp;
speculative(_) -> #{}.

%% Four concurrent requests through erllama's normal HTTP server
%% (erllama_server on the serving node, against the split model loaded
%% there, data in /tmp), greedy, 250 tokens each, by
%% scripts/glm_serving/bench_client.py (ERLLAMA_TP_BENCH_CLIENT) run on
%% the first host: ordinary batching against one MTP guess a request.
%% A warm-up leg each, then three repeats in alternating order. Per leg:
%% each request's draft rounds (the response's `speculative' block),
%% the aggregate tokens/s and each request's time to its first visible
%% text. Written as JSON to ERLLAMA_TP_BENCH_OUT.
server_bench(Config) ->
    serving_bench(Config, baseline).

early_stream_http(Config) ->
    case os:getenv("ERLLAMA_TP_EARLY_STREAM") of
        "0" -> serving_bench([{early_stream_token, false} | Config], early_stream);
        "1" -> serving_bench([{early_stream_token, true} | Config], early_stream);
        _ -> {skip, "set ERLLAMA_TP_EARLY_STREAM to 0 or 1"}
    end.

expert_dispatch_http(Config) ->
    serving_bench(Config, dispatch).

serving_bench(Config, Mode) ->
    Mtp = {mtp1, #{speculative => #{type => mtp, n_max => 1}}},
    {Cfgs, StreamsToRun, TraceStreams, BenchFile, TraceFile} =
        case Mode of
            baseline ->
                {[{ordinary, #{}}, Mtp], [1, 4], [1, 4], "erllama.bench.json", "first_text.json"};
            early_stream ->
                {[Mtp], [1, 4], [1, 4], "early_http.json", "early_first_text.json"};
            dispatch ->
                {[Mtp], [1, 3, 4], [3], "dispatch_http.json", "dispatch_widths.json"}
        end,
    {ok, Client} = file:read_file(os:getenv("ERLLAMA_TP_BENCH_CLIENT")),
    serve(Config, maps:put(n_seq_max, 4, ?COPTS), fun(S, #{id := Id}, R0) ->
        Url = start_server(S, 8090),
        ok = peer:call(S, file, write_file, ["/tmp/erllama_bench_client.py", Client]),
        Leg = fun(Name, Extra, Streams, Rep) ->
            K0 = mtp_stats(S, R0),
            Cmd = http_bench_cmd(Url, Id, Streams, Extra),
            Out = peer:call(S, os, cmd, [Cmd], 1800000),
            %% Rank 0's drafter over the leg: its rounds (one a tick
            %% that drafted, whatever the requests in it) and the time
            %% they spent drafting and verifying.
            K = diff(mtp_stats(S, R0), K0),
            L = json:decode(list_to_binary(lists:last(string:lexemes(Out, "\n")))),
            Rqs = maps:get(<<"requests">>, L),
            #{
                drafter => maps:with(
                    [rounds, drafted, accepted, draft_us, verify_us, rollback_us], K
                ),
                wall_s => maps:get(<<"wall">>, L),
                config => Name,
                repeat => Rep,
                streams => Streams,
                aggregate_tps => maps:get(<<"aggregate_tps">>, L),
                ttft_ms => [ttft_ms(R) || R <- Rqs],
                tokens => [maps:get(<<"completion_tokens">>, R) || R <- Rqs],
                draft_rounds => [rounds(R) || R <- Rqs],
                reasoning_bytes => lists:sum([maps:get(<<"reasoning_bytes">>, R) || R <- Rqs]),
                statuses => lists:usort([maps:get(<<"status">>, R) || R <- Rqs]),
                leg => L
            }
        end,
        _ = [Leg(N, E, St, 0) || {N, E} <- Cfgs, St <- StreamsToRun],
        Legs = [
            Leg(N, E, St, Rep)
         || Rep <- [1, 2, 3],
            {N, E} <-
                case Rep rem 2 of
                    1 -> Cfgs;
                    0 -> lists:reverse(Cfgs)
                end,
            St <-
                case Rep rem 2 of
                    1 -> StreamsToRun;
                    0 -> lists:reverse(StreamsToRun)
                end
        ],
        ok = erllama_tp_hosts:load_module(S, erllama_tp_first_text),
        FirstText = [
            begin
                Cmd = http_bench_cmd(Url, Id, St, Extra),
                Result = peer:call(S, erllama_tp_first_text, measure, [Cmd], 1800000),
                Result#{config => Name, streams => St}
            end
         || {Name, Extra} <- Cfgs, St <- TraceStreams
        ],
        ok = write_profile(Config, TraceFile, FirstText),
        [ct:pal("~p", [maps:remove(leg, L)]) || L <- Legs],
        OutFile = filename:join(
            os:getenv("ERLLAMA_TP_BENCH_OUT", ?config(priv_dir, Config)), BenchFile
        ),
        ok = file:write_file(OutFile, json:encode(#{legs => Legs})),
        [
            ?assertEqual(lists:duplicate(http_prompt_count(St), ?TOKENS), Ts)
         || #{streams := St, tokens := Ts} <- Legs
        ],
        [
            begin
                Starts = [maps:get(<<"start">>, R) || R <- Rs],
                Ends = [maps:get(<<"end">>, R) || R <- Rs],
                ?assert(lists:max(Starts) < lists:min(Ends))
            end
         || #{streams := St, leg := #{<<"requests">> := Rs}} <- Legs, St > 1
        ],
        case Mode of
            dispatch ->
                [#{batch_widths := Widths}] = FirstText,
                ?assert(
                    lists:any(fun(#{rows := N, rounds := C}) -> N =:= 6 andalso C > 0 end, Widths)
                );
            early_stream ->
                Expected = ?config(early_stream_token, Config),
                [
                    ?assertEqual(
                        Expected,
                        lists:any(
                            fun(Span) -> maps:get(phase, Span) =:= sampled_prefill end, Spans
                        )
                    )
                 || #{spans := Spans} <- FirstText
                ],
                check_early_stream(Config, S, Id, Expected);
            baseline ->
                ok
        end,
        [?assertEqual([200], St) || #{statuses := St} <- Legs],
        [
            begin
                ?assert(is_number(maps:get(<<"ttft">>, R))),
                ?assert(maps:get(<<"text_bytes">>, R) > 0),
                ?assertEqual(false, maps:is_key(<<"error">>, R)),
                ?assert(lists:member(maps:get(<<"cached_tokens">>, R), [0, null]))
            end
         || #{leg := #{<<"requests">> := Requests}} <- Legs, R <- Requests
        ],
        [?assertEqual(0, B) || #{reasoning_bytes := B} <- Legs],
        [
            [?assert(R > 0) || R <- Rounds]
         || #{config := mtp1, draft_rounds := Rounds} <- Legs
        ],
        ct:pal("results: ~s", [OutFile])
    end).

check_early_stream(Config, S, Id, Expected) ->
    G = #{id => Id},
    Opts = #{temperature => 0.0, speculative => #{type => mtp, n_max => 1}},
    ok = erllama_tp_hosts:load_module(S, erllama_early_stream_check),
    ok = peer:call(S, erllama_early_stream_check, cancel, [Id, Opts, Expected], 120000),
    Tokens = [
        begin
            #{stats := #{generated := Ids, finish_reason := length}} =
                run(S, G, chat(S, G, Prompt), ?TOKENS, Opts),
            ?assertEqual(?TOKENS, length(Ids)),
            Ids
        end
     || Prompt <- dec_prompts()
    ],
    write_profile(Config, "early_token_ids.json", Tokens).

http_bench_cmd(Url, Id, Streams, Extra) ->
    lists:flatten(
        io_lib:format(
            "python3 -I /tmp/erllama_bench_client.py ~s ~s ~b reasoning_effort '~s' ~b",
            [Url, Id, Streams, json:encode(Extra), http_prompt_count(Streams)]
        )
    ).

http_prompt_count(3) -> 3;
http_prompt_count(_) -> 4.

rounds(#{<<"speculative">> := #{<<"rounds">> := N}}) -> N;
rounds(_) -> 0.

ttft_ms(#{<<"ttft">> := null}) -> none;
ttft_ms(#{<<"ttft">> := T}) -> round(T * 10000) / 10.

%% erllama_server on the serving node, its OpenAI endpoint on
%% 127.0.0.1:`Port' of the first host, its data in /tmp (never the
%% user's data directory). It serves the models loaded on the node by
%% their id.
start_server(S, Port) ->
    Home = peer:call(S, os, getenv, ["HOME"]),
    Pattern = filename:join([Home, erllama_tp_hosts:checkout(), "_build/test/lib/*/ebin"]),
    Libs = peer:call(S, filelib, wildcard, [Pattern]),
    ok = peer:call(S, code, add_pathsa, [Libs]),
    Data = "/tmp/erllama_bench_data_" ++ integer_to_list(erlang:unique_integer([positive])),
    [
        ok = peer:call(S, application, set_env, [erllama_server, K, V])
     || {K, V} <- [{http, #{port => Port, ip => {127, 0, 0, 1}}}, {data_dir, Data}]
    ],
    {ok, _} = peer:call(S, application, ensure_all_started, [erllama_server], 60000),
    "http://127.0.0.1:" ++ integer_to_list(Port).

%% The cache with MTP, through erllama's HTTP server: a two-turn
%% conversation on the split model with the KV cache on. Turn one drafts
%% and its finish saves a checkpoint; its sequence is released when it
%% ends, so turn two (the conversation so far and a new message) cannot
%% use the live state: it restores the checkpoint on every rank, prefills
%% the rest, returns visible content and drafts again.
cache_multiturn(Config) ->
    serve(Config, maps:put(n_seq_max, 4, ?COPTS), ?CACHE_POLICY, fun(S, #{id := Id}, R0) ->
        Url = start_server(S, 8091) ++ "/v1/chat/completions",
        {ok, _} = peer:call(S, application, ensure_all_started, [inets]),
        Chat = fun(Msgs) ->
            Body = json:encode(#{
                model => Id,
                messages => Msgs,
                temperature => 0.0,
                max_tokens => 96,
                reasoning_effort => <<"none">>,
                speculative => #{type => mtp, n_max => 1}
            }),
            {ok, {{_, 200, _}, _, Resp}} = peer:call(
                S,
                httpc,
                request,
                [
                    post,
                    {Url, [], "application/json", Body},
                    [{timeout, 600000}],
                    [{body_format, binary}]
                ],
                700000
            ),
            #{<<"choices">> := [#{<<"message">> := M}]} = R = json:decode(Resp),
            {M, R, peer:call(S, erllama, last_cache_hit, [Id])}
        end,
        User1 = #{role => user, content => lists:nth(1, dec_prompts())},
        {M1, R1, Hit1} = Chat([User1]),
        User2 = #{role => user, content => <<"Now say the same in one sentence.">>},
        Ck0 = peer:call(S, erllama_tp_rank, checkpoint_stats, [R0]),
        timer:sleep(3000),
        {M2, R2, Hit2} = Chat([
            User1, #{role => assistant, content => maps:get(<<"content">>, M1)}, User2
        ]),
        Ck = peer:call(S, erllama_tp_rank, checkpoint_stats, [R0]),
        #{<<"usage">> := #{<<"prompt_tokens">> := P1}} = R1,
        Turn = fun(M, R, Hit) ->
            #{
                content_bytes => byte_size(maps:get(<<"content">>, M)),
                reasoning => maps:is_key(<<"reasoning_content">>, M),
                speculative => maps:get(<<"speculative">>, R, none),
                usage => maps:get(<<"usage">>, R),
                cache_hit => Hit
            }
        end,
        T1 = Turn(M1, R1, Hit1),
        T2 = Turn(M2, R2, Hit2),
        ct:pal("turn 1: ~p~nturn 2: ~p~ncheckpoints on rank 0 before turn 2: ~p~nafter: ~p", [
            T1, T2, Ck0, Ck
        ]),
        [
            begin
                ?assert(Bytes > 0),
                ?assertNot(Reasoning),
                ?assertMatch(#{<<"rounds">> := N} when N > 0, Spec)
            end
         || #{content_bytes := Bytes, reasoning := Reasoning, speculative := Spec} <- [T1, T2]
        ],
        ?assertMatch({ok, #{kind := cold}}, Hit1),
        {ok, #{kind := Kind, prefix_len := Prefix}} = Hit2,
        ?assertNotEqual(cold, Kind),
        ?assert(Prefix >= P1),
        ?assertMatch(#{unpack := ok}, Ck)
    end).

%% One sampler given for two sequences of a batched MTP round: badarg
%% (each item's sampler is locked once, so a repeated one would lock its
%% mutex twice while the context is locked), and the context then serves
%% the same round with a sampler each. On one host's GPU
%% (ERLLAMA_TP_GLM_ONE: a GLM-5.3-Flash GGUF that fits one GB10, and the
%% MTP head), through the NIF in the calling process.
mtp_batch_repeated_sampler(Config) ->
    One =
        case os:getenv("ERLLAMA_TP_GLM_ONE") of
            false -> exit({skip, "set ERLLAMA_TP_GLM_ONE to a GLM GGUF that fits one GPU"});
            V -> V
        end,
    [Host | _] = ?config(hosts, Config),
    {P, _} = erllama_tp_hosts:start_peer(
        list_to_atom("erllama_tp_dup_" ++ integer_to_list(erlang:unique_integer([positive]))),
        Host,
        "erllama_tp_dup"
    ),
    try
        ok = erllama_tp_hosts:load_module(P, erllama_tp_mtp_dup),
        R = peer:call(
            P,
            erllama_tp_mtp_dup,
            run,
            [erllama_tp_hosts:home(P, One), erllama_tp_hosts:home(P, ?config(mtp, Config))],
            1800000
        ),
        ct:pal("~p", [R]),
        ?assertMatch(#{repeated := badarg}, R),
        ?assertMatch(#{next := {ok, [{0, [_ | _], _, _, _}, {1, [_ | _], _, _, _}], _}}, R)
    after
        peer:stop(P)
    end.

%% A batched MTP round with mixed samplers names the sequence it refuses
%% (a drafting sampler that is not greedy, or one with logprobs), in
%% either position, and leaves the rows intact: the next rounds, with
%% the other sequence joining without guesses, run and keep drafting
%% for the greedy one. On one host's GPU (ERLLAMA_TP_GLM_ONE), through
%% the NIF in the calling process.
mtp_batch_refusal_names_sequence(Config) ->
    One =
        case os:getenv("ERLLAMA_TP_GLM_ONE") of
            false -> exit({skip, "set ERLLAMA_TP_GLM_ONE to a GLM GGUF that fits one GPU"});
            V -> V
        end,
    [Host | _] = ?config(hosts, Config),
    {P, _} = erllama_tp_hosts:start_peer(
        list_to_atom("erllama_tp_refusal_" ++ integer_to_list(erlang:unique_integer([positive]))),
        Host,
        "erllama_tp_refusal"
    ),
    try
        ok = erllama_tp_hosts:load_module(P, erllama_tp_mtp_refusal),
        R = peer:call(
            P,
            erllama_tp_mtp_refusal,
            run,
            [erllama_tp_hosts:home(P, One), erllama_tp_hosts:home(P, ?config(mtp, Config))],
            1800000
        ),
        ct:pal("~p", [R]),
        ?assertMatch(#{not_greedy_second := {error, {not_greedy, 1}}}, R),
        ?assertMatch(#{not_greedy_first := {error, {not_greedy, 0}}}, R),
        ?assertMatch(#{not_supported := {error, {not_supported, 1}}}, R),
        [
            begin
                {ok, [{0, C0, _, _, N0}, {1, C1, _, _, 0}], _} = maps:get(K, R),
                ?assert(N0 > 0),
                ?assert(length(C0) >= 1),
                ?assertEqual(1, length(C1))
            end
         || K <- [next, again]
        ]
    after
        peer:stop(P)
    end.

%% -----------------------------------------------------------------------------

serve(Config, Fun) ->
    serve(Config, ?COPTS, Fun).

serve(Config, COpts, Fun) ->
    serve(Config, COpts, ?NO_CACHE, Fun).

serve(Config, COpts, Policy, Fun) ->
    Hosts = ?config(hosts, Config),
    os:putenv("ERLLAMA_TP_MODEL", ?config(model, Config)),
    erllama_tp_hosts:with_serving(Hosts, fun(S) ->
        G0 = erllama_tp_hosts:form(Hosts, S, 1),
        [P0 | _] = Peers = maps:get(rank_peers, G0),
        Before = [avail(P) || P <- Peers],
        G = erllama_tp_hosts:load(
            G0,
            Policy,
            #{
                model_opts => model_opts(),
                context_opts => COpts,
                early_stream_token => proplists:get_value(early_stream_token, Config, false),
                tp_call_timeout => 3600000,
                draft_model => erllama_tp_hosts:home(P0, ?config(mtp, Config)),
                draft_model_opts => #{load_mode => direct_io}
            },
            3600000
        ),
        After = [avail(P) || P <- Peers],
        ct:pal(
            "loaded with the MTP head on rank 0: memory available per rank ~w GB before, ~w GB after",
            [
                [round(B / 1.0e9) || B <- Before], [round(A / 1.0e9) || A <- After]
            ]
        ),
        try
            Fun(S, G, hd(maps:get(rank_pids, G)))
        after
            erllama_tp_hosts:stop_group(G)
        end
    end).

refused_trim_keeps_group(Config) ->
    serve(Config, maps:put(n_rs_seq, 0, ?COPTS), fun(S, G, R0) ->
        Result = fun() -> erllama_tp_hosts:complete(S, G, <<"The quick brown fox">>) end,
        Before = Result(),
        {ok, [{0, prefilled}]} = peer:call(
            S,
            erllama_tp_rank,
            backend,
            [R0, step, [[{0, {prefill, lists:seq(1001, 1008)}}]]]
        ),
        {error, unpack_failed} = peer:call(
            S,
            erllama_tp_rank,
            backend,
            [R0, seq_rm_last, [0, 2]]
        ),
        ok = peer:call(S, erllama_tp_rank, backend, [R0, seq_rm, [0]]),
        ?assertEqual(Before, Result())
    end).

%% A finished request's cells leave the drafter as well as the target.
%% The drafter's context has the target's 512 cells. Request 0 (400
%% tokens and a few rounds) ends and its sequence is removed, as the
%% scheduler does; request 1 (300 tokens, prefilled in pieces as a long
%% prompt is) then only fits in the drafter if request 0's cells went
%% too. A drafter that runs out of cells part way lags the target and
%% fails every later catch-up and draft: no guesses at all.
drafter_follows_seq_rm(Config) ->
    COpts = maps:merge(?COPTS, #{n_ctx => 512, n_batch => 512}),
    serve(Config, COpts, fun(S, G, R0) ->
        Be = fun(F, A) -> peer:call(S, erllama_tp_rank, backend, [R0, F, A], 600000) end,
        Text = fun(Ps) ->
            iolist_to_binary(lists:join(<<" ">>, lists:append(lists:duplicate(10, Ps))))
        end,
        Toks0 = chat(S, G, Text(dec_prompts())),
        Toks1 = chat(S, G, Text(lists:reverse(dec_prompts()))),
        ?assert(length(Toks0) >= 400 andalso length(Toks1) >= 300),
        {ok, Sm0} = Be(sampler_new, [#{temperature => 0.0}]),
        {ok, Sm1} = Be(sampler_new, [#{temperature => 0.0}]),
        {ok, Mtp} = Be(spec_new, [#{type => mtp, n_max => 2}]),
        Prefill = fun(Q, Toks) ->
            [{ok, [{Q, prefilled}]} = Be(step, [[{Q, {prefill, P}}]]) || P <- pieces(Toks, 32)]
        end,
        Rounds = fun(Q, Sm, N) ->
            [{ok, [_], _} = Be(mtp_step_batch, [Mtp, [{Sm, Q, auto}], 2]) || _ <- lists:seq(1, N)]
        end,
        K0 = mtp_stats(S, R0),
        Prefill(0, lists:sublist(Toks0, 400)),
        _ = Rounds(0, Sm0, 4),
        First = diff(mtp_stats(S, R0), K0),
        ok = Be(seq_rm, [0]),
        K1 = mtp_stats(S, R0),
        Prefill(1, lists:sublist(Toks1, 300)),
        _ = Rounds(1, Sm1, 6),
        Second = diff(mtp_stats(S, R0), K1),
        Counters = fun(K) ->
            maps:with([rounds, drafted, accepted, process_failures, misaligned], K)
        end,
        ct:pal("request 0: ~p~nrequest 1, after request 0 was removed: ~p", [
            Counters(First), Counters(Second)
        ]),
        ?assert(maps:get(drafted, First) > 0),
        case Second of
            #{drafted := D, process_failures := 0, misaligned := 0} when D > 0 ->
                ok;
            _ ->
                ct:fail("request 1 should draft with no catch-up failure or misaligned round: ~p", [
                    Counters(Second)
                ])
        end
    end).

pieces(L, N) when length(L) =< N -> [L];
pieces(L, N) ->
    {H, T} = lists:split(N, L),
    [H | pieces(T, N)].

model_opts() ->
    case os:getenv("ERLLAMA_TP_MTP_SPLIT") of
        false -> ?MOPTS;
        V -> maps:put(tensor_split, [list_to_float(F) || F <- string:lexemes(V, ",")], ?MOPTS)
    end.

run(S, #{id := Id}, Prompt, Max, Opts) ->
    peer:call(S, erllama_tp_stream, run, [Id, Prompt, Max, infinity, Opts], 600000).

mtp_stats(S, R0) ->
    case peer:call(S, gen_server, call, [R0, {hosting, {mtp, stats}}, 60000], 70000) of
        [K] -> K;
        [] -> #{}
    end.

diff(B, A) ->
    maps:map(fun(K, V) -> V - maps:get(K, A, 0) end, B).

dec_prompts() ->
    [
        <<"Write five detailed paragraphs about the history of ocean navigation.">>,
        <<"Explain how a modern operating system schedules threads. Be thorough and use several paragraphs.">>,
        <<"Describe the engineering of suspension bridges in five paragraphs.">>,
        <<"Write five paragraphs on the development of the printing press and its consequences.">>
    ].

chat(S, #{id := Id}, Text) ->
    peer:call(S, erllama_tp_stream, chat_tokens, [Id, Text], 60000).

rate(#{gaps_ms := []}) -> 0.0;
rate(#{gaps_ms := Gaps}) -> length(Gaps) / lists:sum(Gaps) * 1000.

mean(L) -> lists:sum(L) / max(1, length(L)).

avail(P) ->
    {ok, Bin} = peer:call(P, file, read_file, ["/proc/meminfo"]),
    {match, [Kb]} = re:run(Bin, "MemAvailable:\\s+([0-9]+) kB", [{capture, all_but_first, binary}]),
    binary_to_integer(Kb) * 1024.
