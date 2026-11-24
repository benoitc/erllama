%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% Opt-in, on CUDA hosts (ERLLAMA_TP_HOSTS) with their GPUs free: MTP
%% speculative decoding of GLM-5.3-Flash split over the group. Rank 0
%% drafts two tokens a round with the model's MTP head on its own GPU;
%% the round is one 3-row batch on every rank, and a rejected draft is
%% taken back with the recurrent-state snapshots (n_rs_seq 2 on every
%% rank).
%%
%%   ERLLAMA_TP_GLM      the GGUF to serve (the first part of a split one)
%%   ERLLAMA_TP_GLM_MTP  the companion MTP GGUF, on the first host
%%   ERLLAMA_TP_MTP_SPLIT  optional shares of the model per rank (e.g.
%%                         "0.46,0.54"), to leave rank 0 room for the
%%                         MTP head
%%
%% Paths are relative to the hosts' home.
-module(erllama_tp_mtp_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([all/0, init_per_suite/1, end_per_suite/1]).
-export([mtp_decode/1, divergence_margin/1, rollback_state_matches/1, verify_profile/1]).
-export([kernel_profile/1, quality_nll/1, quality_set/1, mtp_guesses/1, server_bench/1]).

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
-define(TOKENS, 250).

all() ->
    [
        mtp_decode,
        divergence_margin,
        rollback_state_matches,
        verify_profile,
        kernel_profile,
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

%% Matching positions do not show that a rollback restored the right
%% state. For the round deciding each prompt's first divergence from
%% ordinary decoding, and the first rounds after a rejection: rebuild
%% the exact prefix the live MTP run had before the round in a fresh
%% group's context (one prefill), decode the same tokens in one batch
%% with every row out, and compare every row with the live run's (its
%% greedy choice and the logits of the live top 8). The batch shape and
%% row are the live ones, so only the state the rounds before left can
%% differ (and the prefix's own rounding: one prefill against rounds).
%% Tolerances, set before the run: a fresh greedy choice may differ
%% only where the live top two are within 0.5; the top-8 logits within
%% 2.0 (the largest difference seen between batch shapes was 1.62).
rollback_state_matches(Config) ->
    Live = serve(Config, fun(S, G, R0) ->
        Prompts = [chat(S, G, T) || T <- dec_prompts()],
        %% The drafter exists from the first MTP request.
        _ = run(S, G, hd(Prompts), 16, ?MTP),
        [live_rounds(S, G, R0, P) || P <- Prompts]
    end),
    Checks = with_group(Config, ?COPTS, fun(G) ->
        lists:append([[replay(G, P, B, T) || T <- Targets] || {P, B, Targets} <- Live])
    end),
    ct:pal(
        "{why, after a rejection, position, row, live / fresh choice, live top-two margin, max |diff| over the live top 8}:~n~p",
        [Checks]
    ),
    [
        begin
            ?assert(Diff =< 2.0),
            ?assert(LiveTok =:= FreshTok orelse Margin =< 0.5)
        end
     || {_, _, _, _, {LiveTok, FreshTok}, Margin, Diff} <- Checks
    ],
    ?assert(lists:any(fun({_, After, _, _, _, _, _}) -> After end, Checks)).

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
    {P, B, Div ++ After}.

replay(
    G, P, B, {Why, AfterRej, #{pos := Pos, tokens := Toks, n_acc := Acc, rows := LiveRows}, Row}
) ->
    L = length(P),
    %% The round's kept tokens are the MTP run's at its position.
    ?assertEqual(lists:sublist(Toks, Acc + 1), lists:sublist(B, Pos - L + 1, Acc + 1)),
    {_, ok} = op(G, {drop, 0}),
    {_, {ok, _}} = op(G, {decode, 0, P ++ lists:sublist(B, Pos - L), false}),
    {_, {ok, Bin}} = op(G, {decode, 0, Toks, true}),
    Fresh = lists:nth(Row + 1, rows(Bin, length(Toks))),
    Live = lists:nth(Row + 1, LiveRows),
    [{LiveTok, V1}, {_, V2} | _] = Live,
    Diff = lists:max([abs(V - logit(Fresh, Id)) || {Id, V} <- Live]),
    {Why, AfterRej, Pos + Row, Row, {LiveTok, argmax(Fresh)}, V1 - V2, Diff}.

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

%% Per-kernel GPU time of one token, three repeated tokens and three
%% distinct tokens (the prefix's greedy continuation, as a verify batch
%% has), every decode from the same 100-token prefix (copied from a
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
                hd(proplists:get_value(Name, Traces)),
                lists:last(proplists:get_value(Name, Traces))
            ]
        )
     || {Name, _} <- Wall
    ],
    ok.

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

%% Through erllama's normal HTTP server (erllama_server, started on the
%% serving node against the split model already loaded there, data in
%% /tmp): ordinary decoding, one MTP guess and two, at one stream (the
%% four prompts one after another) and four (all at once), greedy, 250
%% tokens, by scripts/glm_serving/bench_client.py (ERLLAMA_TP_BENCH_CLIENT)
%% run on the first host. One warm-up leg per configuration, then three
%% repeats with the configuration order rotated and the stream counts
%% alternated. Rank 0's drafter counters around each leg show whether
%% MTP drafted (it drafts only while one request is active). Legs are
%% written as JSON to ERLLAMA_TP_BENCH_OUT (default: the private dir).
server_bench(Config) ->
    {ok, Client} = file:read_file(os:getenv("ERLLAMA_TP_BENCH_CLIENT")),
    serve(Config, maps:put(n_seq_max, 4, ?COPTS), fun(S, #{id := Id}, R0) ->
        Url = start_server(S, 8090),
        ok = peer:call(S, file, write_file, ["/tmp/erllama_bench_client.py", Client]),
        %% The benchmark's own thinking-off payload, once: the reply must
        %% arrive as content, with no reasoning, or nothing is measured.
        ProbeCmd = lists:flatten(
            io_lib:format(
                "python3 -I /tmp/erllama_bench_client.py ~s ~s probe reasoning_effort '{}'", [
                    Url, Id
                ]
            )
        ),
        ProbeOut = peer:call(S, os, cmd, [ProbeCmd], 600000),
        Probe = json:decode(list_to_binary(lists:last(string:lexemes(ProbeOut, "\n")))),
        ct:pal("probe: ~p", [Probe]),
        ?assertMatch(#{<<"status">> := 200, <<"reasoning_bytes">> := 0}, Probe),
        ?assert(maps:get(<<"text_bytes">>, Probe) > 0),
        Cfgs = [
            {ordinary, #{}},
            {mtp1, #{speculative => #{type => mtp, n_max => 1}}},
            {mtp2, #{speculative => #{type => mtp, n_max => 2}}}
        ],
        Leg = fun(Name, Extra, Streams, Rep) ->
            K0 = mtp_stats(S, R0),
            Cmd = lists:flatten(
                io_lib:format(
                    "python3 -I /tmp/erllama_bench_client.py ~s ~s ~b reasoning_effort '~s'",
                    [Url, Id, Streams, json:encode(Extra)]
                )
            ),
            Out = peer:call(S, os, cmd, [Cmd], 1800000),
            K1 = mtp_stats(S, R0),
            Drafter =
                case {K0, K1} of
                    {_, #{}} when map_size(K1) =:= 0 -> #{};
                    {#{rounds := A}, #{rounds := B}} when B >= A -> diff(K1, K0);
                    _ -> K1
                end,
            #{
                system => erllama,
                config => Name,
                streams => Streams,
                repeat => Rep,
                leg => json:decode(list_to_binary(lists:last(string:lexemes(Out, "\n")))),
                drafter => maps:with([rounds, drafted, accepted, verify_us, draft_us], Drafter)
            }
        end,
        Warm = [Leg(N, E, 4, 0) || {N, E} <- Cfgs],
        Orders = [[1, 2, 3], [2, 3, 1], [3, 1, 2]],
        Legs = lists:append([
            [
                Leg(N, E, St, Rep)
             || I <- Order,
                {N, E} <- [lists:nth(I, Cfgs)],
                St <-
                    case Rep rem 2 of
                        1 -> [1, 4];
                        0 -> [4, 1]
                    end
            ]
         || {Rep, Order} <- lists:enumerate(Orders)
        ]),
        OutFile = filename:join(
            os:getenv("ERLLAMA_TP_BENCH_OUT", ?config(priv_dir, Config)), "erllama.bench.json"
        ),
        ok = file:write_file(
            OutFile,
            json:encode(#{
                model => list_to_binary(?config(model, Config)), warm => Warm, legs => Legs
            })
        ),
        [
            ct:pal(
                "~p ~b stream(s) rep ~b: ~.1f tokens/s aggregate, ttft ~p, tokens ~p, drafter ~p", [
                    maps:get(config, L),
                    maps:get(streams, L),
                    maps:get(repeat, L),
                    maps:get(<<"aggregate_tps">>, maps:get(leg, L)),
                    [
                        ttft_ms(Rq)
                     || Rq <- maps:get(<<"requests">>, maps:get(leg, L))
                    ],
                    [
                        maps:get(<<"completion_tokens">>, Rq)
                     || Rq <- maps:get(<<"requests">>, maps:get(leg, L))
                    ],
                    maps:get(drafter, L)
                ]
            )
         || L <- Legs
        ],
        ct:pal("results: ~s", [OutFile])
    end).

ttft_ms(#{<<"ttft">> := null}) -> none;
ttft_ms(#{<<"ttft">> := T}) -> round1(T * 1000).

%% erllama_server on the serving node, its OpenAI endpoint on
%% 127.0.0.1:`Port' of the first host, its data in /tmp (never the
%% user's data directory). It serves the models loaded on the node by
%% their id.
start_server(S, Port) ->
    Home = peer:call(S, os, getenv, ["HOME"]),
    Libs = peer:call(S, filelib, wildcard, [Home ++ "/erllama-tp/erllama/_build/test/lib/*/ebin"]),
    ok = peer:call(S, code, add_pathsa, [Libs]),
    Data = "/tmp/erllama_bench_data_" ++ integer_to_list(erlang:unique_integer([positive])),
    [
        ok = peer:call(S, application, set_env, [erllama_server, K, V])
     || {K, V} <- [{http, #{port => Port, ip => {127, 0, 0, 1}}}, {data_dir, Data}]
    ],
    {ok, _} = peer:call(S, application, ensure_all_started, [erllama_server], 60000),
    "http://127.0.0.1:" ++ integer_to_list(Port).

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
kp_shapes(#{peer0 := P0, path := Path} = G) ->
    Text = iolist_to_binary(lists:duplicate(10, hd(dec_prompts()))),
    Prompt = lists:sublist(peer:call(P0, erllama_tp_glm_ref, tokenize, [Path, Text]), 100),
    {_, ok} = op(G, {drop, 1}),
    {_, {ok, L0}} = op(G, {decode, 1, Prompt, false}),
    T1 = argmax(L0),
    {_, ok} = op(G, {cp, 1, 0}),
    {_, {ok, L1}} = op(G, {decode, 0, [T1], false}),
    T2 = argmax(L1),
    {_, {ok, L2}} = op(G, {decode, 0, [T2], false}),
    T3 = argmax(L2),
    {_, ok} = op(G, {drop, 0}),
    [
        {one, [T1], false},
        {distinct2, [T1, T2], true},
        {same, [T1, T1, T1], true},
        {distinct, [T1, T2, T3], true}
    ].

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
    [ok = peer:call(P, file, write_file, ["/tmp/erllama_nsys_summary.py", Py]) || {P, _} <- Ranks],
    Traces = [
        begin
            _ = [kp_once(G, Toks, All) || _ <- lists:seq(1, 3)],
            [
                nsys(
                    P,
                    I,
                    "start --session=erllama_tp~b -o /tmp/erllama_prof_~s_r~b --force-overwrite=true",
                    [I, Name, I]
                )
             || {I, {P, _}} <- Indexed
            ],
            _ = [kp_once(G, Toks, All) || _ <- lists:seq(1, 10)],
            [nsys(P, I, "stop --session=erllama_tp~b", [I]) || {I, {P, _}} <- Indexed],
            {Name, [
                summary(P, io_lib:format("trace /tmp/erllama_prof_~s_r~b.nsys-rep", [Name, I]))
             || {I, {P, _}} <- Indexed
            ]}
        end
     || {Name, Toks, All} <- kp_shapes(G)
    ],
    Base = erllama_tp_hosts:home(P0, filename:dirname(Model)),
    Files = lists:sort(
        peer:call(P0, filelib, wildcard, [filename:join(Base, "GLM-5.3-Flash-Q4_K-*.gguf")])
    ),
    {Traces, summary(P0, ["gguf" | [[" ", F] || F <- Files]])}.

nsys(P, _I, Fmt, Args) ->
    peer:call(P, os, cmd, ["nsys " ++ lists:flatten(io_lib:format(Fmt, Args)) ++ " 2>&1"], 600000).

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
    {lists:usort(Per) =:= [hd(Per)], Stats}.

%% One decode on every rank: the slowest rank's wall ms, each rank's
%% llama_decode ms, rank 0's logits-sum ms.
timed_decode(#{ranks := Ranks}, Toks, All) ->
    Res = erllama_tp_hosts:parallel([
        fun() -> peer:call(P, erllama_tp_rank, seq_op, [R, {decode, 0, Toks, All}], 600000) end
     || {P, R} <- Ranks
    ]),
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

median(L) -> lists:nth((length(L) + 1) div 2, lists:sort(L)).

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
            [catch peer:stop(P) || P <- Peers]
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

%% -----------------------------------------------------------------------------

serve(Config, Fun) ->
    serve(Config, ?COPTS, Fun).

serve(Config, COpts, Fun) ->
    Hosts = ?config(hosts, Config),
    os:putenv("ERLLAMA_TP_MODEL", ?config(model, Config)),
    erllama_tp_hosts:with_serving(Hosts, fun(S) ->
        G0 = erllama_tp_hosts:form(Hosts, S, 1),
        [P0 | _] = Peers = maps:get(rank_peers, G0),
        Before = [avail(P) || P <- Peers],
        G = erllama_tp_hosts:load(
            G0,
            ?NO_CACHE,
            #{
                model_opts => model_opts(),
                context_opts => COpts,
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
