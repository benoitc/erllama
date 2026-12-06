%% Split GLM-5.3-Flash Q4_K with one MTP guess through erllama_server:
%% the four fixed prompts at once (four users) and one after another (one
%% user), greedy, thinking off, 250 tokens, cache off. Every leg clears
%% both ranks' forward timings first and saves them with the HTTP result.
%% Legs alternate staged and in-place logits sums.
-module(tp_timing).
-export([run/0, clock/2]).

run() ->
    Suite = erllama_tp_mtp_SUITE,
    Config = Suite:init_per_suite([{early_stream_token, true}]),
    Context = #{
        n_ctx => 4096, n_batch => 1024, n_seq_max => 4, n_rs_seq => 2,
        kv_unified => true, flash_attn => enabled
    },
    Suite:serve(Config, Context, fun(S, Group, _Rank0) ->
        ok = erllama_tp_hosts:load_module(S, ?MODULE),
        Ranks = maps:get(rank_pids, Group),
        Dir = os:getenv("TPT_DIR"),
        Repeats = list_to_integer(os:getenv("TPT_REPEATS", "4")),
        Pinned = [maps:get(pinned_output, element(2, peer:call(S, erllama_tp_rank, stats, [R])))
                  || R <- Ranks],
        Url = Suite:start_server(S, 8093),
        Id = maps:get(id, Group),
        Base = "python3 -I " ++ os:getenv("TPT_CLIENT") ++ " " ++ Url ++ " " ++ binary_to_list(Id),
        Spec = "{\"speculative\":{\"type\":\"mtp\",\"n_max\":1}",
        %% One-time costs first, through a direct call (the HTTP listener
        %% closes a connection silent for five minutes), then one request.
        W0 = erlang:monotonic_time(millisecond),
        {ok, #{generated := _}} = peer:call(S, erllama, complete,
            [Id, <<"Hello">>, #{response_tokens => 1, speculative => false}], 3600000),
        LoadMs = erlang:monotonic_time(millisecond) - W0,
        First = json:decode(list_to_binary(peer:call(S, os, cmd,
            [Base ++ " probe reasoning_effort '" ++ Spec ++ ",\"max_tokens\":16}'"], 1800000))),
        #{<<"status">> := 200} = First,
        Clock = peer:call(S, ?MODULE, clock, [node(lists:last(Ranks)), 50]),
        save(Dir, "first", #{load_ms => LoadMs, http => First, pinned_output => Pinned,
                             clock => Clock}),
        Modes = case lists:all(fun(P) -> P end, Pinned) of
            true -> [staged, in_place];
            false -> [staged]
        end,
        Plan = [{4, staged, 0}] ++
            [{N, M, I} || N <- [4, 1], I <- lists:seq(1, Repeats), M <- Modes],
        [leg(S, Ranks, Base, Spec, Dir, L) || L <- Plan],
        [{_, ok} = peer:call(S, erllama_tp_rank, seq_op, [R, {logits, staged}]) || R <- Ranks],
        save(Dir, "clock-after", peer:call(S, ?MODULE, clock, [node(lists:last(Ranks)), 50])),
        ok
    end).

leg(S, Ranks, Base, Spec, Dir, {Streams, Mode, I}) ->
    Tag = lists:flatten(io_lib:format("s~b-~s-~b", [Streams, Mode, I])),
    [{_, ok} = peer:call(S, erllama_tp_rank, seq_op, [R, {logits, Mode}]) || R <- Ranks],
    _ = timings(S, Ranks),
    Raw = peer:call(S, os, cmd,
        [Base ++ " " ++ integer_to_list(Streams) ++ " reasoning_effort '" ++ Spec ++ "}'"], 900000),
    T = timings(S, Ranks),
    L = json:decode(list_to_binary(Raw)),
    save(Dir, Tag, #{streams => Streams, mode => Mode, http => L, timings => T}),
    #{<<"requests">> := Reqs} = L,
    4 = length(Reqs),
    [#{<<"status">> := 200, <<"completion_tokens">> := 250, <<"reasoning_bytes">> := 0}
     = Q || Q <- Reqs],
    [A, B] = [maps:get(records, X) || X <- T],
    Shape = fun(R) -> {maps:get(index, R), maps:get(rows, R), maps:get(reductions, R),
                       maps:get(logits_chunks, R)} end,
    true = length(A) > 0,
    true = [Shape(R) || R <- A] =:= [Shape(R) || R <- B],
    [0, 0] = [maps:get(dropped, X) || X <- T],
    io:format("~s ~.2f tokens/s, ~b forwards~n", [Tag, maps:get(<<"aggregate_tps">>, L), length(A)]).

timings(S, Ranks) ->
    [begin
         {_, {ok, M}} = peer:call(S, erllama_tp_rank, seq_op, [R, {timings, true}]),
         M
     end || R <- Ranks].

%% The other node's realtime clock minus this one's, in nanoseconds, from
%% the round trip of `N' calls with the shortest round trip.
clock(Node, N) ->
    Samples = [begin
                   T0 = os:system_time(nanosecond),
                   R = erpc:call(Node, os, system_time, [nanosecond]),
                   T1 = os:system_time(nanosecond),
                   {T1 - T0, R - (T0 + T1) div 2}
               end || _ <- lists:seq(1, N)],
    {Rtt, Offset} = lists:min(Samples),
    #{rtt_ns => Rtt, offset_ns => Offset}.

save(Dir, Name, Content) ->
    ok = file:write_file(filename:join(Dir, Name ++ ".json"), json:encode(Content)).
