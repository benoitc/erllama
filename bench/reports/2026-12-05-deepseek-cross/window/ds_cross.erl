%% Matched HTTP legs on split DeepSeek V4 Flash: four prompts one after
%% another (one user) and all four at once (four users), greedy, thinking
%% off, 250 tokens, cache off.
-module(ds_cross).
-export([run/0, reductions/1]).

run() ->
    Mode = os:getenv("DSC_MODE"),
    true = lists:member(Mode, ["ordinary", "dspark", "trace"]),
    Dir = os:getenv("DSC_DIR"),
    Repeats = list_to_integer(os:getenv("DSC_REPEATS", "3")),
    Hosts = erllama_tp_hosts:hosts(),
    erllama_tp_hosts:with_serving(Hosts, fun(S) ->
        G0 = erllama_tp_hosts:form(Hosts, S, 1),
        [P0 | _] = maps:get(rank_peers, G0),
        C = #{n_ctx => 4096, n_batch => 1024, n_seq_max => 4, n_rs_seq => 2,
              kv_unified => true, flash_attn => enabled},
        Base = #{model_opts => #{n_gpu_layers => 999, load_mode => direct_io},
                 context_opts => C, tp_call_timeout => 3600000},
        Opt = case Mode of
            "dspark" ->
                Base#{draft_model => erllama_tp_hosts:home(P0, os:getenv("DSC_HEAD")),
                      draft_model_opts => #{n_gpu_layers => 999, load_mode => direct_io}};
            _ -> Base
        end,
        NoCache = #{min_tokens => infinity, cold_min_tokens => infinity,
                    continued_interval => infinity},
        G = erllama_tp_hosts:load(G0, NoCache, Opt, 900000),
        try legs(S, G, Mode, Dir, Repeats)
        after erllama_tp_hosts:stop_group(G)
        end
    end).

legs(S, G, Mode, Dir, Repeats) ->
    Ranks = maps:get(rank_pids, G),
    Id = maps:get(id, G),
    ok = erllama_tp_hosts:load_module(S, ?MODULE),
    Pins = [peer:call(P, erllama_nif, kv_format, []) || P <- maps:get(rank_peers, G)],
    [Pin, Pin] = Pins,
    Url = server(S, Dir),
    Base = "python3 -I " ++ os:getenv("DSC_CLIENT") ++ " " ++ Url ++ " " ++ binary_to_list(Id),
    %% One-time costs first, through a direct call and then one HTTP request.
    W0 = erlang:monotonic_time(millisecond),
    {ok, #{generated := _}} = peer:call(S, erllama, complete,
        [Id, <<"Hello">>, #{response_tokens => 1, speculative => false}], 3600000),
    LoadMs = erlang:monotonic_time(millisecond) - W0,
    First = json:decode(list_to_binary(
        peer:call(S, os, cmd, [Base ++ " probe reasoning_effort '{\"max_tokens\":16}'"], 600000))),
    #{<<"status">> := 200} = First,
    save(Dir, "first", #{load_ms => LoadMs, http => First, pin => Pin}),
    Plan = case Mode of
        %% Four-row forwards first: the capture that matters most.
        "trace" -> [{4, [0]}, {1, [0]}];
        _ -> [{1, lists:seq(0, Repeats)}, {4, lists:seq(0, Repeats)}]
    end,
    [leg(S, Ranks, Base, Dir, Mode, Streams, I) || {Streams, Is} <- Plan, I <- Is],
    ok.

leg(S, Ranks, Base, Dir, Mode, Streams, I) ->
    Tag = "s" ++ integer_to_list(Streams) ++ "-" ++ integer_to_list(I),
    Mode =:= "trace" andalso
        (ok = file:write_file(filename:join(Dir, "ready-s" ++ integer_to_list(Streams)), <<"ready">>)),
    R0 = peer:call(S, ?MODULE, reductions, [Ranks]),
    Raw = peer:call(S, os, cmd,
        [Base ++ " " ++ integer_to_list(Streams) ++ " reasoning_effort '{}'"], 900000),
    L = json:decode(list_to_binary(Raw)),
    R1 = peer:call(S, ?MODULE, reductions, [Ranks]),
    Delta = [Y - X || {X, Y} <- lists:zip(R0, R1)],
    save(Dir, Tag, #{http => L, rank_reductions => Delta}),
    #{<<"requests">> := Reqs, <<"tokens">> := Tokens} = L,
    4 = length(Reqs),
    true = Tokens > 0,
    [begin
         #{<<"status">> := 200, <<"text_bytes">> := Bytes, <<"cached_tokens">> := Cached} = Q,
         true = Bytes > 0 andalso lists:member(Cached, [0, null])
     end || Q <- Reqs],
    [Same, Same] = Delta,
    true = Same > 0,
    io:format("~s ~s ~.2f tokens/s~n", [Mode, Tag, maps:get(<<"aggregate_tps">>, L)]).

server(S, Dir) ->
    H = peer:call(S, os, getenv, ["HOME"]),
    Paths = peer:call(S, filelib, wildcard,
        [filename:join([H, erllama_tp_hosts:checkout(), "_build/test/lib/*/ebin"])]),
    ok = peer:call(S, code, add_pathsa, [Paths]),
    [ok = peer:call(S, application, set_env, [erllama_server, K, V]) || {K, V} <-
        [{http, #{port => 8092, ip => {127, 0, 0, 1}}},
         {data_dir, filename:join(Dir, "http-state")}]],
    {ok, _} = peer:call(S, application, ensure_all_started, [erllama_server], 60000),
    "http://127.0.0.1:8092".

reductions(Ranks) ->
    [begin {ok, #{reductions := N}} = erllama_tp_rank:stats(R), N end || R <- Ranks].

save(Dir, Name, Content) ->
    ok = file:write_file(filename:join(Dir, Name ++ ".json"), json:encode(Content)).
