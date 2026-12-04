-module(place_http).
-export([run/0, reductions/1, unload_wait/2]).

run() ->
    {Max, Repeats} = case os:getenv("PACK_PHASE") of
        "map" -> {16, [1]};
        "stock" -> {250, lists:seq(0, 3)};
        "serve" -> {250, lists:seq(0, 3)}
    end,
    Total = 4 * Max,
    Suite = erllama_tp_mtp_SUITE,
    Config = Suite:init_per_suite([{early_stream_token, true}]),
    Context = #{n_ctx => 4096, n_batch => 1024, n_seq_max => 4, n_rs_seq => 2,
                kv_unified => true, flash_attn => enabled},
    Suite:serve(Config, Context, fun(S, Group, Rank0) ->
        [Lead,Follower] = maps:get(rank_peers,Group),
        Pins = [peer:call(P,erllama_nif,kv_format,[]) || P <- [Lead,Follower]],
        [Pin,Pin] = Pins,
        {_,_} = binary:match(Pin, <<"111f42974868">>),
        ok = erllama_tp_hosts:load_module(S,?MODULE),
        Ranks = maps:get(rank_pids, Group),
        Url = Suite:start_server(S,8090),
        Id = binary_to_list(maps:get(id,Group)),
        Dir = os:getenv("ADMISSION_DIR"),
        Client = os:getenv("TRIAL_CLIENT"),
        Command = "python3 -I " ++ Client ++ " " ++ Url ++ " " ++ Id ++
                  " 4 reasoning_effort '{\"speculative\":{\"type\":\"mtp\",\"n_max\":1},\"max_tokens\":" ++ integer_to_list(Max) ++ "}'",
        lists:foreach(fun(I) ->
            M0 = Suite:mtp_stats(S,Rank0),
            R0 = peer:call(S,?MODULE,reductions,[Ranks]),
            Raw = peer:call(S,os,cmd,[Command],240000),
            L = json:decode(list_to_binary(Raw)),
            R1 = peer:call(S,?MODULE,reductions,[Ranks]),
            Native = Suite:diff(Suite:mtp_stats(S,Rank0),M0),
            #{<<"tokens">>  := Total, <<"requests">> := Requests} = L, 4 = length(Requests),
            [23,24,27,30] = lists:sort([maps:get(<<"prompt_tokens">>,Q) || Q<-Requests]),
            [begin
                #{<<"status">> := 200, <<"completion_tokens">>  := Max, <<"text_bytes">> := Bytes,
                  <<"reasoning_bytes">> := 0, <<"cached_tokens">> := Cached,
                  <<"speculative">> := #{<<"rounds">> := N, <<"drafted">> := D}} = Req,
                true = Bytes>0 andalso N>0 andalso D>0 andalso (Cached=:=0 orelse Cached=:=null)
             end || Req <- Requests],
            true = lists:max([maps:get(<<"start">>,X) || X<-Requests]) <
                   lists:min([maps:get(<<"end">>,X) || X<-Requests]),
            Delta = [Y-X || {X,Y} <- lists:zip(R0,R1)],
            [Same,Same] = Delta,
            true = Same>0,
            ok=file:write_file(filename:join(Dir,integer_to_list(I)++".json"),
               json:encode(#{http=>L,native=>Native,rank_reductions=>Delta,pin=>Pin}))
        end, Repeats),
        ok=peer:call(S,?MODULE,unload_wait,[maps:get(id,Group),Ranks],120000)
    end).
reductions(Ranks) ->
    [begin {ok,#{reductions:=N}}=erllama_tp_rank:stats(R), N end || R<-Ranks].

unload_wait(Id,Rs)->
    Ms=[{monitor(process,R),R}||R<-Rs],
    ok=erllama:unload(Id),
    [receive {'DOWN',M,process,R,normal}->ok;
             {'DOWN',M,process,R,Why}->error({rank_exit,Why})
     after 60000->error({rank_cleanup_timeout,R}) end || {M,R}<-Ms],ok.
