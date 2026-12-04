-module(nv_smoke).
-export([run/0]).
run() ->
    H=erllama_tp_hosts, Hosts=H:hosts(),
    H:with_serving(Hosts,fun(S)->
        ok=peer:call(S,application,stop,[erllama]),
        ok=peer:call(S,application,set_env,[erllama,ram_tier_budget,4*1024*1024*1024]),
        ok=peer:call(S,application,set_env,[erllama,tiers,[]]),
        {ok,_}=peer:call(S,application,ensure_all_started,[erllama]),
        G0=H:form(Hosts,S,1),
        [Lead,Follower]=maps:get(rank_peers,G0),
        Pins=[peer:call(P,erllama_nif,kv_format,[]) || P <- [Lead,Follower]],
        [Pin,Pin]=Pins, {_,_}=binary:match(Pin,list_to_binary(os:getenv("SMOKE_PIN"))),
        Opts=#{model_opts=>#{n_gpu_layers=>999,load_mode=>direct_io},context_opts=>#{
            n_ctx=>4096,n_seq_max=>4,n_batch=>1024,flash_attn=>enabled,n_rs_seq=>2,kv_unified=>true},
            draft_model=>H:home(Lead,os:getenv("NV_HEAD")),draft_model_opts=>#{load_mode=>direct_io},
            tp_call_timeout=>600000},
        io:format("Loading target on both ranks and paired MTP on lead~n",[]),
        G=H:load(G0,#{min_tokens=>16,cold_min_tokens=>16,max_ladder_rows=>0,boundary_align_tokens=>1,boundary_trim_tokens=>1,continued_interval=>infinity},Opts,600000),
        try
            io:format("LOADED BOTH RANKS AND MTP~n",[]),
            Id = maps:get(id, G),
            [Rank0 | _] = maps:get(rank_pids, G),
            Url=start_server(S,8091)++"/v1/chat/completions",
            {ok,_}=peer:call(S,application,ensure_all_started,[inets]),
            User=#{role=>user,content=><<"Write five detailed paragraphs about the history of ocean navigation.">>},
            {First,Content}=turn(S,Rank0,Id,Url,[User],32,"first"),
            timer:sleep(2500),
            Next=#{role=>user,content=><<"Continue with five detailed paragraphs about ships.">>},
            {Second,_}=turn(S,Rank0,Id,Url,[User,#{role=>assistant,content=>Content},Next],32,"second"),
            Ck=peer:call(S,erllama_tp_rank,checkpoint_stats,[Rank0]),
            io:format("Checkpoint ~p~n",[Ck]),
            {ok,#{kind:=Kind,prefix_len:=N}}=peer:call(S,erllama,last_cache_hit,[Id]),
            true=Kind=/=cold, true=N>=maps:get(<<"prompt_tokens">>,maps:get(<<"usage">>,First)),
            #{unpack:=ok}=Ck,
            {ok,#{generated:=Ids}}=peer:call(S,erllama,complete,[Id,<<"The history of ocean navigation begins with">>,#{response_tokens=>32,speculative=>false}],180000),
            ok=save("ordinary-ids",Ids),
            io:format("SMOKE PASSED ~p ~p ~p~n",[Kind,N,maps:get(<<"speculative">>,Second)]),ok
        after H:stop_group(G) end
    end).

native_stats(S, Rank0) ->
    case peer:call(S, gen_server, call, [Rank0, {hosting, {mtp, stats}}, 60000], 70000) of
        [] -> #{};
        [Counters] -> Counters
    end.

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


turn(S,Rank0,Id,Url,Msgs,Count,Name)->
    B=native_stats(S,Rank0),
    Body=json:encode(#{model=>Id,messages=>Msgs,reasoning_effort=><<"none">>,max_tokens=>Count,
                       speculative=>#{type=>mtp,n_max=>1}}),
    {ok,{{_,Status,_},_,Raw}}=peer:call(S,httpc,request,
        [post,{Url,[],"application/json",Body},[{timeout,900000}],[{body_format,binary}]],960000),
    R=json:decode(Raw),A=native_stats(S,Rank0),
    Delta=maps:map(fun(K,V)->V-maps:get(K,B,0) end,A),
    ok=save(Name,#{status=>Status,response=>R,native_delta=>Delta}),
    Sp=maps:get(<<"speculative">>,R,#{}),
    io:format("~s HTTP ~p request ~p native ~p~n",[Name,Status,Sp,maps:with([rounds,drafted,accepted],Delta)]),
    200=Status,#{<<"usage">>:=#{<<"completion_tokens">>:=Count},<<"choices">>:=[#{<<"message">>:=M}]}=R,
    Content=maps:get(<<"content">>,M),true=byte_size(Content)>0,
    [begin true=maps:get(K,Delta,0)>0,true=maps:get(atom_to_binary(K),Sp,0)>0 end || K<-[rounds,drafted,accepted]],
    {R,Content}.
save(Name,Term)->file:write_file(filename:join(os:getenv("SMOKE_OUT"),Name++".json"),json:encode(Term)).
