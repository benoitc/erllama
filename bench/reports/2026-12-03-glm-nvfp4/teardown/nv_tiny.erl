-module(nv_tiny).
-export([run/0]).
run() ->
    H=erllama_tp_hosts,Hosts=H:hosts(),
    [H:with_serving(Hosts,fun(S)->
        G=H:serve(Hosts,S,1,#{min_tokens=>infinity,cold_min_tokens=>infinity},
               #{model_opts=>#{n_gpu_layers=>999}, context_opts=>#{n_ctx=>256,n_batch=>64}}),
        Peers=maps:get(rank_peers,G), Ranks=maps:get(rank_pids,G),
        Os=[peer:call(P,os,getpid,[])||P<-Peers],
        {ok,#{generated:=Ids}}=peer:call(S,erllama,complete,[maps:get(id,G),<<"Once upon a time">>,#{response_tokens=>4}],60000),
        4=length(Ids),
        io:format("tiny ~p pids ~p ids ~p~n",[Mode,Os,Ids]),
        case Mode of
            implicit -> H:stop_group(G);
            explicit ->
                ok=peer:call(S,erllama,unload,[maps:get(id,G)],60000),
                [begin case peer:call(P,erlang,is_process_alive,[R]) of
                   true->ok=peer:call(P,erllama_tp_rank,stop,[R],60000);
                   false->ok end end || {P,R}<-lists:zip(Peers,Ranks)],
                ok=peer:call(S,erllama_tp_coordinator,stop,[maps:get(coord,G)]),
                [peer:stop(P)||P<-Peers]
        end
    end)||Mode<-[implicit,explicit,explicit]],ok.
