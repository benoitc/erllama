-module(nv_teardown).
-export([run/0,unload_wait/2]).
run()->
    H=erllama_tp_mtp_SUITE,C=H:init_per_suite([]),
    Path=os:getenv("ADMISSION_DIR"),
    [H:serve(C,#{n_ctx=>4096,n_seq_max=>4,n_batch=>1024,kv_unified=>true,n_rs_seq=>2,flash_attn=>enabled},
        fun(S,G,_)->
            Ps=maps:get(rank_peers,G),Rs=maps:get(rank_pids,G),Id=maps:get(id,G),
            OS=[list_to_binary(peer:call(P,os,getpid,[]))||P<-Ps],
            {ok,#{reply:=Text,speculative:=#{drafted:=D}}}=
                peer:call(S,erllama,complete,[Id,<<"The history of ocean navigation begins with">>,
                  #{response_tokens=>16,speculative=>#{type=>mtp,n_max=>1}}],180000),
            true=byte_size(Text)>0 andalso D>0,
            ok=file:write_file(filename:join(Path,atom_to_list(Mode)++".json"),
                json:encode(#{mode=>Mode,pids=>OS,drafted=>D})),
            case Mode of implicit->ok; _->
                ok=erllama_tp_hosts:load_module(S,?MODULE),
                ok=peer:call(S,?MODULE,unload_wait,[Id,Rs],120000)
            end
        end)||Mode<-[implicit,wait1,wait2]],ok.
unload_wait(Id,Rs)->
    Ms=[{monitor(process,R),R}||R<-Rs],
    ok=erllama:unload(Id),
    [receive {'DOWN',M,process,R,normal}->ok;
             {'DOWN',M,process,R,Why}->error({rank_exit,Why})
     after 60000->error({rank_cleanup_timeout,R}) end || {M,R}<-Ms],ok.
