-module(nv_quality).
-export([run/0, local_rows/4]).
run() ->
    H=erllama_tp_mtp_SUITE, C=H:init_per_suite([]),
    Path=os:getenv("TRIAL_QUALITY_SET"), {ok,J}=file:read_file(Path),
    Out=os:getenv("ADMISSION_DIR"), Bin=os:getenv("TRIAL_SCORE_ROWS"),
    [H:with_group(C,#{n_ctx=>Ctx,n_batch=>1024,flash_attn=>enabled,n_rs_seq=>2,
                      kv_unified=>true,n_seq_max=>2},fun(G=#{peer0:=P,path:=M,ranks:=Ranks})->
        [ok=erllama_tp_hosts:load_module(Peer,?MODULE)||{Peer,_}<-Ranks],
        ok=erllama_tp_hosts:load_module(P,erllama_tp_quality),
        Docs=peer:call(P,erllama_tp_quality,docs,[M,J],600000),
        lists:foreach(fun(#{id:=Id,sha:=Sha,tokens:=T,targets:=Targets,workload:=W,skipped_turns:=0})->
            case (W=:=<<"long">>)=:=Long of
                true ->
                    {_,ok}=H:op(G,{drop,0}),
                    F=binary_to_list(binary:replace(Id,<<"/">>,<<"_">>,[global])),
                    {ok,FD}=file:open(filename:join(Out,F++".bin"),[write,raw,binary]),
                    try pieces(G,Bin,T,Targets,0,FD) after file:close(FD) end,
                    ok=file:write_file(filename:join(Out,F++".json"),json:encode(#{id=>Id,workload=>W,sha=>Sha,n=>length([X||X<-Targets,X>=0]),rows=>list_to_binary(F++".bin")})),
                    io:format("scored ~s~n",[Id]);
                false -> ok
            end
        end,Docs)
    end)||{Ctx,Long}<-[{4096,false},{16640,true}]],ok.

pieces(_,_,[],[],_,_)->ok;
pieces(G=#{ranks:=Ranks},Bin,T,X,Offset,F)->
    Free=length(lists:takewhile(fun(V)->V<0 end,lists:sublist(X,1024))),
    N=case Free of 0->min(length(T),512);_->Free end,
    {A,Rest}=lists:split(N,T),{Y,YRest}=lists:split(N,X),
    case Free of
        0 ->
            [Rows,ok]=erllama_tp_hosts:parallel([fun()->
                peer:call(P,?MODULE,local_rows,[R,A,Y,case I of 1->Bin;2->false end],600000)
            end||{I,{P,R}}<-lists:enumerate(Ranks)]),
            true=byte_size(Rows)=:=32*length([V||V<-Y,V>=0]),
            ok=file:write(F,[<<(Offset+I):32/native-signed,Data/binary>> ||
                                 <<I:32/native-signed,Data:28/binary>><=Rows]);
        _ -> {_,{ok,_}}=erllama_tp_mtp_SUITE:op(G,{decode,0,A,false})
    end,
    pieces(G,Bin,Rest,YRest,Offset+N,F).

local_rows(R,T,X,Path)->
    {_,{ok,B,_,_}}=erllama_tp_rank:seq_op(R,{decode,0,T,true}),
    case Path of
        false->ok;
        _->N=length(T),V=byte_size(B) div (4*N),true=byte_size(B)=:=4*N*V,
           P=open_port({spawn_executable,Path},[binary,exit_status,use_stdio,{args,[integer_to_list(N),integer_to_list(V)]}]),
           true=port_command(P,[<< <<Y:32/native-signed>> ||Y<-X >>,B]),
           collect(P,[])
    end.
collect(P,Acc)->
    receive {P,{data,D}}->collect(P,[D|Acc]);
            {P,{exit_status,0}}->iolist_to_binary(lists:reverse(Acc));
            {P,{exit_status,N}}->error({score_exit,N})
    after 180000->port_close(P),error(score_timeout) end.
