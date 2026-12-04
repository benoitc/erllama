%% Normal serving smoke. Separate from the unchanged, timed nv_matched fixture.
-module(k3_probe).
-export([run/0, identity/0, rows/2, shapes/0]).

run() ->
    H = erllama_tp_mtp_SUITE,
    C = H:init_per_suite([{early_stream_token, true}]),
    Opts = #{n_ctx => 4096, n_batch => 1024, n_seq_max => 4, n_rs_seq => 2,
             kv_unified => true, flash_attn => enabled},
    H:serve(C, Opts, fun(S,G,R0) ->
        Peers = maps:get(rank_peers,G), Ranks = maps:get(rank_pids,G),
        [ok = erllama_tp_hosts:load_module(P, ?MODULE) || P <- [S|Peers]],
        [ok = erllama_tp_hosts:load_module(S,M) || M <- [nv_matched,place_http]],
        Meta=peer:call(S,erllama_model,cache_key_meta,[maps:get(id,G)]),
        #{fingerprint:=Fp,quant_type:=Qt,ctx_params_hash:=CtxHash}=Meta,
        save("cache-key",#{fingerprint=>binary:encode_hex(Fp,lowercase),quant_type=>Qt,
                           ctx_params_hash=>binary:encode_hex(CtxHash,lowercase)}),
        Pids = [peer:call(P,?MODULE,identity,[]) || P <- Peers],
        save("identity", Pids),
        [P0,P1] = Pids,
        true = maps:get(pin,P0) =:= maps:get(pin,P1),
        {_,_} = binary:match(maps:get(pin,P0), <<"111f42974868">>),
        [0,1] = [maps:get(rank,P) || P <- Pids],
        Url = H:start_server(S,8090),
        Model = binary_to_list(maps:get(id,G)),
        Client = os:getenv("TRIAL_CLIENT"),
        Cmd = "python3 -I " ++ Client ++ " " ++ Url ++ " " ++ Model ++
              " 4 reasoning_effort '{\"speculative\":{\"type\":\"mtp\",\"n_max\":1},\"max_tokens\":16}'",
        C0 = peer:call(S,nv_matched,reductions,[Ranks]),
        %% Load the expert packs through a direct call: the HTTP listener
        %% closes a connection that stays silent for five minutes.
        W0 = erlang:monotonic_time(millisecond),
        {ok,#{generated:=_}} = peer:call(S,erllama,complete,
            [maps:get(id,G),<<"Hello">>,#{response_tokens=>1,speculative=>false}],3600000),
        save("load",#{wall_ms=>erlang:monotonic_time(millisecond)-W0}),
        Before = H:mtp_stats(S, R0),
        Raw = peer:call(S,os,cmd,[Cmd],600000),
        L = json:decode(list_to_binary(Raw)),
        Native = H:diff(H:mtp_stats(S,R0),Before),
        C1 = peer:call(S,nv_matched,reductions,[Ranks]),
        Counts = [A-B || {A,B} <- lists:zip(C1,C0)],
        save("http-smoke",#{http=>L,native=>Native,rank_reductions=>Counts}),
        [N,N] = Counts, true = N>0 andalso N rem 90=:=0,
        #{rounds:=Rounds,drafted:=Drafted,accepted:=Accepted} = Native,
        true = Rounds>0 andalso Drafted>0 andalso Accepted>0,
        #{<<"tokens">>:=64,<<"requests">>:=Reqs} = L, 4=length(Reqs),
        [23,24,27,30] = lists:sort([maps:get(<<"prompt_tokens">>,Q) || Q<-Reqs]),
        [begin
             #{<<"status">>:=200,<<"text_bytes">>:=Text,<<"reasoning_bytes">>:=0,
               <<"completion_tokens">>:=16,<<"cached_tokens">>:=Cached,
               <<"speculative">>:=#{<<"drafted">>:=D,<<"rounds">>:=R}} = Q,
             true = Text>0 andalso D>0 andalso R>0 andalso lists:member(Cached,[0,null])
         end || Q<-Reqs],
        ok=peer:call(S,place_http,unload_wait,[maps:get(id,G),Ranks],120000)
    end).

shapes() ->
    H=erllama_tp_mtp_SUITE, C=H:init_per_suite([]),
    Opt=#{n_ctx=>4096,n_batch=>1024,flash_attn=>enabled,n_rs_seq=>2,n_seq_max=>4,kv_unified=>true},
    H:with_group(C,Opt,fun(G=#{ranks:=Ranks}) ->
        Read=fun() -> [begin {ok,#{reductions:=N}}=peer:call(P,erllama_tp_rank,stats,[R]), N end || {P,R}<-Ranks] end,
        Rows=[begin
            Before=Read(), {_,{ok,L}}=H:op(G,{decode,0,lists:seq(1001,1000+N),false}), After=Read(),
            true=is_binary(L) andalso byte_size(L)>0,
            [90,90]=[Y-X || {X,Y}<-lists:zip(Before,After)],
            %% Fail if any target logit has an IEEE NaN or infinity exponent.
            []=[U || <<U:32/native-unsigned>><=L, (U band 16#7f800000)=:=16#7f800000],
            #{rows=>N,logits_bytes=>byte_size(L),sha256=>binary:encode_hex(crypto:hash(sha256,L),lowercase)}
        end || N<-[1,4,8]],
        save("shapes",Rows)
    end).

identity() ->
    {ok, Status} = file:read_file("/proc/self/status"),
    {match,[<<"0-3">>]} = re:run(Status, <<"Cpus_allowed_list:\\s*([^\\n]+)">>,[{capture,[1],binary}]),
    2 = erlang:system_info(schedulers_online),
    #{pid=>list_to_integer(os:getpid()),rank=>list_to_integer(os:getenv("K3_WINDOW_RANK")),
      pin=>erllama_nif:kv_format(),nif_priv=>list_to_binary(code:priv_dir(erllama)),
      arm=>list_to_binary(os:getenv("K3_WINDOW_ARM"))}.

%% Same target, fixed inputs, two independently loaded contexts. The saved
%% stock history supplies inputs to both so every decision is comparable.
rows(FixedReference, Out) ->
    H = erllama_tp_mtp_SUITE, C=H:init_per_suite([]),
    Opt=#{n_ctx=>4096,n_batch=>1024,flash_attn=>enabled,n_rs_seq=>2,n_seq_max=>4,kv_unified=>true},
    {ok,Ref} = file:read_file(FixedReference),
    #{<<"decisions">> := Hist} = json:decode(Ref),
    {ok,In}=file:read_file(os:getenv("K3_INPUTS")),
    Ps=maps:get(<<"original">>,json:decode(In)),
    H:serve(C,Opt,fun(S,G,R0) ->
        [ok=erllama_tp_hosts:load_module(S,M) || M<-[fixed_run,erllama_kv_seq_state]],
        Result=peer:call(S,fixed_run,arm,[R0,maps:get(rank_pids,G),lists:seq(0,3),Ps,Hist],300000),
        ok=file:write_file(Out,json:encode(Result))
    end).

save(Name, Content) ->
    ok=file:write_file(filename:join(os:getenv("ADMISSION_DIR"),Name++".json"),json:encode(Content)).
