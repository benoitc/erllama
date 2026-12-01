-module(queue_trial).
-export([run/0]).
now_us() -> erlang:monotonic_time(microsecond).
run() ->
    {ok, _} = application:ensure_all_started(erllama),
    register(queue_probe, self()),
    Path = os:getenv("LLAMA_TEST_MODEL"),
    Cfg = #{
        backend => erllama_model_llama,
        model_path => Path,
        model_opts => #{n_gpu_layers => 0, devices => none},
        fingerprint => crypto:hash(sha256, <<"length trial">>),
        early_stream_token => true,
        context_opts => #{
            n_ctx => list_to_integer(os:getenv("TRIAL_CTX", "2048")),
            n_batch => 256,
            n_ubatch => 256,
            n_threads => 4,
            n_threads_batch => 4,
            n_seq_max => 4,
            kv_unified => true,
            flash_attn => disabled,
            n_rs_seq => 0
        }
    },
    Models = maps:from_list([
        begin
            P = #{min_tokens => 10000, cold_min_tokens => 10000, probe_admission => Arm},
            {ok, M} = erllama_model_sup:start_model(atom_to_binary(Arm), Cfg#{policy => P}),
            {Arm, M}
        end
     || Arm <- [fifo, matched]
    ]),
    Modes =
        case os:getenv("TRIAL_REAL") of
            "1" ->
                [real_idle250, real_burst250, real_mixed];
            _ ->
                [
                    idle_four,
                    backlog_unique,
                    backlog_templates,
                    staggered_templates,
                    cohort_templates
                ]
        end,
    R = list_to_integer(os:getenv("TRIAL_REPS", "4")),
    lists:foreach(
        fun(Rep) ->
            lists:foreach(
                fun(Mode) ->
                    Arms =
                        case Rep rem 2 of
                            0 -> [fifo, matched];
                            _ -> [matched, fifo]
                        end,
                    [leg(maps:get(A, Models), A, Mode, Rep) || A <- Arms]
                end,
                Modes
            )
        end,
        lists:seq(0, R)
    ),
    halt().
specs(idle_four) ->
    [{L, 12} || L <- [27, 23, 30, 24]];
specs(backlog_unique) ->
    lists:zip([26, 26, 26, 26], [8, 8, 8, 8]) ++ [{L, 12} || L <- [27, 23, 30, 24, 28, 25, 32, 31]];
specs(backlog_templates) ->
    lists:zip([26, 26, 26, 26], [8, 8, 8, 8]) ++ [{L, 12} || L <- [27, 23, 30, 24, 27, 23, 30, 24]];
specs(cohort_templates) ->
    lists:zip([26, 26, 26, 26], [8, 8, 8, 8]) ++ [{L, 12} || L <- [27, 23, 27, 23, 27, 23, 27, 23]];
specs(staggered_templates) ->
    lists:zip([26, 26, 26, 26], [5, 7, 9, 11]) ++
        [{L, 12} || L <- [27, 23, 30, 24, 27, 23, 30, 24]].
prompts() ->
    [
        <<"Write five detailed paragraphs about the history of ocean navigation.">>,
        <<"Explain how a modern operating system schedules threads. Be thorough and use several paragraphs.">>,
        <<"Describe the engineering of suspension bridges in five paragraphs.">>,
        <<"Write five paragraphs on the development of the printing press and its consequences.">>
    ].
real_prompts() ->
    prompts() ++
        [
            <<"Write five detailed paragraphs about the history of land navigation.">>,
            <<"Explain how a modern operating system schedules jobs. Be thorough and use several paragraphs.">>,
            <<"Describe the engineering of railway bridges in five paragraphs.">>,
            <<"Write five paragraphs on the development of the printing press and its legacy.">>
        ].
job(Model, Text, N) ->
    {ok, Tokens} = erllama_model:tokenize(Model, Text),
    {Tokens, N}.
jobs(M, real_idle250) ->
    [job(M, T, 250) || T <- prompts()];
jobs(M, Mode) when Mode =:= real_burst250; Mode =:= real_mixed ->
    {Bs, Os} =
        case Mode of
            real_burst250 -> {lists:duplicate(4, 32), lists:duplicate(8, 250)};
            real_mixed -> {[17, 41, 97, 163], [24, 56, 143, 250, 190, 84, 38, 127]}
        end,
    [job(M, T, N) || {T, N} <- lists:zip(prompts(), Bs) ++ lists:zip(real_prompts(), Os)];
jobs(_, Mode) ->
    [
        {[500 + (19 * I + 17 * X) rem 900 || X <- lists:seq(1, Len)], Out}
     || {I, {Len, Out}} <- lists:enumerate(specs(Mode))
    ].
leg(Model, Arm, Mode, Rep) ->
    Work = jobs(Model, Mode),
    Specs = [{length(Ts), O} || {Ts, O} <- Work],
    T = now_us(),
    {Ids, Arr} = lists:foldl(
        fun({I, {Tokens, Out}}, {Ids0, Arr0}) ->
            Params = #{response_tokens => Out, temperature => 0.0, ignore_eos => true},
            Arrival = now_us(),
            Ids1 = gen_statem:send_request(Model, {infer, Tokens, Params, self()}, I, Ids0),
            {Ids1, Arr0#{I => Arrival}}
        end,
        {gen_statem:reqids_new(), #{}},
        lists:enumerate(Work)
    ),
    {Ret, Groups} = collect(length(Specs), Ids, #{}, #{}, []),
    {Rows, _} = lists:mapfoldl(
        fun({I, {L, Expected}}, LastDone) ->
            #{admit := Admit, first := First, done := Done, count := Count, hit := Hit, hash := H} = maps:get(
                I, Ret
            ),
            true = (Count =:= Expected),
            true = (Hit =:= cold orelse Hit =:= miss),
            {
                #{
                    id => I,
                    plen => L,
                    output => Count,
                    hit => Hit,
                    admit_us => Admit - T,
                    visible_us => First - maps:get(I, Arr),
                    done_us => Done - T,
                    hash => H
                },
                max(Done, LastDone)
            }
        end,
        T,
        lists:enumerate(Specs)
    ),
    Doc = #{arm => Arm, mode => Mode, rep => Rep, requests => Rows, groups => Groups},
    io:format("TRIAL ~s~n", [json:encode(Doc)]).
collect(0, _, Labels, Rs, Groups) ->
    {
        maps:from_list([{maps:get(Ref, Labels), R} || {Ref, R} <- maps:to_list(Rs)]),
        lists:reverse(Groups)
    };
collect(N, Ids, Labels, Rs, Groups) ->
    receive
        {cohort, Free, W, C} ->
            collect(N, Ids, Labels, Rs, [#{free => Free, waiting => W, chosen => C} | Groups]);
        {erllama, Ref, {token, B}} when byte_size(B) > 0 ->
            R = maps:get(Ref, Rs),
            R1 = R#{first => maps:get(first, R, now_us())},
            collect(N, Ids, Labels, Rs#{Ref => R1}, Groups);
        {erllama, Ref, {token_id, Tok}} ->
            R = maps:get(Ref, Rs),
            R1 = R#{tokens => [Tok | maps:get(tokens, R, [])]},
            collect(N, Ids, Labels, Rs#{Ref => R1}, Groups);
        {erllama, Ref, {done, Stats}} ->
            R = maps:get(Ref, Rs),
            Toks = maps:get(tokens, R),
            R1 = R#{
                done => now_us(),
                count => length(Toks),
                hash => binary:encode_hex(crypto:hash(sha256, term_to_binary(Toks))),
                hit => maps:get(cache_hit_kind, Stats, missing)
            },
            collect(N - 1, Ids, Labels, Rs#{Ref => R1}, Groups);
        {erllama, _, {error, E}} ->
            error(E);
        X ->
            case gen_statem:check_response(X, Ids, true) of
                {{reply, {ok, Ref}}, I, NewIds} ->
                    collect(N, NewIds, Labels#{Ref => I}, Rs#{Ref => #{admit => now_us()}}, Groups);
                {{reply, {error, E}}, I, _} ->
                    error({admit, I, E});
                _ ->
                    collect(N, Ids, Labels, Rs, Groups)
            end
    after 180000 -> error({timeout, N, Labels})
    end.
