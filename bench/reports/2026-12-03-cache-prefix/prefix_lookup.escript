#!/usr/bin/env escript
%%! +S 2:2 +SDcpu 1 +SDio 1
-mode(compile).
main(_) ->
    code:add_pathz("_build/test/lib/erllama/ebin"),
    ok = erllama_cache_counters:init(),
    M = #{fingerprint => <<7:256>>, quant_type => q4_k_m, ctx_params_hash => <<8:256>>},
    Raw = [
        <<"Write five detailed paragraphs about the history of ocean navigation.">>,
        <<"Explain how a modern operating system schedules threads. Be thorough and use several paragraphs.">>,
        <<"Describe the engineering of suspension bridges in five paragraphs.">>,
        <<"Write five paragraphs on the development of the printing press and its consequences.">>
    ],
    Cases =
        [{short, Raw}] ++
            [
                {list_to_binary("ladder_" ++ integer_to_list(N)), [
                    binary:copy(<<"0123456789abcdef">>, I * 8)
                 || I <- lists:seq(1, N)
                ]}
             || N <- [4, 32, 128]
            ],
    Results = lists:append([measure(Name, Rows, M) || {Name, Rows} <- Cases]),
    io:format("~s~n", [
        json:encode(#{
            otp => list_to_binary(erlang:system_info(otp_release)),
            schedulers => erlang:system_info(schedulers_online),
            units => ns_per_call,
            samples => 11,
            calls_per_sample => 30,
            rows => Results
        })
    ]).

measure(Name, Rows, M) ->
    {First, Last} = {hd(Rows), lists:last(Rows)},
    queries(Name, Rows, M, [
        {longest, <<Last/binary, " suffix">>, M},
        {early, <<First/binary, "!">>, M},
        {miss_first, binary:copy(<<"!">>, byte_size(Last) + 1), M},
        {second_byte, <<"0", (binary:copy(<<"!">>, byte_size(Last)))/binary>>, M},
        {last_byte, <<(binary:part(Last, 0, byte_size(Last) - 1))/binary, "!">>, M},
        {foreign_namespace, <<Last/binary, "!">>, M#{fingerprint := <<9:256>>}}
    ]).

queries(Name, Rows, M, Qs) ->
    Repeats = [
        begin
            Order =
                case I rem 2 of
                    0 -> [lengths, radix];
                    1 -> [radix, lengths]
                end,
            maps:from_list([{Mode, run(Mode, M, Rows, Qs)} || Mode <- Order])
        end
     || I <- lists:seq(1, 11)
    ],
    [
        begin
            A = [maps:get(Kind, Stock) || #{lengths := Stock} <- Repeats],
            B = [maps:get(Kind, Radix) || #{radix := Radix} <- Repeats],
            [{Len, Key}] = lists:usort([{L, K} || {L, K, _} <- A ++ B]),
            #{
                fixture => Name,
                checkpoints => length(Rows),
                query => Kind,
                query_bytes => byte_size(Query),
                matched_bytes => Len,
                key => binary:encode_hex(Key),
                stock_ns => [T || {_, _, T} <- A],
                radix_ns => [T || {_, _, T} <- B]
            }
        end
     || {Kind, Query, _} <- Qs
    ].

run(Mode, M, Rows, Qs) ->
    application:set_env(erllama, cache_prefix_index, Mode),
    {ok, Srv} = erllama_cache_meta_srv:start_link(),
    lists:foreach(
        fun(Text) ->
            K = key(M, Text),
            E = erllama_cache_radix:entry(M#{prompt_text => Text}),
            ok = erllama_cache_meta_srv:insert_available(K, ram, 100, <<>>, {ram}, undefined, E)
        end,
        Rows
    ),
    Results = maps:from_list([
        begin
            F = fun() -> erllama_cache:lookup_longest_text_prefix(Meta, Query) end,
            _ = sample(F),
            {L, K} =
                case F() of
                    {ok, N, Row} -> {N, element(1, Row)};
                    miss -> {-1, <<>>}
                end,
            {Kind, {L, K, sample(F)}}
        end
     || {Kind, Query, Meta} <- Qs
    ]),
    gen_server:stop(Srv),
    Results.

sample(F) ->
    erlang:garbage_collect(),
    Start = erlang:monotonic_time(nanosecond),
    lists:foreach(fun(_) -> F() end, lists:seq(1, 30)),
    (erlang:monotonic_time(nanosecond) - Start) div 30.

key(#{fingerprint := F, ctx_params_hash := H, quant_type := Q}, B) ->
    erllama_cache_key:make_text(F, Q, H, B).
