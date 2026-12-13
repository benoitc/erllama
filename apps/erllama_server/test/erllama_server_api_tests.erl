%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_server_api_tests).
-include_lib("eunit/include/eunit.hrl").
-include("erllama_server_api.hrl").

hello_accepts_own_version_test() ->
    {ok, #{api := V}} = erllama_server_api:hello(?ERLLAMA_SERVER_API_VSN),
    ?assertEqual(2, V),
    ?assertEqual(V, erllama_server_api:api_version()).

hello_refuses_other_versions_test() ->
    ?assertEqual(
        {error, {incompatible_api, #{server => ?ERLLAMA_SERVER_API_VSN, client => 99}}},
        erllama_server_api:hello(99)
    ).

start_run_needs_a_map_test() ->
    ?assertEqual({error, invalid_spec}, erllama_server_api:start_run(prompt)).

invalid_and_server_controlled_options_are_refused_test() ->
    [
        ?assertEqual(
            {error, {invalid_option, K}},
            erllama_server_api:start_run(#{model => <<"m">>, prompt => <<"x">>, opts => #{K => 1}})
        )
     || K <- [parent_key, session_id, to, middleware, media]
    ].

generation_options_are_accepted_test() ->
    ?assertEqual(
        ok,
        erllama_server_generate:check_opts(#{response_tokens => 4, temperature => 0.2, tools => []})
    ).

config_defaults_are_valid_test() ->
    ?assertEqual(ok, erllama_server_config:validate(erllama_server_config:defaults())).

config_rejects_bad_values_test() ->
    ?assertEqual(
        {error, {invalid_config, run_buffer_events, 0}},
        erllama_server_config:validate(#{run_buffer_events => 0})
    ),
    ?assertEqual(
        {error, {invalid_config, max_active_runs, many}},
        erllama_server_config:validate(#{max_active_runs => many})
    ),
    ?assertEqual(ok, erllama_server_config:validate(#{run_retention_ms => 0})),
    V = fun erllama_server_config:validate/1,
    ?assertEqual(ok, V(#{default_parallel => 1, kv_unified => false})),
    ?assertMatch({error, {invalid_config, default_parallel, 0}}, V(#{default_parallel => 0})),
    ?assertMatch({error, {invalid_config, default_parallel, 65}}, V(#{default_parallel => 65})),
    ?assertMatch({error, {invalid_config, kv_unified, yes}}, V(#{kv_unified => yes})).

rank_role_requires_a_local_rank_test() ->
    ?assertMatch(
        {error, {invalid_config, role, _}},
        erllama_server_config:validate(#{role => rank, http => #{port => 0}})
    ).

conflicting_coordinators_test() ->
    G = #{
        group_id => <<"g">>, generation => 1, world => 2, coordinator => g, followers => [node()]
    },
    M = #{name => <<"a">>, path => "/a.gguf", group => G},
    ?assertEqual(ok, erllama_server_config:validate(#{models => [M]})),
    ?assertMatch(
        {error, {invalid_config, models, _}},
        erllama_server_config:validate(#{
            models => [M, M#{name := <<"b">>, group := G#{group_id := <<"b">>}}]
        })
    ).

bad_config_fails_the_start_test() ->
    application:set_env(erllama_server, run_buffer_events, -1),
    try
        ?assertEqual(
            {error, {invalid_config, run_buffer_events, -1}},
            erllama_server_app:start(normal, [])
        )
    after
        application:unset_env(erllama_server, run_buffer_events)
    end.

responses_survive_restart_test() ->
    Dir = filename:join(
        os:getenv("TMPDIR", "/tmp"), "erllama-" ++ binary_to_list(erllama_server_ids:run())
    ),
    Store = erllama_server_responses,
    Id = <<"resp_a">>,
    Obj = #{<<"id">> => Id, <<"metadata">> => #{<<"name">> => <<"example">>}},
    Key = crypto:strong_rand_bytes(32),
    Parts = [#{type => text, text => <<"describe">>}, #{type => image, data => <<255, 0, 254>>}],
    Call = #{
        type => <<"function">>,
        id => <<"call_1">>,
        function => #{
            name => <<"lookup">>, arguments => <<"{}">>
        }
    },
    Messages = [
        #{role => <<"user">>, content => Parts},
        #{role => <<"assistant">>, content => null, tool_calls => [Call]},
        #{role => <<"tool">>, tool_call_id => <<"call_1">>, content => <<"ok">>},
        #{role => <<"assistant">>, content => <<"done">>}
    ],
    ok = application:set_env(erllama_server, data_dir, Dir),
    try
        {ok, _} = Store:start_link(),
        ok = Store:put(Id, Obj, Messages, Key),
        ok = Store:put(<<"resp_b">>, #{}, [], undefined),
        Read = fun(File) ->
            {ok, Bytes} = file:read_file(filename:join([Dir, "responses", File])),
            json:decode(Bytes)
        end,
        #{<<"messages">> := [_, _, _, _], <<"cache_key">> := Encoded} = Read("resp_a.json"),
        ?assertEqual(base64:encode(Key), Encoded),
        ?assertMatch(#{<<"cache_key">> := null}, Read("resp_b.json")),
        ok = gen_server:stop(Store),
        {ok, _} = Store:start_link(),
        ?assertEqual({ok, Obj}, Store:get(Id)),
        ?assertEqual({ok, Messages, Key}, Store:continue(Id)),
        ?assertEqual({ok, [], undefined}, Store:continue(<<"resp_b">>)),
        {ok, Spec, #{store := false}} = erllama_server_openai_responses:request(#{
            <<"previous_response_id">> => Id, <<"input">> => <<"more">>, <<"store">> => false
        }),
        ?assertEqual(
            Messages ++ [#{role => <<"user">>, content => <<"more">>}], maps:get(messages, Spec)
        ),
        ?assertEqual(#{parent_key => Key}, maps:get(opts, Spec)),
        ?assertEqual(ok, erllama_server_generate:check_opts(maps:get(opts, Spec))),
        ok = Store:delete(Id),
        ok = gen_server:stop(Store),
        {ok, _} = Store:start_link(),
        ?assertEqual({error, not_found}, Store:continue(Id)),
        ?assertEqual({error, not_found}, Store:get(Id))
    after
        case whereis(Store) of
            undefined -> ok;
            Pid -> gen_server:stop(Pid)
        end,
        application:unset_env(erllama_server, data_dir),
        file:del_dir_r(Dir)
    end.
