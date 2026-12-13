%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% The concurrent run and reattachment walkthrough in guides/server/demo.md.
-module(erllama_server_demo_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([all/0, init_per_testcase/2, end_per_testcase/2]).
-export([walkthrough/1]).

all() -> [walkthrough].

init_per_testcase(TC, Config) ->
    Base = filename:join(?config(priv_dir, Config), atom_to_list(TC)),
    ok = filelib:ensure_path(Base),
    ok = application:set_env(erllama_server, data_dir, filename:join(Base, "data")),
    ok = application:set_env(erllama_server, keep_alive_ms, 60000),
    {ok, _} = application:ensure_all_started(erllama_server),
    [{dir, Base} | Config].

end_per_testcase(_TC, _Config) ->
    _ = application:stop(erllama_server),
    [erllama:unload(Id) || #{id := Id} <- erllama:list_models()],
    application:unset_env(erllama_server, data_dir),
    application:unset_env(erllama_server, keep_alive_ms),
    ok.

walkthrough(Config) ->
    %% One release, one model (four sequences; a run takes about 5 s).
    M = add_model(Config, <<"demo">>, #{step_delay_ms => 10}),

    A = run(M, <<"tell a long story">>, 500),
    B = run(M, <<"tell another">>, 500),
    ok = wait(fun() -> phase(A) =:= generating andalso phase(B) =:= generating end),

    T0 = erlang:monotonic_time(millisecond),
    C = run(M, <<"a quick question">>, 3),
    ?assertMatch(#{status := done}, wait_done(C)),
    ?assert(erlang:monotonic_time(millisecond) - T0 < 1000),

    %% A client follows run A, goes away, and another picks up where
    %%    it stopped: no event lost, none repeated.
    Self = self(),
    First = spawn(fun() -> follower(Self, A, 0, 20) end),
    Seen =
        receive
            {seen, First, S0} -> S0
        after 10000 -> ct:fail(no_events)
        end,
    exit(First, kill),
    Next = lists:last(Seen) + 1,
    Second = spawn(fun() -> follower(Self, A, Next, 20) end),
    Seen2 =
        receive
            {seen, Second, S1} -> S1
        after 10000 -> ct:fail(no_events)
        end,
    ?assertEqual(lists:seq(Next, Next + 19), Seen2),

    {ok, Status} = erllama_server_api:status(),
    ct:log("~ts", [erllama_server_cli_status:format_status(Status)]),
    ?assertMatch(#{runs := #{generating := 2}}, Status),
    ?assertMatch(#{misses := _}, maps:get(cache, Status)),

    %% Cancel B: A goes on to its end.
    ok = erllama_server_api:cancel(B),
    ?assertMatch(#{status := cancelled}, wait_done(B)),
    ?assertMatch(#{status := done, finish_reason := length}, wait_done(A)),

    ok = application:stop(erllama_server),
    {ok, _} = application:ensure_all_started(erllama_server),
    ?assertEqual({ok, []}, erllama_server_api:runs()),
    ?assertMatch({error, not_found}, erllama_server_api:inspect(A)),
    ?assertMatch(#{status := done}, wait_done(run(M, <<"new request">>, 3))).

%% -----------------------------------------------------------------------------

follower(Parent, Run, Cursor, N) ->
    {ok, #{replay := Replay}} = erllama_server_api:attach(Run, self(), Cursor),
    Seqs = collect(Run, [Seq || #{seq := Seq} <- Replay], N),
    Parent ! {seen, self(), lists:sublist(Seqs, N)},
    receive
        stop -> ok
    end.

collect(_Run, Seqs, N) when length(Seqs) >= N ->
    Seqs;
collect(Run, Seqs, N) ->
    receive
        {erllama_server_run, Run, #{seq := Seq}} -> collect(Run, Seqs ++ [Seq], N)
    after 10000 -> Seqs
    end.

add_model(Config, Name, Extra) ->
    Path = filename:join(?config(dir, Config), <<Name/binary, ".gguf">>),
    ok = file:write_file(Path, erllama_server_fake_registry:gguf(4096)),
    {ok, #{name := Id}} = erllama_server_api:register_model(
        Path, maps:merge(#{name => Name, backend => erllama_model_stub}, Extra)
    ),
    Id.

run(Model, Text, Tokens) ->
    Spec = #{
        model => Model,
        messages => [#{role => <<"user">>, content => Text}],
        opts => #{response_tokens => Tokens}
    },
    {ok, #{run_id := Run}} = erllama_server_api:start_run(Spec),
    Run.

phase(Run) ->
    case erllama_server_api:inspect(Run) of
        {ok, #{phase := P}} -> P;
        _ -> undefined
    end.

wait_done(Run) ->
    ok = wait(
        fun() ->
            case erllama_server_api:result(Run) of
                {ok, #{status := _}} -> true;
                _ -> false
            end
        end,
        1500
    ),
    {ok, R} = erllama_server_api:result(Run),
    R.

wait(Fun) -> wait(Fun, 300).
wait(_Fun, 0) ->
    ct:fail(condition_not_reached);
wait(Fun, N) ->
    case Fun() of
        true ->
            ok;
        false ->
            timer:sleep(20),
            wait(Fun, N - 1)
    end.
