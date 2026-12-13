%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% Operators can inspect shared model capacity and isolate failed jobs.
-module(erllama_server_ops_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([all/0, init_per_testcase/2, end_per_testcase/2]).
-export([
    status_shows_running_and_waiting/1,
    cancel_ends_only_its_run/1,
    model_crash_stays_with_its_model/1,
    run_crash_stays_with_its_run/1
]).

all() ->
    [
        status_shows_running_and_waiting,
        cancel_ends_only_its_run,
        model_crash_stays_with_its_model,
        run_crash_stays_with_its_run
    ].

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

%% -----------------------------------------------------------------------------

%% One sequence, two runs: the second waits, and status, inspect and
%% the CLI say so.
status_shows_running_and_waiting(Config) ->
    M = add_model(Config, <<"single">>, #{step_delay_ms => 20, parallel => 1}),
    Long = run(M, #{opts => #{response_tokens => 2000}}),
    ok = wait(fun() -> phase(Long) =:= generating end),
    Waiting = run(M, #{}),
    ok = wait(fun() -> phase(Waiting) =:= waiting end),
    %% The model counts it once its next step has run.
    ok = wait(fun() -> model_waiting(M) =:= 1 end),
    {ok, S} = erllama_server_api:status(),
    ?assertMatch(#{runs := #{generating := 1, waiting := 1}}, S),
    ?assertMatch(
        [#{id := M, waiting := 1, n_seq_max := 1, available_seqs := 0}], maps:get(models, S)
    ),
    ?assertMatch({ok, #{phase := waiting, status := running}}, erllama_server_api:inspect(Waiting)),
    Text = iolist_to_binary(erllama_server_cli_status:format_status(S)),
    ?assertEqual(#{}, maps:with([agents, mcp], S)),
    ?assertEqual(nomatch, binary:match(Text, [<<"agents">>, <<"mcp">>])),
    ?assertNotEqual(nomatch, binary:match(Text, <<"1 waiting for one">>)),
    ?assertNotEqual(nomatch, binary:match(Text, <<"1 waiting for a sequence">>)),
    ok = erllama_server_api:cancel(Waiting),
    ok = erllama_server_api:cancel(Long).

%% Cancelling one run ends that run; the others go on to the end.
cancel_ends_only_its_run(Config) ->
    M = add_model(Config, <<"three">>, #{step_delay_ms => 5, parallel => 3}),
    [A, B, C] = [
        run(M, #{opts => #{response_tokens => 80}})
     || _ <- [1, 2, 3]
    ],
    ok = wait(fun() -> lists:all(fun(R) -> phase(R) =:= generating end, [A, B, C]) end),
    ok = erllama_server_api:cancel(B),
    ?assertMatch(#{status := cancelled}, wait_done(B)),
    ?assertMatch(#{status := done, finish_reason := length}, wait_done(A)),
    ?assertMatch(#{status := done, finish_reason := length}, wait_done(C)).

%% A model process that dies ends the runs on it, with an error; a run
%% on another model goes on; the next request loads the model again.
model_crash_stays_with_its_model(Config) ->
    A = add_model(Config, <<"model-a">>, #{step_delay_ms => 20}),
    B = add_model(Config, <<"model-b">>, #{step_delay_ms => 5}),
    RunA = run(A, #{opts => #{response_tokens => 2000}}),
    RunB = run(B, #{opts => #{response_tokens => 200}}),
    ok = wait(fun() -> phase(RunA) =:= generating andalso phase(RunB) =:= generating end),
    {ok, PidA} = erllama:whereis(A),
    exit(PidA, kill),
    ?assertMatch(#{status := error, error := {model_down, killed}}, wait_done(RunA)),
    ?assertMatch(#{status := done}, wait_done(RunB)),
    ?assertMatch([#{subject := A} | _], [F || #{kind := model_down} = F <- failures()]),
    ?assertMatch(#{status := done}, wait_done(run(A, #{}))).

run_crash_stays_with_its_run(Config) ->
    M = add_model(Config, <<"shared">>, #{step_delay_ms => 5, parallel => 2}),
    Doomed = run(M, #{opts => #{response_tokens => 2000}}),
    Survivor = run(M, #{opts => #{response_tokens => 100}}),
    ok = wait(fun() -> phase(Doomed) =:= generating andalso phase(Survivor) =:= generating end),
    {ok, #{pid := Pid}} = erllama_server_runs:lookup(Doomed),
    exit(Pid, kill),
    ok = wait(fun() -> erllama_server_runs:lookup(Doomed) =:= {error, not_found} end),
    ?assertMatch(#{status := done}, wait_done(Survivor)),
    ?assertMatch([#{subject := Doomed}], [F || #{kind := run_failed} = F <- failures()]),
    ?assertMatch(#{status := done}, wait_done(run(M, #{}))).

%% -----------------------------------------------------------------------------

add_model(Config, Name, Extra) ->
    Path = filename:join(?config(dir, Config), <<Name/binary, ".gguf">>),
    ok = file:write_file(Path, erllama_server_fake_registry:gguf(4096)),
    {ok, #{name := Id}} = erllama_server_api:register_model(
        Path, maps:merge(#{name => Name, backend => erllama_model_stub, step_delay_ms => 1}, Extra)
    ),
    Id.

run(Model, Opts) ->
    Spec = maps:merge(
        #{
            model => Model,
            messages => [#{role => user, content => <<"hi">>}],
            opts => #{response_tokens => 3}
        },
        Opts
    ),
    {ok, #{run_id := Run}} = erllama_server_api:start_run(Spec),
    Run.

phase(Run) ->
    case erllama_server_api:inspect(Run) of
        {ok, #{phase := P}} -> P;
        _ -> undefined
    end.

model_waiting(M) ->
    {ok, #{models := Ms}} = erllama_server_api:status(),
    hd([W || #{id := Id, waiting := W} <- Ms, Id =:= M] ++ [none]).

failures() ->
    {ok, Fs} = erllama_server_api:failures(50),
    Fs.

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
