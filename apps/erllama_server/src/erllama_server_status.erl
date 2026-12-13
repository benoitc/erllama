%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_server_status).
-moduledoc false.
%% The release's runtime view, behind erllama_server_api:status/0 and
%% inspect/1 (and so `erllama status', `erllama inspect' and
%% `GET /status'): runs, sequence demand and recent failures.

-export([status/3, inspect/1]).

-define(CACHE_COUNTERS, [
    hits_exact,
    hits_resume,
    hits_longest_prefix,
    misses,
    saves_cold,
    saves_continued,
    saves_finish,
    evictions,
    bytes_ram,
    bytes_disk
]).

-spec status(pos_integer(), binary(), binary()) -> map().
status(Api, ServerVsn, ErllamaVsn) ->
    #{
        api => Api,
        server_vsn => ServerVsn,
        erllama_vsn => ErllamaVsn,
        node => node(),
        models => erllama_server_models:ps(),
        active_runs => erllama_server_runs:active_count(run),
        active_pulls => erllama_server_runs:active_count(pull),
        runs => run_phases(),
        cache => maps:with(?CACHE_COUNTERS, erllama:counters()),
        pressure => pressure(),
        vram => vram(),
        failures => erllama_server_failures:recent(5),
        failure_counts => erllama_server_failures:counts()
    }.

-spec inspect(binary()) -> {ok, map()} | {error, term()}.
inspect(Id) ->
    case erllama_server_runs:lookup(Id) of
        {ok, #{pid := Pid, started_at := At} = Row} ->
            %% A phase only while the job runs.
            Keys =
                [run_id, kind, model, status] ++
                    [phase || maps:get(status, Row) =:= running],
            Base = (maps:with(Keys, Row))#{started_at => At},
            case catch_info(Pid) of
                {ok, Info} -> {ok, maps:merge(Base, Info)};
                {error, _} -> {ok, Base}
            end;
        {error, _} = E ->
            E
    end.

run_phases() ->
    lists:foldl(
        fun(#{phase := P}, Acc) -> maps:update_with(P, fun(N) -> N + 1 end, 1, Acc) end,
        #{},
        [R || #{kind := run, status := running} = R <- erllama_server_runs:list()]
    ).

catch_info(Pid) ->
    try
        erllama_server_job:info(Pid)
    catch
        exit:_ -> {error, gone}
    end.

pressure() ->
    case erllama:pressure() of
        {ok, P} -> P;
        {error, _} -> undefined
    end.

vram() ->
    try erllama:vram_info() of
        {ok, V} -> V;
        _ -> undefined
    catch
        _:_ -> undefined
    end.
