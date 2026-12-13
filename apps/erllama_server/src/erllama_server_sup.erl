%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_server_sup).
-moduledoc false.
-behaviour(supervisor).

-export([start_link/0]).
-export([init/1]).

-define(SERVER, ?MODULE).

start_link() ->
    supervisor:start_link({local, ?SERVER}, ?MODULE, []).

%% With rest_for_one, restarting the job table also stops its jobs.
%% Start the listener last so every service it calls is available.
init([]) ->
    SupFlags = #{strategy => rest_for_one, intensity => 5, period => 30},
    Children =
        case erllama_server_config:get(role) of
            rank -> [worker(erllama_server_http)];
            serving -> serving_children()
        end,
    {ok, {SupFlags, Children}}.

serving_children() ->
    Models = erllama_server_config:get(models),
    erllama_server_group_boot:coordinators(Models) ++
        [
            worker(erllama_server_failures),
            worker(erllama_server_registry),
            worker(erllama_server_models),
            worker(erllama_server_runs),
            worker(erllama_server_responses),
            supervisor(erllama_server_run_sup),
            supervisor(erllama_server_pull_sup)
        ] ++ erllama_server_group_boot:loaders(Models) ++ [worker(erllama_server_http)].

supervisor(Mod) ->
    #{id => Mod, start => {Mod, start_link, []}, type => supervisor, shutdown => infinity}.

worker(Mod) ->
    #{id => Mod, start => {Mod, start_link, []}, type => worker, shutdown => 5000}.
