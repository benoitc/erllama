%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_server_api).
-moduledoc """
The service API of the release: the one module the `erllama` CLI
calls over Erlang distribution and the HTTP adapters call in process.

Functions return `ok`, `{ok, Value}` or `{error, Reason}`. Passing arguments
of the wrong type can raise an exception. Clients call `hello/1` first
with the API version they speak.

A job (a run or a model download started with
`pull/2`) streams its events to the processes attached with `attach/3`
as `{erllama_server_run, JobId, Event}`. An event is
`#{seq := N, type := Type, data := Data}`:

- a run emits `started`, `loading` (its model is being loaded),
  `token`, `thinking`, `tool_call` and `logprobs`;
- a download emits `started` and `progress`.

Runs and downloads end with one of the terminal `done`, `cancelled`
and `error`. Subscribers ack
with `RunPid ! {ack, self(), Seq}`; one that falls too far behind gets
`{erllama_server_run, RunId, {dropped, NextSeq}}` and reattaches from
`NextSeq`.
""".

-export([
    api_version/0,
    hello/1,
    status/0,
    inspect/1,
    failures/1,
    models/0,
    model/1,
    model_entries/0,
    show/1,
    ps/0,
    embed/3,
    count_tokens/3,
    detokenize/2,
    register_model/2,
    load/2,
    load_model/2,
    unload/1,
    unload_model/1,
    alias/2,
    copy/2,
    remove/1,
    set_default/1,
    pull/2,
    start_run/1,
    attach/3,
    detach/2,
    cancel/1,
    result/1,
    run/1,
    runs/0
]).

-include("erllama_server_api.hrl").

-define(API_VSN, ?ERLLAMA_SERVER_API_VSN).

-doc "The API version this release speaks.".
-spec api_version() -> pos_integer().
api_version() -> ?API_VSN.

-doc """
Check that the client speaks this release's API version. Returns the
release identity, or `{error, {incompatible_api, #{server, client}}}`.
""".
-spec hello(term()) -> {ok, map()} | {error, {incompatible_api, map()}}.
hello(?API_VSN) ->
    {ok, #{
        api => ?API_VSN,
        server_vsn => app_vsn(erllama_server),
        erllama_vsn => app_vsn(erllama),
        node => node()
    }};
hello(Client) ->
    {error, {incompatible_api, #{server => ?API_VSN, client => Client}}}.

-doc """
Versions, loaded models, sequence use and waiters, runs by phase,
cache activity, memory pressure, VRAM and recent failures.
""".
-spec status() -> {ok, map()}.
status() ->
    {ok, erllama_server_status:status(?API_VSN, app_vsn(erllama_server), app_vsn(erllama))}.

-doc """
Inspect a run or download, including its model, status, current phase
and the next event sequence.
""".
-spec inspect(binary()) -> {ok, map()} | {error, term()}.
inspect(Id) ->
    erllama_server_status:inspect(Id).

-doc "The last `N` failures, newest first: kind, subject, reason, outcome.".
-spec failures(non_neg_integer()) -> {ok, [map()]}.
failures(N) when is_integer(N), N >= 0 ->
    {ok, erllama_server_failures:recent(N)}.

-doc """
The registry's models, with whether each is loaded, plus models loaded
directly through erllama (`registered => false`).
""".
-spec models() -> {ok, [map()]}.
models() ->
    Loaded = maps:from_list([{maps:get(id, I), I} || I <- erllama:list_models()]),
    Registered = [
        maps:merge(
            maps:with([name, source, size, sha256, status, default, keep_alive, group, reason], E),
            #{
                registered => true,
                loaded => is_map_key(Name, Loaded),
                mmproj => maps:get(mmproj, E, undefined) =/= undefined
            }
        )
     || #{name := Name} = E <- erllama_server_registry:list()
    ],
    Names = [N || #{name := N} <- Registered],
    Direct = [
        #{name => Id, registered => false, loaded => true, status => ok}
     || Id := _ <- Loaded, not lists:member(Id, Names)
    ],
    {ok, Registered ++ Direct}.

-doc """
The model named `Id` (or its registry alias) as `models/0` lists it,
or `{error, {unknown_model, Id}}`.
""".
-spec model(binary()) -> {ok, map()} | {error, {unknown_model, binary()}}.
model(Id) when is_binary(Id) ->
    {ok, Models} = models(),
    Want = erllama_server_registry:normalize(Id),
    case [M || #{name := N} = M <- Models, N =:= Id orelse N =:= Want] of
        [M | _] -> {ok, M};
        [] -> {error, {unknown_model, Id}}
    end.

-doc "The registry's entries, with every field it keeps (size, digest, details).".
-spec model_entries() -> {ok, [map()]}.
model_entries() ->
    {ok, erllama_server_registry:list()}.

-doc "One model: its registry entry, format metadata and load state.".
-spec show(binary()) -> {ok, map()} | {error, term()}.
show(Name) ->
    case erllama_server_registry:resolve(Name) of
        {ok, #{name := Id, load := #{backend := erllama_model_mlx}} = Entry} ->
            {ok, Entry#{
                metadata => #{format => mlx}, loaded => erllama:whereis(Id) =/= {error, not_loaded}
            }};
        {ok, #{name := Id, path := Path} = Entry} ->
            Meta =
                case erllama_server_gguf:read(Path) of
                    {ok, H} -> erllama_server_gguf:summary(H);
                    {error, R} -> #{error => R}
                end,
            {ok, Entry#{metadata => Meta, loaded => erllama:whereis(Id) =/= {error, not_loaded}}};
        {error, _} = E ->
            case erllama:model_info(Name) of
                {ok, Info} ->
                    {ok, #{name => Name, registered => false, info => maps:remove(pid, Info)}};
                {error, _} ->
                    E
            end
    end.

-doc "Loaded models, with holders and keep-alive for registry models.".
-spec ps() -> {ok, [map()]}.
ps() ->
    {ok, erllama_server_models:ps()}.

-doc """
Embed `Inputs` (texts, or token lists) with `Model` (`undefined` for
the default model). An embedding takes one of the `max_active_runs`
slots for as long as it runs, like a run: `{error, too_many_runs}`
when they are all in use. The model is loaded on demand, as for a run;
`Opts` may carry `keep_alive` (ms). Returns the model's id, one vector
per input and the number of input tokens.
""".
-spec embed(binary() | undefined, [binary() | [non_neg_integer()]], map()) ->
    {ok, #{model := binary(), vectors := [[float()]], prompt_tokens := non_neg_integer()}}
    | {error, term()}.
embed(Model, Inputs, Opts) when is_list(Inputs), is_map(Opts) ->
    erllama_server_inference:embed(Model, Inputs, Opts).

-doc """
How many tokens `Messages` take once rendered with `Model`'s chat
template (`Opts` as for a run's chat options). It takes no run slot,
so it answers while every slot is in use; a model that is not loaded
is loaded as for a run.
""".
-spec count_tokens(binary() | undefined, [map()], map()) ->
    {ok, non_neg_integer()} | {error, term()}.
count_tokens(Model, Messages, Opts) when is_list(Messages), is_map(Opts) ->
    erllama_server_inference:count_tokens(Model, Messages, Opts).

-doc "Detokenize `Tokens` with a loaded model.".
-spec detokenize(binary(), [non_neg_integer()]) -> {ok, binary()} | {error, term()}.
detokenize(Model, Tokens) when is_binary(Model), is_list(Tokens) ->
    erllama:detokenize(Model, Tokens).

-doc """
Register a GGUF file on the release machine. `Opts`: `name`, `mmproj`,
`n_ctx`, `n_gpu_layers`, `parallel` (requests served at once, default
`default_parallel`), `kv_unified`, `early_stream_token`, `chat_template`, `keep_alive`.
To serve on configured ranks, pass a `group` map with `group_id`, `generation`,
`world`, the local `coordinator` name and the `followers` node names in rank order.
A grouped model uses the ranks' context settings and stays loaded by default.
""".
-spec register_model(binary() | string(), map()) -> {ok, map()} | {error, term()}.
register_model(Path, Opts) when is_map(Opts) ->
    erllama_server_registry:register_local(Path, Opts).

-doc "Load a registry model now; its keep-alive starts at once.".
-spec load(binary(), map()) -> {ok, binary()} | {error, term()}.
load(Name, Opts) when is_map(Opts) ->
    erllama_server_models:load(Name, maps:get(keep_alive, Opts, undefined)).

-doc """
Register a local GGUF file or MLX checkpoint directory
and load it. `Opts` as for `register_model/2`.
""".
-spec load_model(binary() | string(), map()) -> {ok, binary()} | {error, term()}.
load_model(Path, Opts0) when is_map(Opts0) ->
    Opts =
        case maps:take(id, Opts0) of
            {Id, Rest} -> Rest#{name => Id};
            error -> Opts0
        end,
    case register_model(Path, Opts) of
        {ok, #{name := Name}} -> load(Name, Opts);
        {error, _} = E -> E
    end.

-doc """
Unload a model. Runs still using it end with an error event. A loaded
split model (one served by a rank group) is refused with
`{error, {split_model, Id}}`: unloading it would lose the group.
""".
-spec unload(binary()) -> ok | {error, term()}.
unload(Name) ->
    erllama_server_models:unload(Name).

-doc "Same as `unload/1`.".
-spec unload_model(binary()) -> ok | {error, term()}.
unload_model(Name) ->
    unload(Name).

-doc "Give a model a second name.".
-spec alias(binary(), binary()) -> ok | {error, term()}.
alias(Alias, Name) ->
    erllama_server_registry:alias(Alias, Name).

-doc "Copy a registry entry under a new name (same file).".
-spec copy(binary(), binary()) -> {ok, map()} | {error, term()}.
copy(Src, Dst) ->
    erllama_server_registry:copy(Src, Dst).

-doc """
Remove a model from the registry (unloading it first). A downloaded file
no other entry uses is deleted; a registered local file is kept. A loaded
split model is refused with `{error, {split_model, Id}}`.
""".
-spec remove(binary()) -> ok | {error, term()}.
remove(Name) ->
    case erllama_server_registry:resolve(Name) of
        {ok, #{name := Id}} ->
            case erllama_server_models:unload(Id) of
                {error, {split_model, _}} = E -> E;
                _ -> erllama_server_registry:remove(Id)
            end;
        {error, _} = E ->
            E
    end.

-doc "The model used when a request names none.".
-spec set_default(binary()) -> ok | {error, term()}.
set_default(Name) ->
    erllama_server_registry:set_default(Name).

-doc """
Download a model and register it; returns the job id to follow with
`attach/3`. `Source`: `hf://ORG/REPO[:QUANT]`, `hf://ORG/REPO/FILE.gguf`,
`https://...gguf`, `ollama://NAME[:TAG]` or `NAME[:TAG]`. `Opts`:
`name`, `sha256` (https), `revision` (hf), `n_ctx`, `n_gpu_layers`,
`parallel`, `kv_unified`, `keep_alive`.
""".
-spec pull(binary() | string(), map()) -> {ok, #{job_id := binary()}} | {error, term()}.
pull(Source, Opts) when is_map(Opts) ->
    case erllama_server_source:parse(Source) of
        {ok, #{ref := Ref} = S} ->
            Id = erllama_server_ids:pull(),
            Spec = #{run_id => Id, kind => pull, model => Ref, source => S, opts => Opts},
            case erllama_server_runs:start(Spec) of
                {ok, _} -> {ok, #{job_id => Id}};
                {error, _} = E -> E
            end;
        {error, _} = E ->
            E
    end.

-doc """
Start a run and return its id. `Spec`:

- `model`: a registry name or alias (loaded on demand), a model loaded
  directly through erllama, or absent for the default model.
- `keep_alive`: how long the model stays loaded after this run, in ms
  (or `infinity`); default the model's own.
- `messages`: the complete chat history: `#{role, content}`
  with binary content; an assistant message may carry `tool_calls`
  (OpenAI shape, or flat `#{name, arguments, id}` as `result/1` returns
  them), and a `tool` message must carry the `tool_call_id` it
  answers. Include any earlier turns in the message list.
- `prompt` supplies raw text instead of `messages`.
- `opts`: generation options: erllama's request options (`response_tokens`,
  `temperature`, `stop_sequences`, the sampler keys, `speculative`, a 32-byte `parent_key`, ...)
  and the chat keys `tools`, `tool_choice`, `parallel_tool_calls`,
  `json_schema`, `enable_thinking`, `reasoning_format`; any other key
  answers `{error, {invalid_option, Key}}`.
""".
-spec start_run(map()) -> {ok, #{run_id := binary()}} | {error, term()}.
start_run(Spec) when is_map(Spec) ->
    Opts0 = maps:get(opts, Spec, #{}),
    case erllama_server_generate:check_opts(Opts0) of
        ok ->
            case erllama_server_models:resolve(maps:get(model, Spec, undefined)) of
                {ok, {registry, #{name := Id} = Entry}} ->
                    Opts = maps:merge(maps:get(defaults, Entry, #{}), Opts0),
                    start_input(input(Spec), Id, Opts, Spec);
                {ok, {loaded, Id}} ->
                    start_input(input(Spec), Id, Opts0, Spec);
                {error, _} = E ->
                    E
            end;
        {error, _} = E ->
            E
    end;
start_run(_Spec) ->
    {error, invalid_spec}.

start_input({error, _} = E, _Model, _Opts, _Spec) ->
    E;
start_input(Input, Model, Opts, Spec) ->
    launch(#{
        run_id => erllama_server_ids:run(),
        model => Model,
        input => Input,
        opts => Opts,
        keep_alive => maps:get(keep_alive, Spec, undefined)
    }).

launch(#{run_id := RunId} = RunSpec) ->
    case erllama_server_runs:start(RunSpec) of
        {ok, Pid} ->
            case go(Pid) of
                ok ->
                    {ok, #{run_id => RunId}};
                {error, _} = E ->
                    E
            end;
        {error, _} = E ->
            E
    end.

go(Pid) ->
    try
        erllama_server_run:go(Pid)
    catch
        exit:{timeout, _} ->
            _ = supervisor:terminate_child(erllama_server_run_sup, Pid),
            {error, start_timeout}
    end.

input(#{messages := Msgs, prompt := _}) when is_list(Msgs) ->
    {error, {invalid_spec, messages_and_prompt}};
input(#{prompt := P}) when is_binary(P), P =/= <<>> ->
    {prompt, P};
input(#{messages := [_ | _] = Msgs}) ->
    messages(Msgs, []);
input(_) ->
    {error, {missing, messages}}.

messages([], Acc) ->
    {messages, lists:reverse(Acc)};
messages([M | Rest], Acc) ->
    case erllama_server_generate:message(M) of
        {ok, Msg} -> messages(Rest, [Msg | Acc]);
        {error, _} = E -> E
    end.

-doc """
Subscribe `Pid` to a run from sequence `Cursor` (0: from the start).
Returns the buffered events from `Cursor` on, the run pid to ack to
and the run status; a finished run returns its events without
subscribing. `{error, {gap, Oldest}}` when `Cursor` is older than the
buffer: attach again from `Oldest` to accept the loss.
""".
-spec attach(binary(), pid(), non_neg_integer()) -> {ok, map()} | {error, term()}.
attach(RunId, Pid, Cursor) when is_pid(Pid), is_integer(Cursor), Cursor >= 0 ->
    with_run(RunId, fun(RunPid) -> erllama_server_job:attach(RunPid, Pid, Cursor) end).

-doc "Stop sending a run's events to `Pid`. The run goes on.".
-spec detach(binary(), pid()) -> ok | {error, term()}.
detach(RunId, Pid) ->
    with_run(RunId, fun(RunPid) -> erllama_server_job:detach(RunPid, Pid) end).

-doc "Cancel a run. Its last event is `cancelled`. Idempotent.".
-spec cancel(binary()) -> ok | {error, term()}.
cancel(RunId) ->
    with_run(RunId, fun erllama_server_job:cancel/1).

-doc """
The result of a finished run: `status`, `content`, `reasoning`,
`tool_calls`, `finish_reason`, `usage`, `timings`; or `status` and
`error` for a failed run. `{error, running}` before it finishes.
""".
-spec result(binary()) -> {ok, map()} | {error, term()}.
result(RunId) ->
    with_run(RunId, fun erllama_server_job:result/1).

-doc "One run's id, model, status and next sequence.".
-spec run(binary()) -> {ok, map()} | {error, term()}.
run(RunId) ->
    with_run(RunId, fun erllama_server_job:info/1).

-doc "The runs the release still holds, oldest first.".
-spec runs() -> {ok, [map()]}.
runs() ->
    {ok, [maps:remove(pid, R) || R <- erllama_server_runs:list()]}.

with_run(RunId, Fun) ->
    case erllama_server_runs:lookup(RunId) of
        {ok, #{pid := Pid}} -> Fun(Pid);
        {error, _} = E -> E
    end.

app_vsn(App) ->
    case application:get_key(App, vsn) of
        {ok, V} -> list_to_binary(V);
        undefined -> <<"unknown">>
    end.
