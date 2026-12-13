%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_server_responses).
-moduledoc false.
%% A response and its immutable continuation share one JSON file.
%% Each branch owns its history, even after the parent is deleted.
%%
%% A response whose client went away is kept by a process of this
%% server's (`keep_when_done/1'), which waits for the run to end, so
%% the save does not depend on the request that started it.

-behaviour(gen_server).

-export([start_link/0, put/4, get/1, continue/1, delete/1, keep_when_done/1]).
-export([init/1, handle_call/3, handle_cast/2, handle_info/2]).

-define(TAB, ?MODULE).

-record(state, {}).
-type state() :: #state{}.

-spec start_link() -> {ok, pid()} | {error, term()}.
start_link() ->
    gen_server:start_link({local, ?MODULE}, ?MODULE, [], []).

-type cache_key() :: binary() | undefined.

-spec put(binary(), map(), [map()], cache_key()) -> ok | {error, term()}.
put(Id, Response, Messages, Key) ->
    gen_server:call(?MODULE, {put, Id, Response, Messages, Key}).

-spec continue(binary()) -> {ok, [map()], cache_key()} | {error, not_found}.
continue(Id) ->
    case ets:lookup(?TAB, Id) of
        [{Id, _, Messages, Key}] -> {ok, Messages, Key};
        [] -> {error, not_found}
    end.

-spec get(binary()) -> {ok, map()} | {error, not_found}.
get(Id) ->
    case ets:lookup_element(?TAB, Id, 2, undefined) of
        undefined -> {error, not_found};
        Response -> {ok, Response}
    end.

-spec delete(binary()) -> ok | {error, not_found}.
delete(Id) ->
    gen_server:call(?MODULE, {delete, Id}).

%% Run `Keep' in a process of this server's: it outlives the caller,
%% and a crash is logged, not propagated.
-spec keep_when_done(fun(() -> term())) -> ok.
keep_when_done(Keep) when is_function(Keep, 0) ->
    gen_server:cast(?MODULE, {keep_when_done, Keep}).

-spec init([]) -> {ok, state()}.
init([]) ->
    _ = ets:new(?TAB, [named_table, set, protected, {read_concurrency, true}]),
    _ = [load(F) || F <- filelib:wildcard("*.json", dir())],
    {ok, #state{}}.

dir() -> filename:join(erllama_server_config:data_dir(), "responses").

path(Id) -> filename:join(dir(), <<Id/binary, ".json">>).

load(File) ->
    try
        {ok, Bin} = file:read_file(filename:join(dir(), File)),
        #{<<"id">> := Id, <<"response">> := R, <<"messages">> := Messages, <<"cache_key">> := Key} =
            json:decode(Bin),
        true = is_map(R) andalso is_list(Messages),
        true = ets:insert(?TAB, {Id, R, decode(Messages), decode_key(Key)})
    catch
        _:_ -> logger:warning(#{msg => "unreadable stored response", file => File})
    end.

decode_key(null) -> undefined;
decode_key(B64) -> base64:decode(B64).

encode_key(undefined) -> null;
encode_key(Key) -> base64:encode(Key).

%% Only the message schema has atom keys. The response object and
%% function argument JSON belong to the client and stay untouched.
encode(#{type := image, data := Bytes}) ->
    #{type => image, data_base64 => base64:encode(Bytes)};
encode(#{content := Parts} = M) when is_list(Parts) ->
    M#{content := [encode(P) || P <- Parts]};
encode(M) ->
    M.

decode(#{<<"type">> := <<"image">>, <<"data_base64">> := Data}) ->
    #{type => image, data => base64:decode(Data)};
decode(#{<<"type">> := <<"text">>, <<"text">> := Text}) ->
    #{type => text, text => Text};
decode(#{<<"arguments">> := Args, <<"name">> := Name}) ->
    #{name => Name, arguments => Args};
decode(M) when is_map(M) ->
    #{
        K => decode(V)
     || K <- [role, content, tool_calls, tool_call_id, name, id, type, function],
        {ok, V} <- [maps:find(atom_to_binary(K), M)]
    };
decode(L) when is_list(L) -> [decode(X) || X <- L];
decode(V) ->
    V.

handle_call({put, Id, Response, Messages, Key}, _From, S) ->
    P = path(Id),
    Doc = json:encode(#{
        id => Id,
        response => Response,
        messages => [encode(M) || M <- Messages],
        cache_key => encode_key(Key)
    }),
    maybe
        ok ?= filelib:ensure_dir(P),
        ok ?= file:write_file(P, Doc, [raw, binary, sync]),
        true = ets:insert(?TAB, {Id, Response, Messages, Key}),
        {reply, ok, S}
    else
        {error, _} = E ->
            {reply, E, S}
    end;
handle_call({delete, Id}, _From, S) ->
    case ets:take(?TAB, Id) of
        [_] ->
            _ = file:delete(path(Id)),
            {reply, ok, S};
        [] ->
            {reply, {error, not_found}, S}
    end;
handle_call(_Req, _From, S) ->
    {reply, {error, unknown_call}, S}.

handle_cast({keep_when_done, Keep}, S) ->
    _ = spawn_monitor(Keep),
    {noreply, S};
handle_cast(_Msg, S) ->
    {noreply, S}.

handle_info({'DOWN', _, process, _, normal}, S) ->
    {noreply, S};
handle_info({'DOWN', _, process, _, Reason}, S) ->
    logger:warning(#{msg => "keeping a response failed", reason => Reason}),
    {noreply, S};
handle_info(_Msg, S) ->
    {noreply, S}.
