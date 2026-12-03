%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_cache_radix).
-moduledoc false.
-export([init/0, entry/1, install/2, delete/1, lengths/2, size_of/1]).
-export_type([entry/0]).

-type entry() :: non_neg_integer() | {map(), binary()}.

-spec init() -> ok.
init() ->
    case application:get_env(erllama, cache_prefix_index, lengths) of
        lengths ->
            ok;
        radix ->
            ?MODULE = ets:new(?MODULE, [
                named_table, protected, ordered_set, {read_concurrency, true}
            ]),
            true = ets:insert(?MODULE, {legacy, 0}),
            ok;
        Other ->
            error({invalid_cache_prefix_index, Other})
    end.

%% A disk scanner may give us a slice of a multi-GB KVC file.
-spec entry(map()) -> entry().
entry(Meta) ->
    Text = maps:get(prompt_text, Meta, <<>>),
    case byte_size(Text) > 0 andalso ets:whereis(?MODULE) =/= undefined of
        true -> {maps:with([fingerprint, quant_type, ctx_params_hash], Meta), detach(Text)};
        false -> byte_size(Text)
    end.

detach(Text) ->
    case binary:referenced_byte_size(Text) > byte_size(Text) of
        true -> binary:copy(Text);
        false -> Text
    end.

namespace(#{fingerprint := Fp, quant_type := Q, ctx_params_hash := H}) ->
    erllama_cache_key:namespace(Fp, Q, H).

-spec size_of(entry()) -> non_neg_integer().
size_of({_, Text}) -> byte_size(Text);
size_of(N) -> N.

-spec install(binary(), entry()) -> ok.
install(Key, Entry) ->
    case ets:whereis(?MODULE) of
        undefined ->
            ok;
        _ ->
            remove_entry(Key),
            add_entry(Key, Entry)
    end.

add_entry(_, 0) ->
    ok;
add_entry(Key, N) when is_integer(N) ->
    _ = ets:update_counter(?MODULE, legacy, 1),
    true = ets:insert(?MODULE, {{entry, Key}, legacy}),
    ok;
add_entry(Key, {#{fingerprint := Fp, quant_type := Q, ctx_params_hash := H} = Meta, Text}) when
    is_binary(Fp), byte_size(Fp) =:= 32, is_binary(H), byte_size(H) =:= 32, is_binary(Text)
->
    case Text =/= <<>> andalso erllama_cache_key:make_text(Fp, Q, H, Text) =:= Key of
        true ->
            Ns = namespace(Meta),
            Prompt = detach(Text),
            insert(Ns, Prompt, Key),
            true = ets:insert(?MODULE, {{entry, Key}, {Ns, Prompt}}),
            ok;
        false ->
            add_entry(Key, byte_size(Text))
    end;
add_entry(Key, {_, Text}) when is_binary(Text) ->
    add_entry(Key, byte_size(Text)).

%% Node IDs survive insertion above a subtree. Publish a new branch's
%% children before replacing the edge visible to concurrent readers.
insert(Parent, Text = <<First, _/binary>>, Key) ->
    Edge = {Parent, First},
    case ets:lookup(?MODULE, Edge) of
        [] ->
            put_edge(Edge, Text, Key, make_ref());
        [{_, Label, Terminal, Child}] ->
            N = binary:longest_common_prefix([Text, Label]),
            <<Shared:N/binary, NewTail/binary>> = Text,
            case Label of
                Shared when NewTail =:= <<>> -> put_edge(Edge, Label, Key, Child);
                Shared ->
                    insert(Child, NewTail, Key);
                <<_:N/binary, OldTail/binary>> ->
                    Branch = make_ref(),
                    put_edge({Branch, binary:first(OldTail)}, OldTail, Terminal, Child),
                    NewTerminal =
                        case NewTail of
                            <<>> ->
                                Key;
                            _ ->
                                insert(Branch, NewTail, Key),
                                undefined
                        end,
                    put_edge(Edge, Shared, NewTerminal, Branch)
            end
    end.

put_edge(Edge, Label, Terminal, Child) ->
    true = ets:insert(?MODULE, {Edge, detach(Label), Terminal, Child}),
    ok.

-spec delete(binary()) -> ok.
delete(Key) ->
    case ets:whereis(?MODULE) of
        undefined -> ok;
        _ -> remove_entry(Key)
    end.

remove_entry(Key) ->
    case ets:take(?MODULE, {entry, Key}) of
        [{_, legacy}] ->
            _ = ets:update_counter(?MODULE, legacy, -1),
            ok;
        [{_, {Ns, Text}}] ->
            erase_path(Ns, Text);
        [] ->
            ok
    end.

erase_path(Parent, Text = <<First, _/binary>>) ->
    Edge = {Parent, First},
    [{_, Label, Terminal, Child}] = ets:lookup(?MODULE, Edge),
    N = byte_size(Label),
    <<Label:N/binary, Tail/binary>> = Text,
    Remaining =
        case Tail of
            <<>> ->
                undefined;
            _ ->
                erase_path(Child, Tail),
                Terminal
        end,
    case Remaining =:= undefined andalso empty_node(Child) of
        true -> ets:delete(?MODULE, Edge);
        false -> ets:update_element(?MODULE, Edge, {3, Remaining})
    end,
    ok.

empty_node(Child) ->
    case ets:next(?MODULE, {Child, -1}) of
        {Child, _} -> false;
        _ -> true
    end.

%% Length-only callers can still publish rows. Preserve longest-match
%% semantics by using the existing scan until the last such row goes away.
-spec lengths(map(), binary()) -> scan | [pos_integer()].
lengths(Meta, Bytes) ->
    case ets:whereis(?MODULE) of
        undefined ->
            scan;
        _ ->
            case ets:lookup_element(?MODULE, legacy, 2) of
                0 -> walk(namespace(Meta), Bytes, 0, []);
                _ -> scan
            end
    end.

walk(_, <<>>, _, Acc) ->
    Acc;
walk(Parent, Bytes = <<First, _/binary>>, Pos, Acc) ->
    case ets:lookup(?MODULE, {Parent, First}) of
        [{_, Label, Terminal, Child}] ->
            N = byte_size(Label),
            case Bytes of
                <<Label:N/binary, Tail/binary>> ->
                    Next =
                        case Terminal of
                            undefined -> Acc;
                            _ -> [Pos + N | Acc]
                        end,
                    walk(Child, Tail, Pos + N, Next);
                _ ->
                    Acc
            end;
        [] ->
            Acc
    end.
