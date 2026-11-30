%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% Test helper for per-sequence GLM and LFM2 hybrid checkpoints with flash attention.
-module(erllama_kv_seq_state).

-export([parse/1, equal/2]).

%% MLA stores only keys. The file does not tag the KV layout or the recurrent
%% replay layout. Accept a layout only when it consumes the complete state.
parse(<<16#af143cd8:32/little, Seq:32/little-signed, Bin/binary>>) ->
    first([fun() -> parse(Bin, Seq, V) end || V <- [keys_only, keys_values]]);
parse(_) ->
    {error, no_state_header}.

parse(Bin, Seq, V) ->
    {Attn, Layout, Rest} = kv(Bin, V),
    Counts = lists:usort([N || {_, N, _, _, _} <- Layout]),
    first([
        fun() ->
            {Recr, Tail} = recurrent(Rest, Replay, Counts),
            {Idx, IdxLayout} = indexer(Tail),
            #{seq => Seq, attn => Attn, recr => Recr, idx => Idx, layout => {Layout, IdxLayout}}
        end
     || Replay <- [false, true]
    ]).

first([]) ->
    {error, unsupported_layout};
first([F | Fs]) ->
    try F() of
        #{seq := _} = State -> {ok, State};
        {ok, _} = State -> State;
        {error, _} -> first(Fs)
    catch
        throw:_ -> first(Fs);
        error:{badmatch, _} -> first(Fs)
    end.

equal(A, B) ->
    case {parse(A), parse(B)} of
        {{ok, SA}, {ok, SB}} -> compare(SA, SB);
        {{error, _} = E, _} -> {unparsable, a, E};
        {_, E} -> {unparsable, b, E}
    end.

compare(#{seq := S1}, #{seq := S2}) when S1 =/= S2 -> {seq, S1, S2};
compare(#{layout := L1}, #{layout := L2}) when L1 =/= L2 -> layout;
compare(#{attn := A1, recr := R1, idx := I1}, #{attn := A2, recr := R2, idx := I2}) ->
    case {cells(A1, A2), R1 =:= R2, cells(I1, I2)} of
        {true, true, true} -> true;
        {true, true, D} -> {idx, D};
        {true, false, _} -> recr;
        {D, _, _} -> {attn, D}
    end.

cells(K1, K2) when map_size(K1) =/= map_size(K2) -> {cell_count, map_size(K1), map_size(K2)};
cells(K1, K2) ->
    case [P || P <- lists:sort(maps:keys(K1)), maps:get(P, K1) =/= maps:get(P, K2, missing)] of
        [] -> true;
        [P | _] -> {pos, P}
    end.

indexer(<<>>) ->
    {#{}, absent};
indexer(Bin) ->
    {Cells, Layout, <<>>} = kv(Bin, keys_only),
    {Cells, Layout}.

%% For these two families each non-attention layer writes one typed R row
%% and one typed S row. Replay also writes a pending count per cell and
%% three untyped size-prefixed input rows (K, V, gate+beta) per recurrent layer.
recurrent(<<NCells:32/little, R0/binary>> = Bin, Replay, Counts) when NCells =< 1 ->
    R1 = recurrent_cells(NCells, R0, Replay),
    <<0:32/little, Layers:32/little, Entries/binary>> = R1,
    true = Layers > 0 andalso Layers =< 4096,
    Options =
        case Counts of
            [Attention] when Attention =< Layers -> [Layers - Attention];
            [] when NCells =:= 0 -> lists:seq(0, Layers);
            _ -> throw(bad_layer_count)
        end,
    recurrent_end(Options, Entries, NCells, Replay, Bin);
recurrent(_, _, _) ->
    throw(bad_recurrent).

recurrent_cells(0, Rest, _) ->
    Rest;
recurrent_cells(1, <<_Pos:32/little-signed, 0:32/little, R/binary>>, false) ->
    R;
recurrent_cells(1, <<_Pos:32/little-signed, 0:32/little, _Pending:32/little, R/binary>>, true) ->
    R;
recurrent_cells(_, _, _) ->
    throw(bad_recurrent_cell).

recurrent_end([], _, _, _, _) ->
    throw(bad_recurrent_rows);
recurrent_end([N | Ns], Entries, NCells, Replay, Bin) ->
    try
        R = skip_rows(2 * N, NCells, Entries, typed),
        Tail =
            case Replay of
                true -> skip_rows(3 * N, NCells, R, untyped);
                false -> R
            end,
        case Ns of
            [] -> ok;
            _ -> indexer(Tail)
        end,
        {binary:part(Bin, 0, byte_size(Bin) - byte_size(Tail)), Tail}
    catch
        throw:_ -> recurrent_end(Ns, Entries, NCells, Replay, Bin);
        error:{badmatch, _} -> recurrent_end(Ns, Entries, NCells, Replay, Bin)
    end.

skip_rows(0, _C, Bin, _) ->
    Bin;
skip_rows(N, C, <<T:32/little, Size:64/little, R/binary>>, typed) when T < 64 ->
    Bytes = C * Size,
    <<_:Bytes/binary, Next/binary>> = R,
    skip_rows(N - 1, C, Next, typed);
skip_rows(N, C, <<Size:64/little, R/binary>>, untyped) when Size > 0 ->
    Bytes = C * Size,
    <<_:Bytes/binary, Next/binary>> = R,
    skip_rows(N - 1, C, Next, untyped);
skip_rows(_, _, _, _) ->
    throw(bad_row).

kv(<<N:32/little, R/binary>>, V) when N >= 1, N =< 256 -> streams(N, R, V, #{}, []);
kv(_, _) -> throw(bad_kv_section).

streams(0, R, _, Acc, H) ->
    {Acc, lists:reverse(H), R};
streams(N, <<0:32/little, R/binary>>, V, Acc, H) ->
    streams(N - 1, R, V, Acc, [empty | H]);
streams(N, <<NC:32/little, R/binary>>, V, Acc, H) ->
    {Meta, R1} = meta(NC, R, []),
    <<0:32/little, NL:32/little, RotK:32/little, RotV:32/little, R2/binary>> = R1,
    true = NL > 0 andalso NL =< 4096,
    NAll =
        case V of
            keys_only -> NL;
            keys_values -> 2 * NL
        end,
    {LayerHeaders, Rows, R3} = layers(NAll, NC, R2, [], []),
    %% A duplicate position must not overwrite evidence from another cell.
    Added = [
        {P, {Seqs, [lists:nth(I, L) || L <- Rows]}}
     || {I, {P, Seqs}} <- lists:enumerate(Meta)
    ],
    All = maps:merge(Acc, maps:from_list(Added)),
    true = map_size(All) =:= map_size(Acc) + NC,
    streams(N - 1, R3, V, All, [{NC, NL, RotK, RotV, LayerHeaders} | H]);
streams(_, _, _, _, _) ->
    throw(bad_stream).

meta(0, R, A) ->
    {lists:reverse(A), R};
meta(N, <<P:32/little-signed, NS:32/little, R/binary>>, A) when NS =< 256 ->
    Bytes = NS * 4,
    <<Seqs:Bytes/binary, T/binary>> = R,
    meta(N - 1, T, [{P, Seqs} | A]);
meta(_, _, _) ->
    throw(bad_cell).

layers(0, _, R, H, A) ->
    {lists:reverse(H), lists:reverse(A), R};
layers(N, C, <<T:32/little, Size:64/little, R/binary>>, H, A) when T < 64, Size > 0 ->
    Bytes = Size * C,
    <<Data:Bytes/binary, Next/binary>> = R,
    layers(N - 1, C, Next, [{T, Size} | H], [[B || <<B:Size/binary>> <= Data] | A]);
layers(_, _, _, _, _) ->
    throw(bad_layer).
