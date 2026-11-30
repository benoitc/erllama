%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_kv_seq_state_tests).
-include_lib("eunit/include/eunit.hrl").

replay_payload_and_indexer_test() ->
    A = kv([1, 2], 0, 0),
    I = kv([1, 2], 10, 0),
    R = recurrent(2, <<77>>),
    B = state(A, R, I),
    ?assertMatch(
        {ok, #{seq := 0, attn := #{1 := _, 2 := _}, recr := R, idx := #{1 := _, 2 := _}}},
        erllama_kv_seq_state:parse(B)
    ),
    B2 = state(kv([2, 1], 0, 0), R, kv([2, 1], 10, 0)),
    ?assertEqual(true, erllama_kv_seq_state:equal(B, B2)),
    ?assertEqual(recr, erllama_kv_seq_state:equal(B, state(A, recurrent(1, <<77>>), I))),
    ?assertEqual(recr, erllama_kv_seq_state:equal(B, state(A, recurrent(2, <<78>>), I))),
    ?assertMatch({idx, {pos, 1}}, erllama_kv_seq_state:equal(B, state(A, R, kv([1, 2], 11, 0)))),
    ?assertEqual(layout, erllama_kv_seq_state:equal(B, state(A, R, kv([1, 2], 10, 1)))),
    ?assertMatch({error, _}, erllama_kv_seq_state:parse(<<B/binary, 16#ff>>)),
    ?assertMatch({error, _}, erllama_kv_seq_state:parse(state(A, R, kv([1, 1], 10, 0)))),
    ?assertMatch(
        {error, _}, erllama_kv_seq_state:parse(state(A, binary:part(R, 0, byte_size(R) - 1), <<>>))
    ).

legacy_keys_and_values_test() ->
    K = kv([1, 2], 0, 0),
    V = <<0:32/little, 1:64/little, 5, 6>>,
    R = recurrent(off, <<>>),
    B = state(<<K/binary, V/binary>>, R, <<>>),
    ?assertMatch(
        {ok, #{attn := #{1 := {_, [<<1>>, <<5>>]}}, recr := R, idx := #{}}},
        erllama_kv_seq_state:parse(B)
    ),
    ?assertEqual(true, erllama_kv_seq_state:equal(B, B)).

state(A, R, I) -> <<16#af143cd8:32/little, 0:32/little, A/binary, R/binary, I/binary>>.

kv(Pos, Shift, RotK) ->
    Meta = [<<P:32/little, 1:32/little, 0:32/little>> || P <- Pos],
    iolist_to_binary([
        <<1:32/little, (length(Pos)):32/little>>,
        Meta,
        <<0:32/little, 1:32/little, RotK:32/little, 0:32/little, 0:32/little, 1:64/little>>,
        [P + Shift || P <- Pos]
    ]).

recurrent(Pending, Tail) ->
    {P, Replay} =
        case Pending of
            off ->
                {<<>>, <<>>};
            _ ->
                {
                    <<Pending:32/little>>,
                    <<1:64/little, 71, 2:64/little, 72, 73, 1:64/little, Tail/binary>>
                }
        end,
    <<1:32/little, 2:32/little, 0:32/little, P/binary, 0:32/little, 2:32/little, 0:32/little,
        2:64/little, 4, 5, 0:32/little, 1:64/little, 6, Replay/binary>>.
