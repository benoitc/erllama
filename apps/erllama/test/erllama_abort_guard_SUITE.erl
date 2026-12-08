%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% NIF calls whose arguments llama.cpp answers with an assertion, which
%% aborts the whole VM: they must return an error instead. Each case runs
%% in a peer node, so an abort fails the case rather than the test run.
%%
%% Needs LLAMA_TEST_MODEL (a small GGUF, e.g. TinyLlama).
-module(erllama_abort_guard_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([all/0, init_per_suite/1, end_per_suite/1]).
-export([
    sampling_a_row_the_last_decode_did_not_produce/1,
    a_sequence_id_past_n_seq_max_is_refused/1
]).
%% Run inside the peer.
-export([stale_row/1, seq_ids/1]).

all() ->
    [
        sampling_a_row_the_last_decode_did_not_produce,
        a_sequence_id_past_n_seq_max_is_refused
    ].

init_per_suite(Config) ->
    case os:getenv("LLAMA_TEST_MODEL") of
        false -> {skip, "LLAMA_TEST_MODEL is not set"};
        Path -> [{model, Path} | Config]
    end.

end_per_suite(_Config) ->
    ok.

%% Sequence 0's last logits row was row 9 of a ten-token prefill; a
%% one-token prefill then leaves a single row. Sampling sequence 0 asked
%% llama.cpp for a row it no longer held; it now samples the new row.
sampling_a_row_the_last_decode_did_not_produce(Config) ->
    ?assertMatch({ok, [{0, {token, _, _}}]}, in_peer(stale_row, ?config(model, Config))).

%% A context of two sequences: every NIF taking a sequence id refuses 2.
%% llama.cpp asserts on it in its KV cache.
a_sequence_id_past_n_seq_max_is_refused(Config) ->
    Results = in_peer(seq_ids, ?config(model, Config)),
    ct:pal("~p", [Results]),
    [?assertEqual({Call, badarg}, {Call, R}) || {Call, R} <- Results].

stale_row(Path) ->
    with_context(Path, #{n_seq_max => 2}, fun(M, C) ->
        {ok, S} = erllama_nif:sampler_new(C, #{temperature => 0.0}),
        P = tokens(M, <<"The history of ocean navigation begins with the">>),
        true = length(P) >= 3,
        {ok, _} = erllama_nif:step(C, [{0, {prefill, P}}]),
        ok = erllama_nif:prefill(C, [lists:last(P)]),
        erllama_nif:step(C, [{0, {decode, S}}])
    end).

seq_ids(Path) ->
    with_context(Path, #{n_seq_max => 2}, fun(M, C) ->
        P = tokens(M, <<"Hello there">>),
        {ok, _} = erllama_nif:step(C, [{0, {prefill, P}}]),
        Bin = erllama_nif:kv_pack(C, P, length(P), 0),
        true = is_binary(Bin),
        Calls = [
            {kv_seq_rm, fun() -> erllama_nif:kv_seq_rm(C, 2, 0, -1) end},
            {kv_seq_pos_max, fun() -> erllama_nif:kv_seq_pos_max(C, 2) end},
            {kv_seq_cp, fun() -> erllama_nif:kv_seq_cp(C, 0, 2) end},
            {kv_pack, fun() -> erllama_nif:kv_pack(C, P, length(P), 2) end},
            {kv_unpack, fun() -> erllama_nif:kv_unpack(C, Bin, 2) end},
            {step, fun() -> erllama_nif:step(C, [{2, {prefill, P}}]) end}
        ],
        [{Name, outcome(F)} || {Name, F} <- Calls]
    end).

outcome(F) ->
    try F() of
        R -> R
    catch
        error:badarg -> badarg
    end.

with_context(Path, COpts, Fun) ->
    {ok, M} =
        case erllama_nif:load_model(Path, #{n_gpu_layers => 0}) of
            {ok, X} -> {ok, X};
            {ok, X, _} -> {ok, X}
        end,
    {ok, C} = erllama_nif:new_context(M, maps:merge(#{n_ctx => 512, n_batch => 128}, COpts)),
    try
        Fun(M, C)
    after
        erllama_nif:free_context(C),
        erllama_nif:free_model(M)
    end.

tokens(M, Text) ->
    erllama_nif:tokenize(M, Text, #{add_special => true, parse_special => false}).

%% `Fun(Path)' of this module in a fresh peer node with this node's code
%% path; the peer must still be running afterwards.
in_peer(Fun, Path) ->
    Args = lists:append([["-pa", D] || D <- code:get_path()]),
    Peer =
        case peer:start(#{connection => standard_io, args => Args}) of
            {ok, P} -> P;
            {ok, P, _} -> P
        end,
    try
        {ok, _} = peer:call(Peer, application, ensure_all_started, [erllama], 60000),
        Result = peer:call(Peer, ?MODULE, Fun, [Path], 120000),
        ?assertEqual(running, peer:get_state(Peer)),
        Result
    after
        try
            peer:stop(Peer)
        catch
            _:_ -> ok
        end
    end.
