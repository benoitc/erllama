%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% A decode replaces every logits row of the context. A sequence the
%% decode did not hold keeps an index into rows that are gone: its next
%% sample answers `{error, stale_logits}' (before, it read another
%% sequence's row, or none and the process aborted). Re-decoding its
%% last token gives the row back, and the sequence then emits the token
%% it would have emitted had nothing else been decoded.
%%
%% Needs LLAMA_TEST_MODEL (a small GGUF, e.g. TinyLlama).
-module(erllama_stale_logits_SUITE).

-include_lib("common_test/include/ct.hrl").
-include_lib("stdlib/include/assert.hrl").

-export([all/0, init_per_suite/1, end_per_suite/1]).
-export([
    a_decode_without_the_seq_leaves_its_row_stale/1,
    prefill_then_step_continues_the_sequence/1,
    decode_one_refuses_a_row_another_seq_replaced/1,
    embedding_twice_gives_the_same_vector/1,
    embedding_refuses_a_busy_sequence_0/1,
    embedding_leaves_the_other_rows_stale/1
]).

all() ->
    [
        a_decode_without_the_seq_leaves_its_row_stale,
        prefill_then_step_continues_the_sequence,
        decode_one_refuses_a_row_another_seq_replaced,
        embedding_twice_gives_the_same_vector,
        embedding_refuses_a_busy_sequence_0,
        embedding_leaves_the_other_rows_stale
    ].

init_per_suite(Config) ->
    case os:getenv("LLAMA_TEST_MODEL") of
        false ->
            {skip, "LLAMA_TEST_MODEL is not set"};
        Path ->
            {ok, _} = application:ensure_all_started(erllama),
            [{model, Path} | Config]
    end.

end_per_suite(_Config) ->
    ok.

a_decode_without_the_seq_leaves_its_row_stale(Config) ->
    with_model(Config, fun(M, PA, PB) ->
        %% Both sequences decoded together: the reference next tokens.
        {RefA, RefB} = with_context(M, fun(C, Sa, Sb) ->
            {ok, _} = erllama_nif:step(C, [{0, {prefill, PA}}, {1, {prefill, PB}}]),
            {ok, R} = erllama_nif:step(C, [{0, {decode, Sa}}, {1, {decode, Sb}}]),
            {token(0, R), token(1, R)}
        end),
        with_context(M, fun(C, Sa, Sb) ->
            {ok, _} = erllama_nif:step(C, [{0, {prefill, PA}}, {1, {prefill, PB}}]),
            %% Sequence 0 alone: sequence 1's row is gone.
            {ok, R0} = erllama_nif:step(C, [{0, {decode, Sa}}]),
            ?assertEqual(RefA, token(0, R0)),
            ?assertEqual({error, stale_logits}, erllama_nif:step(C, [{1, {decode, Sb}}])),
            %% Its last token decoded again gives the row back.
            ok = erllama_nif:kv_seq_rm(C, 1, length(PB) - 1, -1),
            {ok, _} = erllama_nif:step(C, [{1, {prefill, [lists:last(PB)]}}]),
            {ok, R1} = erllama_nif:step(C, [{1, {decode, Sb}}]),
            ?assertEqual(RefB, token(1, R1))
        end)
    end).

%% prefill/2 extends sequence 0: a step on it then decodes after the
%% prefilled token, from its row.
prefill_then_step_continues_the_sequence(Config) ->
    with_model(Config, fun(M, PA, _PB) ->
        T = lists:last(PA),
        Ref = with_context(M, fun(C, Sa, _) ->
            {ok, _} = erllama_nif:step(C, [{0, {prefill, PA ++ [T]}}]),
            {ok, R} = erllama_nif:step(C, [{0, {decode, Sa}}]),
            token(0, R)
        end),
        with_context(M, fun(C, Sa, _) ->
            {ok, _} = erllama_nif:step(C, [{0, {prefill, PA}}]),
            ok = erllama_nif:prefill(C, [T]),
            {ok, R} = erllama_nif:step(C, [{0, {decode, Sa}}]),
            ?assertEqual(Ref, token(0, R))
        end)
    end).

%% decode_one samples sequence 0: after a decode of sequence 1 alone its
%% row is gone, not sequence 1's to take.
decode_one_refuses_a_row_another_seq_replaced(Config) ->
    with_model(Config, fun(M, PA, PB) ->
        with_context(M, fun(C, _, _) ->
            ok = erllama_nif:prefill(C, PA),
            {ok, _} = erllama_nif:step(C, [{1, {prefill, PB}}]),
            ?assertEqual({error, stale_logits}, erllama_nif:decode_one(C))
        end)
    end).

%% An embedding starts from an empty sequence 0 and leaves it empty, so
%% it does not depend on what was embedded before.
embedding_twice_gives_the_same_vector(Config) ->
    with_model(Config, fun(M, PA, _PB) ->
        with_context(M, fun(C, _, _) ->
            {ok, V1} = erllama_nif:embed(C, PA),
            ?assertEqual(-1, erllama_nif:kv_seq_pos_max(C, 0)),
            {ok, V2} = erllama_nif:embed(C, PA),
            ?assertEqual(V1, V2)
        end)
    end).

%% Sequence 0 holding a generation's cells: the embedding would be read
%% after them and overwrite them, so it is refused.
embedding_refuses_a_busy_sequence_0(Config) ->
    with_model(Config, fun(M, PA, PB) ->
        with_context(M, fun(C, _, _) ->
            {ok, _} = erllama_nif:step(C, [{0, {prefill, PA}}]),
            ?assertEqual({error, busy}, erllama_nif:embed(C, PB)),
            ?assertEqual(length(PA) - 1, erllama_nif:kv_seq_pos_max(C, 0))
        end)
    end).

%% An embedding replaces every logits row: a sequence decoding beside it
%% is stale, and its last token decoded again gives the row back.
embedding_leaves_the_other_rows_stale(Config) ->
    with_model(Config, fun(M, PA, PB) ->
        RefB = with_context(M, fun(C, _, Sb) ->
            {ok, _} = erllama_nif:step(C, [{1, {prefill, PB}}]),
            {ok, R} = erllama_nif:step(C, [{1, {decode, Sb}}]),
            token(1, R)
        end),
        with_context(M, fun(C, _, Sb) ->
            {ok, _} = erllama_nif:step(C, [{1, {prefill, PB}}]),
            {ok, _} = erllama_nif:embed(C, PA),
            ?assertEqual({error, stale_logits}, erllama_nif:step(C, [{1, {decode, Sb}}])),
            ok = erllama_nif:kv_seq_rm(C, 1, length(PB) - 1, -1),
            {ok, _} = erllama_nif:step(C, [{1, {prefill, [lists:last(PB)]}}]),
            {ok, R} = erllama_nif:step(C, [{1, {decode, Sb}}]),
            ?assertEqual(RefB, token(1, R))
        end)
    end).

with_model(Config, Fun) ->
    {ok, M} =
        case erllama_nif:load_model(?config(model, Config), #{n_gpu_layers => 0}) of
            {ok, X} -> {ok, X};
            {ok, X, _} -> {ok, X}
        end,
    try
        Tok = fun(T) ->
            erllama_nif:tokenize(M, T, #{add_special => true, parse_special => false})
        end,
        Fun(
            M,
            Tok(<<"The history of ocean navigation begins with">>),
            Tok(<<"A modern operating system schedules its threads with">>)
        )
    after
        erllama_nif:free_model(M)
    end.

with_context(M, Fun) ->
    {ok, C} = erllama_nif:new_context(M, #{n_ctx => 512, n_batch => 128, n_seq_max => 2}),
    try
        {ok, Sa} = erllama_nif:sampler_new(C, #{temperature => 0.0}),
        {ok, Sb} = erllama_nif:sampler_new(C, #{temperature => 0.0}),
        Fun(C, Sa, Sb)
    after
        erllama_nif:free_context(C)
    end.

token(Seq, Results) ->
    {Seq, {token, T, _}} = lists:keyfind(Seq, 1, Results),
    T.
