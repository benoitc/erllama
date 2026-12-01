%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
-module(erllama_dspark_checkpoint_SUITE).

-export([all/0, init_per_suite/1, end_per_suite/1, restore_and_continue/1, cached_model_reload/1]).

all() -> [restore_and_continue, cached_model_reload].

init_per_suite(Config) ->
    case {os:getenv("ERLLAMA_DSPARK_TARGET"), os:getenv("ERLLAMA_DSPARK_HEAD")} of
        {false, _} -> {skip, "set ERLLAMA_DSPARK_TARGET and ERLLAMA_DSPARK_HEAD"};
        {_, false} -> {skip, "set ERLLAMA_DSPARK_TARGET and ERLLAMA_DSPARK_HEAD"};
        {Target, Head} -> [{target, Target}, {head, Head} | Config]
    end.

end_per_suite(_Config) -> ok.

restore_and_continue(Config) ->
    Head = proplists:get_value(head, Config),
    {ok, Id} = erllama_fingerprint:derive(Head, safe),
    MOpts = #{n_gpu_layers => 0, devices => none},
    {ok, T} = erllama_nif:load_model(proplists:get_value(target, Config), MOpts),
    {ok, D} = erllama_nif:load_model(Head, MOpts#{load_mtp => true}),
    try
        dspark = erllama_nif:draft_variant(D),
        COpts = #{
            n_ctx => 256, n_seq_max => 2, kv_unified => true, n_batch => 128, n_ubatch => 128
        },
        {ok, C} = erllama_nif:new_context(T, erllama_model_llama:family_context_opts(COpts, T)),
        try
            checkpoint(C, T, D, Id)
        after
            erllama_nif:free_context(C)
        end
    after
        erllama_nif:free_model(D),
        erllama_nif:free_model(T)
    end.

checkpoint(C, T, D, Id) ->
    Prompt = erllama_nif:tokenize(T, <<"The sea is blue and the sky is clear.">>, #{}),
    Last = lists:last(Prompt),
    Prefix = lists:droplast(Prompt),
    prefill(C, 0, Prefix),
    Legacy = erllama_nif:kv_pack(C, Prefix, length(Prefix)),
    ok = erllama_nif:kv_seq_rm(C, 0, 0, -1),
    {ok, Ref} = erllama_nif:mtp_new(C, D, #{n_max => 1, dspark_checkpoint_id => Id}),
    prefill(C, 0, Prefix),
    Bin = erllama_nif:kv_pack(C, Prefix, length(Prefix)),
    <<"EDSK", 1, 0:24, Id:32/binary, NT:64, ND:64, NA:64, _:NT/binary, _:ND/binary, _:NA/binary>> =
        Bin,
    true = NT > 0 andalso ND > 0 andalso NA > 0,
    WrongId = crypto:hash(sha256, <<"different draft head">>),
    <<"EDSK", V:4/binary, Id:32/binary, Rest/binary>> = Bin,
    lists:foreach(
        fun(Bad) ->
            {error, unpack_failed} = erllama_nif:kv_unpack(C, Bad, 0),
            Bin = erllama_nif:kv_pack(C, Prefix, length(Prefix))
        end,
        [
            Legacy,
            <<"EDSK", V/binary, WrongId/binary, Rest/binary>>,
            <<"EDSK", V/binary, Id/binary, 16#ffffffffffffffff:64, Rest/binary>>,
            binary:part(Bin, 0, byte_size(Bin) - 1),
            <<Bin/binary, 0>>
        ]
    ),
    ok = erllama_nif:kv_seq_cp(C, 0, 1),
    Fork = erllama_nif:kv_pack(C, Prefix, length(Prefix), 1),
    true = features(Bin) =:= features(Fork),
    ok = erllama_nif:kv_seq_rm(C, 1, 0, -1),
    ok = erllama_nif:kv_unpack(C, Bin, 1),
    Fork = erllama_nif:kv_pack(C, Prefix, length(Prefix), 1),
    {ok, Live} = continuation(C, Ref, Last),
    %% A bad feature version follows valid target and drafter bytes. Discard both partial restores.
    Take = byte_size(Bin) - NA,
    <<Head:Take/binary, _, Tail/binary>> = Bin,
    {error, unpack_failed} = erllama_nif:kv_unpack(C, <<Head/binary, 255, Tail/binary>>, 0),
    -1 = erllama_nif:kv_seq_pos_max(C, 0),
    Fork = erllama_nif:kv_pack(C, Prefix, length(Prefix), 1),
    ok = erllama_nif:kv_unpack(C, Bin, 0),
    Bin = erllama_nif:kv_pack(C, Prefix, length(Prefix)),
    {ok, Live} = continuation(C, Ref, Last),
    #{drafted := Drafted} = erllama_nif:mtp_stats(Ref),
    true = Drafted >= 2,
    ok = erllama_nif:mtp_free(Ref),
    {error, unpack_failed} = erllama_nif:kv_unpack(C, Bin, 0),
    ok = erllama_nif:kv_unpack(C, Legacy, 0).

features(
    <<"EDSK", _:36/binary, NT:64, ND:64, NA:64, _:NT/binary, _:ND/binary, Features:NA/binary>>
) ->
    Features.

prefill(C, Seq, Tokens) ->
    {ok, _} = erllama_nif:step(C, [{Seq, {prefill, Tokens}}]).

continuation(C, Ref, Last) ->
    prefill(C, 0, [Last]),
    {ok, S} = erllama_nif:sampler_new(C, #{temperature => 0.0}),
    try
        erllama_nif:mtp_step(C, S, Ref, 0, 1)
    after
        erllama_nif:sampler_free(S)
    end.

cached_model_reload(Config) ->
    {ok, _} = application:ensure_all_started(erllama),
    Model = <<"dspark_checkpoint_reload">>,
    MOpts = #{devices => none, n_gpu_layers => 0},
    Cfg = #{
        model_path => proplists:get_value(target, Config),
        draft_model => proplists:get_value(head, Config),
        model_opts => MOpts,
        draft_model_opts => MOpts,
        context_opts => #{
            n_ctx => 512, n_batch => 128, n_ubatch => 128, n_seq_max => 2, kv_unified => true
        },
        context_size => 512,
        fingerprint => crypto:strong_rand_bytes(32),
        tier => ram,
        tier_srv => erllama_cache_ram,
        policy => #{
            min_tokens => 4,
            cold_min_tokens => 4,
            cold_max_tokens => 256,
            continued_interval => infinity,
            boundary_trim_tokens => 2,
            boundary_align_tokens => 2
        }
    },
    Prompt = binary:copy(<<"The sea is blue and the sky is clear. ">>, 4),
    Cold = cached_request(Model, Cfg, Prompt, #{speculative => false}),
    #{finish_key := Key, cache_hit_kind := cold} = Cold,
    {ok, _} = erllama_cache_meta_srv:lookup_exact_or_wait(Key, 5000),
    %% A new model context must resume the checkpoint before any fresh target features exist.
    Warm = cached_request(Model, Cfg, Prompt, #{}),
    #{cache_hit_kind := Kind, cache_delta := #{read := N}, speculative := #{drafted := D2}} = Warm,
    true = Kind =/= cold andalso N > 0 andalso D2 > 0,
    ok.

cached_request(Model, Cfg, Prompt, Opts) ->
    {ok, Model} = erllama:load_model(Model, Cfg),
    try
        {ok, #{stats := Stats}} = erllama:complete(Model, Prompt, Opts#{
            temperature => 0.0, response_tokens => 6
        }),
        Stats
    after
        ok = erllama:unload(Model)
    end.
