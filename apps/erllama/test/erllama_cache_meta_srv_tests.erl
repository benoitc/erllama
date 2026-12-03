%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
-module(erllama_cache_meta_srv_tests).
-include_lib("eunit/include/eunit.hrl").
-include("erllama_cache.hrl").

%% =============================================================================
%% Fixtures
%% =============================================================================

with_srv(Body) ->
    {ok, _Meta} = erllama_cache_meta_srv:start_link(),
    {ok, _Ram} = erllama_cache_ram:start_link(),
    try
        Body()
    after
        erllama_test_helpers:stop_quiet(erllama_cache_ram),
        erllama_test_helpers:stop_quiet(erllama_cache_meta_srv)
    end.

key(N) ->
    crypto:hash(sha256, integer_to_binary(N)).

ns(N) ->
    crypto:hash(sha256, <<"ns-", (integer_to_binary(N))/binary>>).

%% Mirror the stub backend's detokenise: a token list renders to its
%% space-joined decimal ids. The cache key (v2) is over these bytes.
prompt_bytes(Tokens) ->
    iolist_to_binary(lists:join(<<" ">>, [integer_to_binary(T) || T <- Tokens])).

base_meta(Key, Tokens) ->
    #{
        save_reason => cold,
        quant_bits => 16,
        fingerprint => binary:copy(<<16#AA>>, 32),
        fingerprint_mode => safe,
        quant_type => f16,
        ctx_params_hash => binary:copy(<<16#BB>>, 32),
        tokens => Tokens,
        context_size => 4096,
        creation_time => 1000,
        last_used_time => 1000,
        hit_count => 0,
        prompt_text => prompt_bytes(Tokens),
        hostname => <<"test">>,
        erllama_version => <<"0.1.0">>,
        cache_key => Key
    }.

build_kvc_file(Path, Key, Tokens, Payload) ->
    Meta = base_meta(Key, Tokens),
    %% The cache_key the file actually carries is derived from its
    %% contents, not the Key argument; pass through both so the
    %% caller can choose whether to mismatch them in negative tests.
    {ok, Prefix} = erllama_cache_kvc:build(maps:remove(cache_key, Meta), Payload),
    file:write_file(Path, <<Prefix/binary, Payload/binary>>).

%% =============================================================================
%% Read-only lookup
%% =============================================================================

lookup_exact_miss_test() ->
    with_srv(fun() ->
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1)))
    end).

insert_available_makes_lookup_hit_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        {ok, Row} = erllama_cache_meta_srv:lookup_exact(key(1)),
        ?assertEqual(key(1), element(?POS_KEY, Row)),
        ?assertEqual(ram, element(?POS_TIER, Row)),
        ?assertEqual(available, element(?POS_STATUS, Row)),
        ?assertEqual(0, element(?POS_REFCOUNT, Row)),
        %% Rows install unpinned by default.
        ?assertEqual(false, element(?POS_PINNED, Row))
    end).

%% =============================================================================
%% Pinning (agent_prefix static-prefix protection)
%% =============================================================================

pin_protects_row_from_eviction_test() ->
    with_srv(fun() ->
        Ns = ns(1),
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:pin_row(Ns, key(1)),
        {ok, R1} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(true, element(?POS_PINNED, R1)),
        %% Full GC drops the unpinned row and keeps the pinned one.
        {evicted, _} = erllama_cache_meta_srv:gc(),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

%% Byte-targeted eviction drops the lowest-frecency row first: a row
%% that was checked out (hit + recency bump) outscores a cold one, so
%% the cold one goes when only one row's worth of bytes is targeted.
frecency_evicts_coldest_first_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 100, <<"H">>, {ram}),
        %% Warm key(2): bumps its hit count and recency above key(1).
        {ok, Ref, _, _, _, _} = erllama_cache_meta_srv:checkout(key(2), self()),
        ok = erllama_cache_meta_srv:checkin(Ref),
        {evicted, 1, 100} = erllama_cache_meta_srv:evict_bytes(100),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

%% The live-session key is protected: gc keeps it, and byte-targeted
%% eviction drops the non-live row first.
live_key_protected_from_eviction_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:set_live_key(key(1)),
        timer:sleep(20),
        {evicted, 1, 100} = erllama_cache_meta_srv:evict_bytes(100),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(2))),
        %% gc also keeps the live key.
        {evicted, _} = erllama_cache_meta_srv:gc(),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(1)))
    end).

%% A pinned row survives gc, but byte-targeted eviction CAN drop it as a
%% last resort once everything else is gone.
pinned_evictable_under_extreme_pressure_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:pin_row(ns(1), key(1)),
        %% Target needs both rows: the unpinned one goes first, the pinned
        %% one follows because nothing else frees enough.
        {evicted, 2, 200} = erllama_cache_meta_srv:evict_bytes(150),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

pin_new_key_unpins_prior_for_namespace_test() ->
    with_srv(fun() ->
        Ns = ns(1),
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:pin_row(Ns, key(1)),
        ok = erllama_cache_meta_srv:pin_row(Ns, key(2)),
        {ok, R1} = erllama_cache_meta_srv:dump(key(1)),
        {ok, R2} = erllama_cache_meta_srv:dump(key(2)),
        ?assertEqual(false, element(?POS_PINNED, R1)),
        ?assertEqual(true, element(?POS_PINNED, R2)),
        {evicted, _} = erllama_cache_meta_srv:gc(),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

%% =============================================================================
%% Checkout / checkin
%% =============================================================================

checkout_increments_refcount_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        {ok, Ref, ram, _Loc, <<"H">>, _Tokens} =
            erllama_cache_meta_srv:checkout(key(1), self()),
        {ok, Row} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(1, element(?POS_REFCOUNT, Row)),
        ok = erllama_cache_meta_srv:checkin(Ref),
        {ok, Row2} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(0, element(?POS_REFCOUNT, Row2))
    end).

checkout_misses_unknown_key_test() ->
    with_srv(fun() ->
        ?assertEqual(miss, erllama_cache_meta_srv:checkout(key(999), self()))
    end).

checkout_bumps_hit_counter_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        {ok, Row0} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(0, element(?POS_HITS, Row0)),
        {ok, Ref1, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
        ok = erllama_cache_meta_srv:checkin(Ref1),
        {ok, Ref2, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
        ok = erllama_cache_meta_srv:checkin(Ref2),
        {ok, Row1} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(2, element(?POS_HITS, Row1))
    end).

install_restores_hits_from_header_test() ->
    with_srv(fun() ->
        %% A 48-byte KVC header with hit_count = 7 at offset 12.
        Header =
            <<"KVC", 1:8, 16:8, 1:8, 0:16, 12:32/little, 7:32/little, 4096:32/little, 0:32, 0:64,
                0:64, 0:64>>,
        ok = erllama_cache_meta_srv:insert_available(
            key(1), disk, 100, Header, {disk, "x"}
        ),
        {ok, Row} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(7, element(?POS_HITS, Row))
    end).

%% =============================================================================
%% Longest byte-prefix lookup (ds4-style, content-addressed)
%% =============================================================================

prefix_key_meta() ->
    #{
        fingerprint => binary:copy(<<16#AA>>, 32),
        quant_type => f16,
        ctx_params_hash => binary:copy(<<16#BB>>, 32)
    }.

%% Insert an available row keyed over the rendered-byte prefix
%% `TextPrefix`, recording its byte length so the byte-prefix scan
%% can find it.
insert_text_row(Meta, TextPrefix) ->
    #{fingerprint := Fp, quant_type := QT, ctx_params_hash := Ctx} = Meta,
    K = erllama_cache_key:make_text(Fp, QT, Ctx, TextPrefix),
    ok = erllama_cache_meta_srv:insert_available(
        K, ram, 100, <<"H">>, {ram}, undefined, byte_size(TextPrefix)
    ),
    K.

lookup_longest_text_prefix_miss_test() ->
    with_srv(fun() ->
        Meta = prefix_key_meta(),
        ?assertEqual(
            miss,
            erllama_cache_meta_srv:lookup_longest_text_prefix(
                Meta, <<"some prompt bytes">>
            )
        )
    end).

lookup_longest_text_prefix_hit_test() ->
    with_srv(fun() ->
        Meta = prefix_key_meta(),
        K = insert_text_row(Meta, <<"the quick brown">>),
        {ok, 15, Row} =
            erllama_cache_meta_srv:lookup_longest_text_prefix(
                Meta, <<"the quick brown fox jumps">>
            ),
        ?assertEqual(K, element(?POS_KEY, Row))
    end).

lookup_longest_text_prefix_returns_longest_test() ->
    with_srv(fun() ->
        Meta = prefix_key_meta(),
        _KShort = insert_text_row(Meta, <<"the quick">>),
        KLong = insert_text_row(Meta, <<"the quick brown">>),
        {ok, 15, Row} =
            erllama_cache_meta_srv:lookup_longest_text_prefix(
                Meta, <<"the quick brown fox jumps">>
            ),
        ?assertEqual(KLong, element(?POS_KEY, Row))
    end).

%% A stored byte string that is not a prefix of the prompt must not
%% match, even when it is shorter than the prompt.
lookup_longest_text_prefix_non_prefix_test() ->
    with_srv(fun() ->
        Meta = prefix_key_meta(),
        _K = insert_text_row(Meta, <<"different text">>),
        ?assertEqual(
            miss,
            erllama_cache_meta_srv:lookup_longest_text_prefix(
                Meta, <<"the quick brown fox">>
            )
        )
    end).

%% A row keyed under a different fingerprint/quant/ctx never matches:
%% the recomputed candidate key folds in the querying namespace, so
%% no separate namespace fields are needed.
lookup_longest_text_prefix_namespace_isolated_test() ->
    with_srv(fun() ->
        OtherMeta = #{
            fingerprint => binary:copy(<<16#CC>>, 32),
            quant_type => f16,
            ctx_params_hash => binary:copy(<<16#BB>>, 32)
        },
        _K = insert_text_row(OtherMeta, <<"the quick">>),
        ?assertEqual(
            miss,
            erllama_cache_meta_srv:lookup_longest_text_prefix(
                prefix_key_meta(), <<"the quick brown fox">>
            )
        )
    end).

evict_bytes_zero_is_noop_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 200, <<"H">>, {ram}),
        ?assertEqual({evicted, 0, 0}, erllama_cache_meta_srv:evict_bytes(0)),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

checkout_two_holders_independent_refcounts_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, Ref, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
                Parent ! {claimed, Ref},
                receive
                    release -> ok = erllama_cache_meta_srv:checkin(Ref)
                end,
                Parent ! released
            end),
        {ok, Ref1, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
        receive
            {claimed, _} -> ok
        end,
        {ok, Row} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(2, element(?POS_REFCOUNT, Row)),
        Pid ! release,
        receive
            released -> ok
        end,
        {ok, Row2} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(1, element(?POS_REFCOUNT, Row2)),
        ok = erllama_cache_meta_srv:checkin(Ref1)
    end).

checkin_unknown_ref_is_noop_test() ->
    with_srv(fun() ->
        ?assertEqual(ok, erllama_cache_meta_srv:checkin(make_ref()))
    end).

down_decrements_refcount_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        Parent = self(),
        _Pid =
            spawn(fun() ->
                {ok, _Ref, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
                Parent ! claimed,
                exit(normal)
            end),
        receive
            claimed -> ok
        end,
        wait_for_refcount(key(1), 0, 2000),
        ok
    end).

%% =============================================================================
%% Reservation state machine
%% =============================================================================

reserve_creates_writing_row_test() ->
    with_srv(fun() ->
        {ok, _Token} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
        {ok, Row} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(writing, element(?POS_STATUS, Row))
    end).

reserve_rejects_already_present_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        ?assertEqual(
            {error, already_present},
            erllama_cache_meta_srv:reserve_save(key(1), disk, self())
        )
    end).

reserve_rejects_concurrent_writer_test() ->
    with_srv(fun() ->
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, _T} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
                Parent ! reserved,
                receive
                    stop -> ok
                end
            end),
        receive
            reserved -> ok
        end,
        ?assertEqual(
            {error, conflict},
            erllama_cache_meta_srv:reserve_save(key(1), disk, self())
        ),
        Pid ! stop
    end).

check_reservation_ok_with_valid_token_test() ->
    with_srv(fun() ->
        {ok, Token} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
        ?assertEqual(ok, erllama_cache_meta_srv:check_reservation(key(1), Token))
    end).

check_reservation_expired_for_unknown_token_test() ->
    with_srv(fun() ->
        {ok, _Token} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
        ?assertEqual(
            {error, expired},
            erllama_cache_meta_srv:check_reservation(key(1), make_ref())
        )
    end).

mark_published_advances_stage_test() ->
    with_srv(fun() ->
        {ok, Token} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
        ?assertEqual(
            ok,
            erllama_cache_meta_srv:mark_published(key(1), Token, "/tmp/whatever")
        )
    end).

announce_saved_promotes_to_available_test() ->
    with_srv(fun() ->
        {ok, Token} = erllama_cache_meta_srv:reserve_save(key(1), ram, self()),
        ok = erllama_cache_meta_srv:announce_saved(
            key(1), Token, 100, <<"H">>, undefined, 0
        ),
        {ok, Row} = erllama_cache_meta_srv:dump(key(1)),
        ?assertEqual(available, element(?POS_STATUS, Row)),
        ?assertEqual(<<"H">>, element(?POS_HEADER_BIN, Row))
    end).

cancel_reservation_clears_row_test() ->
    with_srv(fun() ->
        {ok, Token} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
        ok = erllama_cache_meta_srv:cancel_reservation(key(1), Token),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:dump(key(1)))
    end).

%% =============================================================================
%% Reservation cleanup on writer DOWN
%% =============================================================================

down_pre_link_clears_placeholder_test() ->
    with_srv(fun() ->
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, _T} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
                Parent ! reserved
            end),
        receive
            reserved -> ok
        end,
        wait_for_pid_dead(Pid, 1000),
        wait_for_row_gone(key(1), 2000)
    end).

down_post_link_with_valid_file_adopts_test() ->
    with_srv(fun() ->
        TmpDir = make_tmp_dir(),
        try
            Tokens = [1, 2, 3, 4, 5, 6, 7, 8],
            Payload = <<"x">>,
            CKey = erllama_cache_key:make(#{
                fingerprint => binary:copy(<<16#AA>>, 32),
                quant_type => f16,
                ctx_params_hash => binary:copy(<<16#BB>>, 32),
                text => prompt_bytes(Tokens)
            }),
            Path = filename:join(TmpDir, "adopt.kvc"),
            ok = build_kvc_file(Path, CKey, Tokens, Payload),
            Parent = self(),
            Pid =
                spawn(fun() ->
                    {ok, T} = erllama_cache_meta_srv:reserve_save(CKey, disk, self()),
                    ok = erllama_cache_meta_srv:mark_published(CKey, T, Path),
                    Parent ! ready
                end),
            receive
                ready -> ok
            end,
            wait_for_pid_dead(Pid, 1000),
            wait_until(
                fun() ->
                    case erllama_cache_meta_srv:lookup_exact(CKey) of
                        {ok, _} -> true;
                        _ -> false
                    end
                end,
                2000
            )
        after
            erllama_test_helpers:rm_rf(TmpDir)
        end
    end).

down_post_link_with_invalid_file_deletes_and_clears_test() ->
    with_srv(fun() ->
        TmpDir = make_tmp_dir(),
        try
            Path = filename:join(TmpDir, "bad.kvc"),
            file:write_file(Path, <<"not a kvc file">>),
            Parent = self(),
            Pid =
                spawn(fun() ->
                    {ok, T} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
                    ok = erllama_cache_meta_srv:mark_published(key(1), T, Path),
                    Parent ! ready
                end),
            receive
                ready -> ok
            end,
            wait_for_pid_dead(Pid, 1000),
            wait_for_row_gone(key(1), 2000),
            ?assertEqual({error, enoent}, file:read_file_info(Path))
        after
            erllama_test_helpers:rm_rf(TmpDir)
        end
    end).

%% =============================================================================
%% lookup_exact_or_wait
%% =============================================================================

wait_returns_immediately_on_available_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H">>, {ram}),
        {ok, _Row} = erllama_cache_meta_srv:lookup_exact_or_wait(key(1), 100)
    end).

wait_returns_miss_immediately_on_no_row_test() ->
    with_srv(fun() ->
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact_or_wait(key(1), 100))
    end).

wait_returns_miss_after_timeout_when_writing_test() ->
    with_srv(fun() ->
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, _T} = erllama_cache_meta_srv:reserve_save(key(1), ram, self()),
                Parent ! reserved,
                receive
                    stop -> ok
                end
            end),
        receive
            reserved -> ok
        end,
        Result = erllama_cache_meta_srv:lookup_exact_or_wait(key(1), 50),
        Pid ! stop,
        ?assertEqual(miss, Result)
    end).

wait_replies_when_save_publishes_test() ->
    with_srv(fun() ->
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, T} = erllama_cache_meta_srv:reserve_save(key(1), ram, self()),
                Parent ! reserved,
                receive
                    publish -> ok
                end,
                ok = erllama_cache_meta_srv:announce_saved(
                    key(1), T, 100, <<"H">>, undefined, 0
                )
            end),
        receive
            reserved -> ok
        end,
        Caller =
            spawn(fun() ->
                R = erllama_cache_meta_srv:lookup_exact_or_wait(key(1), 5000),
                Parent ! {result, R}
            end),
        timer:sleep(50),
        Pid ! publish,
        receive
            {result, Result} ->
                ?assertMatch({ok, _Row}, Result)
        after 5000 ->
            erlang:error(timeout)
        end,
        _ = Caller
    end).

%% =============================================================================
%% Eviction
%% =============================================================================

ram_writer_down_before_announce_drops_slab_test() ->
    with_srv(fun() ->
        Key = key(42),
        Self = self(),
        %% A writer that reserves, stores its slab, then dies before
        %% announcing must not leave the slab behind.
        {Pid, MRef} = spawn_monitor(fun() ->
            {ok, _Token} = erllama_cache_meta_srv:reserve_save(Key, ram, self()),
            ok = erllama_cache_ram:store(Key, <<"orphan">>),
            Self ! stored,
            receive
                never -> ok
            end
        end),
        receive
            stored -> ok
        after 5000 -> error(writer_did_not_store)
        end,
        ?assertMatch({ok, _}, erllama_cache_ram:load(Key)),
        exit(Pid, kill),
        receive
            {'DOWN', MRef, process, Pid, _} -> ok
        end,
        %% The DOWN reaches the meta server asynchronously; any call
        %% after it is processed in order.
        _ = erllama_cache_meta_srv:dump(Key),
        _ = sys:get_state(erllama_cache_meta_srv),
        ?assertEqual(miss, erllama_cache_ram:load(Key)),
        ?assertEqual(miss, erllama_cache_meta_srv:dump(Key))
    end).

invalidate_drops_available_row_test() ->
    with_srv(fun() ->
        ok = erllama_cache_counters:init(),
        erllama_cache_counters:reset(),
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H1">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 200, <<"H2">>, {ram}),
        ?assertEqual(ok, erllama_cache_meta_srv:invalidate(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:dump(key(1))),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(2))),
        ?assertEqual(1, erllama_cache_counters:get(?C_EVICTIONS)),
        %% The LRU index no longer holds the dropped key: gc only
        %% finds the remaining row.
        ?assertEqual({evicted, 1}, erllama_cache_meta_srv:gc())
    end).

invalidate_skips_checked_out_row_test() ->
    with_srv(fun() ->
        ok = erllama_cache_counters:init(),
        erllama_cache_counters:reset(),
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H1">>, {ram}),
        {ok, Ref, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
        ?assertEqual(skip, erllama_cache_meta_srv:invalidate(key(1))),
        ?assertMatch({ok, _}, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(0, erllama_cache_counters:get(?C_EVICTIONS)),
        ok = erllama_cache_meta_srv:checkin(Ref),
        ?assertEqual(ok, erllama_cache_meta_srv:invalidate(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1)))
    end).

invalidate_missing_row_test() ->
    with_srv(fun() ->
        ?assertEqual(miss, erllama_cache_meta_srv:invalidate(key(999)))
    end).

gc_evicts_unreferenced_rows_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H1">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 200, <<"H2">>, {ram}),
        {evicted, N} = erllama_cache_meta_srv:gc(),
        ?assertEqual(2, N),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

gc_skips_referenced_rows_test() ->
    with_srv(fun() ->
        ok = erllama_cache_meta_srv:insert_available(key(1), ram, 100, <<"H1">>, {ram}),
        ok = erllama_cache_meta_srv:insert_available(key(2), ram, 200, <<"H2">>, {ram}),
        {ok, _Ref, _, _, _, _} = erllama_cache_meta_srv:checkout(key(1), self()),
        {evicted, N} = erllama_cache_meta_srv:gc(),
        ?assertEqual(1, N),
        ?assertMatch({ok, _Row}, erllama_cache_meta_srv:lookup_exact(key(1))),
        ?assertEqual(miss, erllama_cache_meta_srv:lookup_exact(key(2)))
    end).

gc_skips_writing_rows_test() ->
    with_srv(fun() ->
        Parent = self(),
        Pid =
            spawn(fun() ->
                {ok, _T} = erllama_cache_meta_srv:reserve_save(key(1), disk, self()),
                Parent ! reserved,
                receive
                    stop -> ok
                end
            end),
        receive
            reserved -> ok
        end,
        {evicted, N} = erllama_cache_meta_srv:gc(),
        ?assertEqual(0, N),
        Pid ! stop
    end).

%% =============================================================================
%% Helpers
%% =============================================================================

wait_for_refcount(Key, Expected, TimeoutMs) ->
    Deadline = erlang:monotonic_time(millisecond) + TimeoutMs,
    wait_for_refcount_loop(Key, Expected, Deadline).

wait_for_refcount_loop(Key, Expected, Deadline) ->
    case erllama_cache_meta_srv:dump(Key) of
        {ok, Row} ->
            case element(?POS_REFCOUNT, Row) of
                Expected -> ok;
                _ -> retry_or_fail(Key, Expected, Deadline)
            end;
        miss when Expected =:= 0 ->
            ok;
        _ ->
            retry_or_fail(Key, Expected, Deadline)
    end.

retry_or_fail(Key, Expected, Deadline) ->
    case erlang:monotonic_time(millisecond) > Deadline of
        true ->
            erlang:error({refcount_not_reached, Key, Expected});
        false ->
            timer:sleep(10),
            wait_for_refcount_loop(Key, Expected, Deadline)
    end.

wait_for_pid_dead(Pid, TimeoutMs) ->
    Mon = erlang:monitor(process, Pid),
    receive
        {'DOWN', Mon, process, Pid, _} -> ok
    after TimeoutMs ->
        erlang:demonitor(Mon, [flush]),
        erlang:error(timeout)
    end.

wait_for_row_gone(Key, TimeoutMs) ->
    wait_until(fun() -> erllama_cache_meta_srv:dump(Key) =:= miss end, TimeoutMs).

wait_until(Pred, TimeoutMs) ->
    Deadline = erlang:monotonic_time(millisecond) + TimeoutMs,
    wait_until_loop(Pred, Deadline).

wait_until_loop(Pred, Deadline) ->
    case Pred() of
        true ->
            ok;
        false ->
            case erlang:monotonic_time(millisecond) > Deadline of
                true ->
                    erlang:error(timeout);
                false ->
                    timer:sleep(10),
                    wait_until_loop(Pred, Deadline)
            end
    end.

make_tmp_dir() ->
    Base = os:getenv("TMPDIR", "/tmp"),
    Dir = filename:join(
        Base,
        "erllama_cache_meta_srv_tests_" ++
            integer_to_list(erlang:unique_integer([positive]))
    ),
    ok = file:make_dir(Dir),
    Dir.

radix_longest_prefix_lifecycle_test() ->
    erllama_test_helpers:with_cache_index(radix, fun() ->
        with_srv(fun() ->
            M = prefix_key_meta(),
            O = M#{fingerprint := <<11:256>>},
            Put = fun(Meta, Text) ->
                Key = erllama_cache_key:make(Meta#{text => Text}),
                E = erllama_cache_radix:entry(Meta#{prompt_text => Text}),
                ok = erllama_cache_meta_srv:insert_available(
                    Key, ram, 100, <<>>, {ram}, undefined, E
                ),
                Key
            end,
            Get = fun(Meta, Query) ->
                case erllama_cache:lookup_longest_text_prefix(Meta, Query) of
                    {ok, _, Row} -> element(?POS_KEY, Row);
                    miss -> miss
                end
            end,
            A = Put(M, <<"abcde">>),
            B = Put(M, <<"abcxx">>),
            C = Put(M, <<"abc">>),
            D = Put(O, <<"abcde">>),
            ?assertEqual(A, Get(M, <<"abcdef">>)),
            ?assertEqual(B, Get(M, <<"abcxxf">>)),
            ?assertEqual(C, Get(M, <<"abczzf">>)),
            ?assertEqual(D, Get(O, <<"abcdef">>)),
            ?assertEqual(miss, Get(O, <<"abcxxf">>)),
            {ok, Claim, _, _, _, _} = erllama_cache_meta_srv:checkout(A, self()),
            ?assertEqual(skip, erllama_cache_meta_srv:invalidate(A)),
            ok = erllama_cache_meta_srv:checkin(Claim),
            ok = erllama_cache_meta_srv:invalidate(A),
            ?assertEqual(C, Get(M, <<"abcdef">>)),
            ForeignKey = crypto:hash(sha256, <<"unrelated">>),
            Incorrect = erllama_cache_radix:entry(M#{prompt_text => <<"abc">>}),
            ok = erllama_cache_meta_srv:insert_available(
                ForeignKey, ram, 100, <<>>, {ram}, undefined, Incorrect
            ),
            ?assertEqual(C, Get(M, <<"abcde">>)),
            ok = erllama_cache_meta_srv:invalidate(ForeignKey),
            ?assertEqual(C, Get(M, <<"abcde">>)),
            Legacy = insert_text_row(M, <<"abcdef">>),
            ?assertEqual(Legacy, Get(M, <<"abcdefgh">>)),
            ok = erllama_cache_meta_srv:invalidate(Legacy),
            ?assertEqual(C, Get(M, <<"abcdef">>)),
            {evicted, 3} = erllama_cache_meta_srv:gc(),
            ?assertEqual(miss, Get(M, <<"abcxxf">>)),
            ?assertEqual([{legacy, 0}], ets:tab2list(erllama_cache_radix))
        end)
    end).
