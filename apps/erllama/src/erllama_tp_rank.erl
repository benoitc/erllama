%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
-module(erllama_tp_rank).
-moduledoc """
Experimental. One rank of a tensor-parallel group, as a process on the
rank's node: it owns the node's `erllama_tp` handle, so a serving node
or a coordinator elsewhere can drive the rank by pid (a NIF resource
cannot be used from another node).

You start one per host with `start/1`, which joins the group. On every
rank but 0 you load the model with `load/3`. You then load the model on
the serving node with `backend => erllama_model_tp`, passing rank 0's
pid as `tp_worker` and the others with their `describe/3` as
`tp_followers`. The tensor-parallel guide walks through it.

The process is not linked to whoever starts it: the rank lives until
`stop/1`, or until its node goes.

It has three roles. Every rank is a group member (the communicator and
its collectives). Rank 0 hosts the model's backend for the serving node
and samples. The other ranks follow rank 0's command stream (every
batch and KV change, in order and tagged with the group's generation).
Its other exports are test and tooling hooks, left out of these docs.
""".
-behaviour(gen_server).

-export([start/1, start_link/1, matvec/3, reduce/2, info/1, stop/1]).
-export([load/3, decode/2, stats/1, ref_load/3, ref_decode/2]).
-export([seq_op/2]).
-export([backend/3, follow_stats/1, describe/3, time_reduce/3, kill/1]).
-export([checkpoint_stats/1, fault/2]).
-export([init/1, handle_call/3, handle_cast/2, handle_info/2, terminate/2]).

-ifdef(TEST).
-export([forward/4]).
-endif.

-record(state, {
    handle :: erllama_tp:rank(),
    rank :: non_neg_integer(),
    world :: pos_integer(),
    model :: erllama_nif:model_ref() | undefined,
    loaded_identity :: tuple() | undefined,
    ctx :: erllama_nif:context_ref() | undefined,
    ref_model :: erllama_nif:model_ref() | undefined,
    ref_ctx :: erllama_nif:context_ref() | undefined,
    %% The group's generation: commands of another one are stale.
    gen = 0 :: non_neg_integer(),
    %% The last command applied from the serving rank, and the commands
    %% dropped before any GPU work (another generation, or applied
    %% already).
    seq = 0 :: non_neg_integer(),
    await_no_slot = false :: boolean(),
    stale = 0 :: non_neg_integer(),
    duplicates = 0 :: non_neg_integer(),
    %% On rank 0: the backend state hosted for erllama_model_tp, and the
    %% references (samplers) it handed out, by id.
    host :: term() | undefined,
    refs = #{} :: #{pos_integer() => reference()},
    next_ref = 1 :: pos_integer(),
    %% On rank 0: how long the last checkpoint and restore took (ms).
    ckpt = #{} :: #{atom() => number()},
    %% How long rank 0 waits for the other ranks' shares (ms).
    kv_timeout = 30000 :: timeout(),
    reset_timeout = 120000 :: timeout(),
    %% Tests only: drop this rank's share of the next checkpoint.
    drop_kv_pack = false :: boolean()
}).
-type state() :: #state{}.

-doc """
Start this node's rank and join the group. Returns `{ok, Pid}` once
every rank has joined, or `{error, Reason}` as `erllama_tp:open/5`
gives it. Options: `gpu` (default 0), `rank`, `world`, `join`,
`timeout` (ms, default 60000) and `generation` (the group's, default 0).
""".
-spec start(map()) -> {ok, pid()} | {error, term()}.
start(Opts) ->
    gen_server:start(?MODULE, Opts, []).

-doc false.
-spec start_link(map()) -> {ok, pid()} | {error, term()}.
start_link(Opts) ->
    gen_server:start_link(?MODULE, Opts, []).

-doc false.
-spec matvec(pid(), [[float()]], [float()]) -> {ok, [float()], [float()]} | {error, term()}.
matvec(Pid, W, X) -> gen_server:call(Pid, {matvec, W, X}, infinity).

-doc false.
-spec reduce(pid(), [float()] | binary()) -> {ok, [float()] | binary()} | {error, term()}.
reduce(Pid, Values) -> gen_server:call(Pid, {reduce, Values}, infinity).

-doc "The rank, its OS process and its GPU's memory as the backend reports it.".
-spec info(pid()) -> map().
info(Pid) -> gen_server:call(Pid, info, infinity).

-doc "Stop the rank. A model loaded on it is freed.".
-spec stop(pid()) -> ok.
stop(Pid) -> gen_server:stop(Pid).

-doc """
Load `Path` split over the group and create its context. Every rank but
0 makes this call with the same file and `{ModelOpts, ContextOpts}`.
The two maps configure model loading and context creation respectively.
Rank 0 loads the file when the serving node loads the model.
""".
-spec load(pid(), string(), {map(), map()}) -> ok | {error, term()}.
load(Pid, Path, Opts) -> gen_server:call(Pid, {load, Path, Opts}, infinity).

%% Decode `Tokens' after what the context holds; the last token's
%% logits, summed over the group (every rank makes the same call).
-doc false.
-spec decode(pid(), [non_neg_integer()]) -> {ok, binary()} | {error, term()}.
decode(Pid, Tokens) -> gen_server:call(Pid, {decode, Tokens}, infinity).

%% An operation on the split context's sequences (every rank makes the
%% same call): `{decode, Seq, Tokens, AllRows}' (logits summed over the
%% group), `{cp, Src, Dst}', `{drop, Seq}', `{trim, Seq, Keep}' (keep
%% the first Keep positions), `{pos_max, Seq}', `{diag, arm | read |
%% perf | nextn1 | nextn0}' (erllama_nif:ctx_diag/2), `{nll, Seq,
%% Tokens, Targets}' (erllama_nif:tp_nll/4), `{profile, Bool}'
%% (erllama_nif:tp_profile/2; stats/1 reports the sums). Two need no
%% context, so they also apply on the serving rank: `{logits, in_place |
%% staged}' (erllama_nif:tp_logits/2) and `{timings, Clear}'
%% (erllama_nif:tp_timings/2, this rank's own). Returns `{Ms, Result}'.
-doc false.
-spec seq_op(pid(), tuple()) -> {number(), term()}.
seq_op(Pid, Op) -> gen_server:call(Pid, {seq_op, Op}, infinity).

%% What the placeholders reserve and the reductions made so far.
-doc false.
-spec stats(pid()) -> {ok, map()}.
stats(Pid) -> gen_server:call(Pid, stats, infinity).

%% A single-device copy of `Path' on this rank's GPU, for comparisons.
-doc false.
-spec ref_load(pid(), string(), {map(), map()}) -> ok | {error, term()}.
ref_load(Pid, Path, Opts) -> gen_server:call(Pid, {ref_load, Path, Opts}, infinity).

-doc false.
-spec ref_decode(pid(), [non_neg_integer()]) -> {ok, binary()} | {error, term()}.
ref_decode(Pid, Tokens) -> gen_server:call(Pid, {ref_decode, Tokens}, infinity).

%% Run backend callback `Fn' on the hosted state (references in `Args'
%% and in the result travel as `{erllama_tp_ref, Pid, Id}').
-doc false.
-spec backend(pid(), atom(), [term()]) -> term().
backend(Pid, Fn, Args) ->
    gen_server:call(Pid, {hosting, {backend, Fn, Args}}, infinity).

-doc "On rank 0: how long the last checkpoint and restore took, in ms.".
-spec checkpoint_stats(pid()) -> #{atom() => number()}.
checkpoint_stats(Pid) -> gen_server:call(Pid, {hosting, checkpoint_stats}, infinity).

%% Tests only: `drop_kv_pack' makes this rank send no share for the next
%% checkpoint, as if the save were interrupted after the other shares.
-doc false.
-spec fault(pid(), drop_kv_pack) -> ok.
fault(Pid, drop_kv_pack) -> gen_server:call(Pid, {hosting, {fault, drop_kv_pack}}, infinity).

-doc "On a following rank: how many of rank 0's commands it applied, and how many it dropped as stale or duplicate.".
-spec follow_stats(pid()) -> #{atom() => non_neg_integer()}.
follow_stats(Pid) -> gen_server:call(Pid, follow_stats, infinity).

%% End the rank's OS process at once, even if a native call holds it:
%% the way out of a collective that lost a peer.
-doc false.
-spec kill(pid() | node()) -> ok.
kill(Pid) when is_pid(Pid) -> kill(node(Pid));
kill(Node) when is_atom(Node) ->
    _ = erpc:cast(Node, fun() -> os:cmd("kill -9 " ++ os:getpid()) end),
    ok.

%% `K' reductions of `N' values in a row, timed in this rank's process:
%% the mean in microseconds (every rank makes the same call).
-doc false.
-spec time_reduce(pid(), pos_integer(), pos_integer()) -> float().
time_reduce(Pid, N, K) -> gen_server:call(Pid, {time_reduce, N, K}, infinity).

-doc """
What every rank must agree on before serving: the file (its size and
the hash of its first MiB), the options, the world size and the engine
build. Pass it with each follower's pid in `tp_followers`; a rank that
differs is refused with `{error, {incompatible_ranks, _}}`.
""".
-spec describe(string(), {map(), map()}, pos_integer()) -> map().
describe(Path, {MOpts, COpts}, World) ->
    Head =
        case file:open(Path, [read, binary, raw]) of
            {ok, F} ->
                try file:read(F, 1048576) of
                    {ok, Bin} -> crypto:hash(sha256, Bin);
                    eof -> {error, empty_model};
                    {error, _} = Error -> Error
                after
                    ok = file:close(F)
                end;
            {error, _} = E ->
                E
        end,
    #{
        bytes => filelib:file_size(Path),
        head => Head,
        model_opts => MOpts,
        context_opts => COpts,
        world => World,
        logits_protocol => 2,
        command_protocol => 2,
        kv_format => erllama_nif:kv_format()
    }.

-doc false.
-spec init(map()) -> {ok, state()} | {stop, term()}.
init(#{rank := Rank, world := World, join := Join} = Opts) ->
    Gpu = maps:get(gpu, Opts, 0),
    case erllama_tp:open(Gpu, Rank, World, Join, maps:get(timeout, Opts, 60000)) of
        {ok, H} ->
            {ok, #state{
                handle = H, rank = Rank, world = World, gen = maps:get(generation, Opts, 0)
            }};
        {error, Why} ->
            {stop, Why}
    end.

-doc false.
handle_call({matvec, W, X}, _From, #state{handle = H} = S) ->
    {reply, erllama_tp:matvec(H, W, X), S};
handle_call({reduce, V}, _From, #state{handle = H} = S) ->
    {reply, erllama_tp:reduce(H, V), S};
handle_call({load, Path, Opts}, _From, S) ->
    load_share(Path, Opts, S);
handle_call({decode, Tokens}, _From, #state{ctx = C} = S) when C =/= undefined ->
    {reply, erllama_nif:tp_decode(C, Tokens), S};
handle_call({seq_op, Op}, _From, S) ->
    rank_seq_op(Op, S);
handle_call({hosting, Req}, _From, S) ->
    hosting(Req, S);
handle_call(follow_stats, _From, #state{seq = Seq, stale = St, duplicates = D} = S) ->
    {reply, #{applied => Seq, stale => St, duplicates => D}, S};
handle_call({time_reduce, N, K}, _From, #state{handle = H} = S) ->
    Vals = <<<<1.0:32/float-native>> || _ <- lists:seq(1, N)>>,
    {ok, _} = erllama_tp:reduce(H, Vals),
    T0 = erlang:monotonic_time(microsecond),
    _ = [{ok, _} = erllama_tp:reduce(H, Vals) || _ <- lists:seq(1, K)],
    {reply, (erlang:monotonic_time(microsecond) - T0) / K, S};
handle_call(stats, _From, #state{handle = H} = S) ->
    {reply, erllama_nif:tp_stats(H), S};
handle_call({ref_load, Path, {MOpts, COpts}}, _From, S) ->
    reply_loaded(load_with(Path, MOpts, COpts), ref, S);
handle_call({ref_decode, Tokens}, _From, #state{ref_ctx = C} = S) when C =/= undefined ->
    {reply, erllama_nif:tp_decode(C, Tokens), S};
handle_call(info, _From, #state{rank = R, world = W} = S) ->
    {reply, #{rank => R, world => W, os_pid => os:getpid(), node => node(), devices => gpus()}, S};
handle_call(_Req, _From, S) ->
    {reply, {error, not_loaded}, S}.

-doc false.
handle_cast(_Msg, S) ->
    {noreply, S}.

%% A command from the serving rank, decided before any GPU work: one of
%% another generation is stale and one applied already is a duplicate
%% (both dropped and counted); the next one is applied; a gap means
%% this rank no longer has the serving rank's KV state, so it stops.
-doc false.
handle_info({erllama_tp, Gen, _Seq, _Cmd}, #state{gen = G, stale = N} = S) when Gen =/= G ->
    {noreply, S#state{stale = N + 1}};
handle_info({erllama_tp, _Gen, Seq, _Cmd}, #state{seq = Last, duplicates = N} = S) when
    Seq =< Last
->
    {noreply, S#state{duplicates = N + 1}};
handle_info({erllama_tp, _Gen, Seq, Cmd}, #state{ctx = C, seq = Last} = S) when
    C =/= undefined, Seq =:= Last + 1
->
    follow(Cmd, S#state{seq = Seq});
handle_info({erllama_tp, _Gen, Seq, _Cmd}, #state{seq = Last} = S) ->
    {stop, {out_of_order, Last, Seq}, S};
handle_info(_Msg, S) ->
    {noreply, S}.

follow(decode_no_slot, #state{await_no_slot = true} = S) ->
    {noreply, S#state{await_no_slot = false}};
follow(Cmd, #state{seq = Seq, await_no_slot = Pending} = S) when
    Pending; Cmd =:= decode_no_slot
->
    {stop, {follow_failed, Seq, inconsistent_decode_result}, S};
follow({reset_context, Tag, To}, #state{rank = R, loaded_identity = {_, _, COpts}} = S) ->
    Reset =
        maybe
            ok ?= erllama_nif:free_context(S#state.ctx),
            erllama_nif:new_context(S#state.model, split_context_opts(COpts))
        end,
    case Reset of
        {ok, C} ->
            To ! {erllama_tp_kv, Tag, R, ok},
            {noreply, S#state{ctx = C}};
        {error, Why} = Error ->
            To ! {erllama_tp_kv, Tag, R, Error},
            {stop, {reset_failed, Why}, S#state{ctx = undefined}}
    end;
follow(Cmd, S) when element(1, Cmd) =:= kv_pack; element(1, Cmd) =:= kv_unpack ->
    {noreply, follow_kv(Cmd, S)};
follow(Cmd, #state{ctx = C, seq = Seq} = S) ->
    case erllama_nif:tp_follow(C, Cmd) of
        ok -> {noreply, S};
        {error, no_kv_slot} -> {noreply, S#state{await_no_slot = true}};
        {error, Why} -> {stop, {follow_failed, Seq, Why}, S}
    end.

%% The serving rank's sink: every command to every other rank, in order,
%% tagged with the group's generation.
forward(Gen, Followers, OwnerRef, Base) ->
    receive
        {'DOWN', OwnerRef, process, _, _} ->
            ok;
        {erllama_tp, Seq, Cmd} ->
            Serial = Base + Seq,
            M = {erllama_tp, Gen, Serial, Cmd},
            _ = [F ! M || F <- Followers],
            %% Each new native context starts at one. Keep the wire sequence
            %% monotonic so a late duplicate stays a duplicate after reset.
            Next =
                case Cmd of
                    {reset_context, _, _} -> Serial;
                    _ -> Base
                end,
            forward(Gen, Followers, OwnerRef, Next)
    after 3600000 ->
        forward(Gen, Followers, OwnerRef, Base)
    end.

-doc false.
terminate(_Reason, #state{handle = H, host = B} = S) ->
    _ = B =/= undefined andalso erllama_model_llama:terminate(B),
    _ = [erllama_nif:free_context(C) || C <- [S#state.ctx, S#state.ref_ctx], C =/= undefined],
    _ = [erllama_nif:free_model(M) || M <- [S#state.model, S#state.ref_model], M =/= undefined],
    erllama_tp:close(H).

load_share(Path, {MOpts, COpts}, #state{handle = H} = S) ->
    Identity = {unicode:characters_to_binary(Path), MOpts, COpts},
    Loaded = load_with(Path, MOpts#{tp_rank => H}, split_context_opts(COpts)),
    reply_loaded(Loaded, {split, Identity}, S).

reply_loaded({ok, M, C}, {split, Identity}, S) ->
    {reply, ok, S#state{model = M, ctx = C, loaded_identity = Identity}};
reply_loaded({ok, M, C}, ref, S) ->
    {reply, ok, S#state{ref_model = M, ref_ctx = C}};
reply_loaded({error, _} = E, _, S) ->
    {reply, E, S}.

%% A split model keeps no recurrent-state snapshots unless the caller
%% asks: llama.cpp's split backend cannot split the snapshot's view of a
%% hybrid model's recurrent cache (GLM-5.3-Flash: every rank aborts at
%% its first decode). Without snapshots a hybrid model cannot drop its
%% last token: a cache hit on the whole prompt is served cold (a hit on
%% a prefix, followed by new tokens, still restores), and a rejected
%% draft cannot be rolled back. Dense models ignore the option. Every
%% rank applies the same default.
split_context_opts(COpts) ->
    maps:merge(#{n_rs_seq => 0}, COpts).

%% Every follower must hold the same model as this rank; then this
%% rank's context sends to a forwarder that keeps them in step.
host_model(Config, Followers, #state{handle = H, world = W, gen = Gen} = S) ->
    #{model_path := Path} = Config,
    MOpts = maps:get(model_opts, Config, #{}),
    COpts = maps:get(context_opts, Config, #{}),
    Mine = describe(Path, {MOpts, COpts}, W),
    Identity = {unicode:characters_to_binary(Path), MOpts, COpts},
    case [F || {F, Desc} <- Followers, Desc =/= Mine] of
        [] when S#state.model =/= undefined, S#state.loaded_identity =/= Identity ->
            {error, {incompatible_ranks, [0]}};
        [] ->
            Pids = [F || {F, _} <- Followers],
            Owner = self(),
            Fwd = spawn_link(fun() -> forward(Gen, Pids, monitor(process, Owner), 0) end),
            HostConfig = Config#{
                model_opts => MOpts#{tp_rank => H},
                context_opts => (split_context_opts(COpts))#{tp_sink => Fwd}
            },
            case open_host(HostConfig, S) of
                {ok, _} = Ok ->
                    Ok;
                Error ->
                    unlink(Fwd),
                    exit(Fwd, shutdown),
                    Error
            end;
        Bad ->
            {error, {incompatible_ranks, Bad}}
    end.

open_host(Config, #state{model = undefined}) ->
    erllama_model_llama:init(Config);
open_host(Config, #state{model = Model, ctx = Ctx}) ->
    ok = erllama_nif:free_context(Ctx),
    case erllama_model_llama:init_loaded(Model, Config) of
        {ok, _} = Ok -> Ok;
        {error, Reason} -> {consumed, Reason}
    end.

%% Rank 0 hosting erllama_model_tp's backend.
hosting({host, Config0, Followers}, #state{host = undefined} = S) ->
    start_host(Config0, Followers, S);
hosting({kv_pack, _} = Req, S) ->
    checkpointing(Req, S);
hosting({kv_unpack, _, _} = Req, S) ->
    checkpointing(Req, S);
hosting(checkpoint_stats, #state{ckpt = C} = S) ->
    {reply, C, S};
hosting({mtp, Op}, #state{refs = Refs} = S) ->
    {reply, drafters(Op, maps:values(Refs)), S};
hosting({fault, drop_kv_pack}, S) ->
    {reply, ok, S#state{drop_kv_pack = true}};
hosting({backend, reset_context, []}, #state{host = B} = S) when B =/= undefined ->
    reset_group(S);
hosting({backend, Fn, Args}, #state{host = B} = S) when B =/= undefined ->
    {Args1, S1} = to_local(Args, S),
    hosted(apply(erllama_model_llama, Fn, [B | Args1]), Fn, S1);
hosting({free_ref, Id}, #state{refs = Refs} = S) ->
    case maps:take(Id, Refs) of
        {Ref, Rest} -> {reply, release(Ref), S#state{refs = Rest}};
        error -> {reply, {error, released}, S}
    end;
hosting(_Req, S) ->
    {reply, {error, not_loaded}, S}.

start_host(Config0, Followers, S) ->
    Config = maps:without([tp_kv_timeout, tp_call_timeout], Config0),
    case host_model(Config, Followers, S) of
        {ok, B} ->
            {reply, ok, S#state{
                model = undefined,
                ctx = undefined,
                host = B,
                kv_timeout = maps:get(tp_kv_timeout, Config0, 30000),
                reset_timeout = maps:get(tp_call_timeout, Config0, 120000)
            }};
        {consumed, Why} ->
            {stop, {host_failed, Why}, {error, Why}, S#state{model = undefined, ctx = undefined}};
        {error, _} = E ->
            {reply, E, S}
    end.

%% -----------------------------------------------------------------------------
%% Checkpoints
%%
%% Rank 0 puts the command in the stream the other ranks follow, after
%% every batch it decoded, then packs (or restores) its own share; each
%% other rank does the same with its share when it reaches the command,
%% and answers rank 0. The shares are framed into one binary
%% (erllama_tp_checkpoint), checked before any rank restores them.

checkpointing({kv_pack, SeqId}, #state{host = B, world = W, kv_timeout = T} = S) when
    B =/= undefined
->
    {Ms, R} = timed(fun() ->
        erllama_tp_checkpoint:pack(erllama_model_llama:get_context_ref(B), SeqId, W, T)
    end),
    {reply, R, S#state{ckpt = erllama_tp_checkpoint:record(pack, Ms, R, S#state.ckpt)}};
checkpointing({kv_unpack, Bin, SeqId}, #state{host = B, world = W, kv_timeout = T} = S) when
    B =/= undefined
->
    {Ms, R} = timed(fun() ->
        erllama_tp_checkpoint:restore(erllama_model_llama:get_context_ref(B), Bin, SeqId, W, T)
    end),
    {reply, R, S#state{ckpt = erllama_tp_checkpoint:record(unpack, Ms, R, S#state.ckpt)}};
checkpointing(_Req, S) ->
    {reply, {error, not_loaded}, S}.

reset_group(#state{host = B, world = W, reset_timeout = T} = S) ->
    Tag = make_ref(),
    Ctx = erllama_model_llama:get_context_ref(B),
    case erllama_nif:tp_send(Ctx, {reset_context, Tag, self()}) of
        ok ->
            case erllama_model_llama:reset_context(B) of
                {ok, NewB} ->
                    R =
                        case erllama_tp_checkpoint:gather(Tag, lists:seq(1, W - 1), T) of
                            {ok, Acks} -> erllama_tp_checkpoint:first_error(Acks);
                            {missing, Missing} -> {error, {incomplete_reset, Missing}}
                        end,
                    finish_reset(R, S#state{host = NewB});
                {error, _} = E ->
                    finish_reset(E, S)
            end;
        {error, _} = E ->
            finish_reset(E, S)
    end.

finish_reset(ok, S) -> {reply, ok, S};
finish_reset({error, Why} = Error, S) -> {stop, {reset_failed, Why}, Error, S}.

%% A follower's share of a checkpoint or restore, answered to rank 0.
follow_kv({kv_pack, _SeqId, _Tag, _To}, #state{drop_kv_pack = true} = S) ->
    S#state{drop_kv_pack = false};
follow_kv(Cmd, #state{ctx = C, rank = R} = S) ->
    ok = erllama_tp_checkpoint:answer(Cmd, C, R),
    S.

rank_seq_op({logits, Mode}, #state{handle = H} = S) ->
    {reply, timed(fun() -> erllama_nif:tp_logits(H, Mode) end), S};
rank_seq_op({timings, Clear}, #state{handle = H} = S) ->
    {reply, timed(fun() -> erllama_nif:tp_timings(H, Clear) end), S};
rank_seq_op(Op, #state{ctx = C, handle = H} = S) when C =/= undefined ->
    {reply, timed(fun() -> seq_op_ctx(C, H, Op) end), S};
rank_seq_op(_Op, S) ->
    {reply, {error, not_loaded}, S}.

seq_op_ctx(_C, H, {profile, On}) -> erllama_nif:tp_profile(H, On);
seq_op_ctx(C, _H, {decode, Seq, Tokens, All}) -> erllama_nif:tp_decode_seq(C, Seq, Tokens, All);
seq_op_ctx(C, _H, {nll, Seq, Tokens, Targets}) -> erllama_nif:tp_nll(C, Seq, Tokens, Targets);
seq_op_ctx(C, _H, {cp, Src, Dst}) -> erllama_nif:kv_seq_cp(C, Src, Dst);
seq_op_ctx(C, _H, {drop, Seq}) -> erllama_nif:kv_seq_rm(C, Seq, 0, -1);
seq_op_ctx(C, _H, {trim, Seq, Keep}) -> erllama_nif:kv_seq_rm(C, Seq, Keep, -1);
seq_op_ctx(C, _H, {pos_max, Seq}) -> erllama_nif:kv_seq_pos_max(C, Seq);
seq_op_ctx(C, _H, {diag, Op}) -> erllama_nif:ctx_diag(C, Op).

timed(Fun) ->
    {Us, R} = timer:tc(Fun),
    {Us / 1000, R}.

%% A backend callback's result: the callbacks that return a new state
%% keep it here and answer `ok'; references go out as handles.
hosted({ok, B}, Fn, S) when
    Fn =:= set_grammar; Fn =:= configure_sampler; Fn =:= clear_sampler
->
    {reply, ok, S#state{host = B}};
hosted(Result, _Fn, S) ->
    {Out, S1} = to_remote(Result, S),
    {reply, Out, S1}.

to_remote(R, #state{refs = Refs, next_ref = N} = S) when is_reference(R) ->
    {{erllama_tp_ref, self(), N}, S#state{refs = Refs#{N => R}, next_ref = N + 1}};
to_remote(L, S) when is_list(L) ->
    lists:mapfoldl(fun to_remote/2, S, L);
to_remote(T, S) when is_tuple(T) ->
    {L, S1} = to_remote(tuple_to_list(T), S),
    {list_to_tuple(L), S1};
to_remote(X, S) ->
    {X, S}.

%% Of the MTP drafters rank 0 hosts (the handles are samplers and
%% drafters), one answer each: their counters (`stats') or their round
%% trace (erllama_nif:mtp_trace/2).
drafters(Op, Refs) ->
    lists:filtermap(
        fun(R) ->
            try
                {true,
                    case Op of
                        stats -> erllama_nif:mtp_stats(R);
                        _ -> erllama_nif:mtp_trace(R, Op)
                    end}
            catch
                error:badarg -> false
            end
        end,
        Refs
    ).

release(R) ->
    try
        erllama_model_llama:sampler_free(R)
    catch
        error:badarg -> erllama_nif:mtp_free(R)
    end.

to_local({erllama_tp_ref, Pid, Id}, #state{refs = Refs} = S) when Pid =:= self() ->
    {maps:get(Id, Refs, released), S};
to_local(L, S) when is_list(L) ->
    lists:mapfoldl(fun to_local/2, S, L);
to_local(T, S) when is_tuple(T) ->
    {L, S1} = to_local(tuple_to_list(T), S),
    {list_to_tuple(L), S1};
to_local(X, S) ->
    {X, S}.

gpus() ->
    case erllama:list_devices() of
        {ok, Ds} -> [maps:with([name, free_b, total_b], D) || #{type := T} = D <- Ds, T =/= cpu];
        _ -> []
    end.

load_with(Path, MOpts, COpts) ->
    case erllama_nif:load_model(Path, MOpts) of
        {ok, M} -> load_with_ctx(M, COpts);
        {ok, M, _Fit} -> load_with_ctx(M, COpts);
        {error, _} = E -> E
    end.

%% The context options erllama_model_llama derives from the model's
%% family (rank 0 opens its context through it), so every rank holds the
%% same kind of state.
load_with_ctx(M, COpts0) ->
    COpts = erllama_model_llama:family_context_opts(COpts0, M),
    case erllama_nif:new_context(M, COpts) of
        {ok, C} ->
            {ok, M, C};
        {error, _} = E ->
            _ = erllama_nif:free_model(M),
            E
    end.
