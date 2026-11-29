%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_early_stream_check).
-export([cancel/3]).

cancel(Model, Opts, Early) ->
    Pid = erllama_registry:whereis_name(Model),
    Owner = self(),
    Tag = make_ref(),
    Hook = fun
        (armed, {in, {cast, tick}, running}, _) ->
            Owner ! {Tag, prefill},
            receive
                {Tag, resume} -> done
            after 10000 -> error(prefill_timeout)
            end;
        (State, _, _) ->
            State
    end,
    %% Queue the cancel before the first token can be ingested.
    ok = sys:install(Pid, {Hook, armed}),
    try
        {ok, Ref} = erllama:stream(Model, [42], Opts#{response_tokens => 8}),
        receive
            {Tag, prefill} -> ok
        after 10000 -> error(no_prefill)
        end,
        try
            ok = erllama:cancel(Ref)
        after
            Pid ! {Tag, resume}
        end,
        {ok, #{
            finish_reason := cancelled,
            generated := Generated,
            committed_tokens := 1,
            finish_key := undefined
        }} = erllama:collect(Ref, 60000),
        Count =
            case Early of
                true -> 1;
                false -> 0
            end,
        Count = length(Generated)
    after
        sys:remove(Pid, Hook)
    end,
    {ok, Next} = erllama:stream(Model, [42], Opts#{response_tokens => 1}),
    {ok, #{generated := [_], committed_tokens := 2}} = erllama:collect(Next, 60000),
    ok.
