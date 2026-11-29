%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_tp_first_text).
-export([measure/1]).

%% The HTTP client and the serving BEAM run on the same host. The client
%% gives the first visible text deadline for each request in Unix time.
measure(Command) ->
    Session = trace:session_create(?MODULE, self(), []),
    try
        Funs = [
            {erllama, chat_apply, 3},
            {erllama_model_tp, apply_chat_template, 2},
            {erllama_model_tp, tokenize, 2},
            {erllama_model_tp, tokenize, 3},
            {erllama_model, lookup_or_resume, 4},
            {erllama_model_tp, step, 2},
            {erllama_model_tp, spec_step, 4},
            {erllama_model_tp, mtp_step_batch, 4}
        ],
        [
            begin
                {module, M} = code:ensure_loaded(M),
                1 = trace:function(Session, MFA, [{'_', [], [{return_trace}]}], [local])
            end
         || {M, _, _} = MFA <- Funs
        ],
        trace:process(Session, all, true, [call, timestamp]),
        Out = os:cmd(Command),
        trace:process(Session, all, false, [call]),
        Ref = trace:delivered(Session, all),
        receive
            {trace_delivered, all, Ref} -> ok
        after 10000 -> error(trace_timeout)
        end,
        Leg = json:decode(list_to_binary(lists:last(string:lexemes(Out, "\n")))),
        Start = maps:get(<<"start_unix">>, Leg),
        Requests = maps:get(<<"requests">>, Leg),
        true = lists:all(
            fun(R) ->
                maps:get(<<"status">>, R) =:= 200 andalso is_number(maps:get(<<"ttft">>, R))
            end,
            Requests
        ),
        Deadline = lists:max([maps:get(<<"start">>, R) + maps:get(<<"ttft">>, R) || R <- Requests]),
        {Spans, Widths} = spans(Start, Deadline, #{}, [], #{}),
        #{
            leg => Leg,
            spans => Spans,
            batch_widths => [
                #{rows => N, rounds => C}
             || {N, C} <- lists:sort(maps:to_list(Widths))
            ]
        }
    after
        trace:session_destroy(Session)
    end.

spans(Start, Deadline, Pending, Acc, Widths) ->
    receive
        {trace_ts, P, call, {M, F, Args}, Ts} ->
            Key = {P, M, F, length(Args)},
            Entry = {relative(Start, Ts), phase(F, Args)},
            spans(
                Start,
                Deadline,
                maps:update_with(Key, fun(L) -> [Entry | L] end, [Entry], Pending),
                Acc,
                Widths
            );
        {trace_ts, P, return_from, {M, F, A}, Result, Ts} ->
            Key = {P, M, F, A},
            [{Begin, Phase} | Rest] = maps:get(Key, Pending),
            End = relative(Start, Ts),
            Rows =
                case Begin =< Deadline andalso End >= 0 of
                    true ->
                        [#{phase => Phase, start_ms => Begin * 1000, end_ms => End * 1000} | Acc];
                    false ->
                        Acc
                end,
            spans(Start, Deadline, Pending#{Key := Rest}, Rows, record_width(F, Result, Widths))
    after 0 ->
        {lists:reverse(Acc), Widths}
    end.

record_width(mtp_step_batch, {ok, _, #{rows := N}}, Widths) ->
    maps:update_with(N, fun(C) -> C + 1 end, 1, Widths);
record_width(_, _, Widths) ->
    Widths.

relative(Start, {Mega, Sec, Micro}) -> Mega * 1000000 + Sec + Micro / 1000000 - Start.

phase(step, [_, Ops]) ->
    case lists:usort([step_phase(Op) || {_, Op} <- Ops]) of
        [Type] -> Type;
        _ -> mixed_step
    end;
phase(F, _) ->
    F.

step_phase({prefill, _, _}) -> sampled_prefill;
step_phase(Op) -> element(1, Op).
