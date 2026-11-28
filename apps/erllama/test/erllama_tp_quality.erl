%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
%% See the LICENSE file at the project root.
%%
%% Test helper for erllama_tp_mtp_SUITE:quality_set, loaded onto a node of
%% the first host: the frozen held-out set (quality_set.json) as token
%% documents in a model's vocabulary (no weights loaded), each with the
%% target every row is scored against (-1: not scored).
%%
%%   chat           rendered through the model's chat template, thinking
%%                  off; only the assistant turns are scored
%%   code, multilingual, long
%%                  the text's tokens, scored after the workload's context
-module(erllama_tp_quality).

-export([docs/2]).

docs(Path, Json) ->
    #{<<"docs">> := Docs, <<"rules">> := Rules} = json:decode(Json),
    {ok, M} = erllama_nif:load_model(Path, #{vocab_only => true}),
    try
        {ok, T} = erllama_nif:chat_templates_init(M, undefined),
        [doc(M, T, maps:get(maps:get(<<"workload">>, D), Rules), D) || D <- Docs]
    after
        erllama_nif:free_model(M)
    end.

doc(M, T, Rule, #{<<"id">> := Id, <<"workload">> := W, <<"messages">> := Msgs}) ->
    {Toks, Scored, Skipped} = chat(M, T, Msgs),
    Max = maps:get(<<"max_tokens">>, Rule),
    finish(Id, W, lists:sublist(Toks, Max), lists:sublist(Scored, Max), Skipped);
doc(M, _T, Rule, #{<<"id">> := Id, <<"workload">> := W, <<"text">> := Text}) ->
    All = tokenize(M, Text, true, false),
    {Toks, Context} =
        case Rule of
            #{<<"scored">> := S, <<"context">> := C} -> {lists:sublist(All, C + S), C};
            #{<<"max_tokens">> := Max, <<"context">> := C} -> {lists:sublist(All, Max), C}
        end,
    Scored = [I >= Context || I <- lists:seq(0, length(Toks) - 1)],
    finish(Id, W, Toks, Scored, 0).

%% Row i predicts token i + 1: its target when that token is scored.
finish(Id, W, Toks, Scored, Skipped) ->
    Targets =
        [
            case S of
                true -> Next;
                false -> -1
            end
         || {Next, S} <- lists:zip(tl(Toks), tl(Scored))
        ] ++ [-1],
    #{
        id => Id,
        workload => W,
        tokens => Toks,
        targets => Targets,
        skipped_turns => Skipped,
        sha => binary:encode_hex(crypto:hash(sha256, term_to_binary(Toks)))
    }.

%% The whole conversation rendered once; each assistant turn located by
%% rendering the conversation up to it (which ends with the generation
%% prompt), then the text tokenized piece by piece so a token belongs to
%% one side of a turn boundary.
chat(M, T, Msgs) ->
    Full = render(T, Msgs),
    Spans = lists:filtermap(
        fun
            ({I, #{<<"role">> := <<"assistant">>, <<"content">> := C}}) ->
                turn(T, Full, lists:sublist(Msgs, I - 1), C);
            (_) ->
                false
        end,
        lists:enumerate(Msgs)
    ),
    NAsst = length([x || #{<<"role">> := <<"assistant">>} <- Msgs]),
    {Toks, Scored} = pieces(M, Full, Spans, 0, [], []),
    {Toks, Scored, NAsst - length(Spans)}.

turn(T, Full, Before, Content) ->
    Prefix = render(T, Before),
    Start = byte_size(Prefix),
    case binary:longest_common_prefix([Full, Prefix]) =:= Start of
        false ->
            false;
        true ->
            case binary:match(Full, Content, [{scope, {Start, byte_size(Full) - Start}}]) of
                {Pos, Len} when Pos - Start =< 64 -> {true, {Pos, Pos + Len}};
                _ -> false
            end
    end.

pieces(M, Full, [], At, Toks, Scored) ->
    {Ts, Ss} = piece(M, binary:part(Full, At, byte_size(Full) - At), false),
    {lists:append(lists:reverse([Ts | Toks])), lists:append(lists:reverse([Ss | Scored]))};
pieces(M, Full, [{A, B} | Rest], At, Toks, Scored) ->
    {T1, S1} = piece(M, binary:part(Full, At, A - At), false),
    {T2, S2} = piece(M, binary:part(Full, A, B - A), true),
    pieces(M, Full, Rest, B, [T2, T1 | Toks], [S2, S1 | Scored]).

piece(_M, <<>>, _Scored) ->
    {[], []};
piece(M, Text, Scored) ->
    Ts = tokenize(M, Text, false, true),
    {Ts, [Scored || _ <- Ts]}.

render(T, Msgs) ->
    Inputs = erllama_chat:inputs(
        [#{role => R, content => C} || #{<<"role">> := R, <<"content">> := C} <- Msgs], #{
            enable_thinking => false
        }
    ),
    {ok, _Params, #{prompt := P}} = erllama_nif:chat_templates_apply(T, Inputs),
    P.

tokenize(M, Text, AddSpecial, ParseSpecial) ->
    erllama_nif:tokenize(M, Text, #{add_special => AddSpecial, parse_special => ParseSpecial}).
