%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_tp_rank_tests).
-include_lib("eunit/include/eunit.hrl").

resets_preserve_wire_order_test() ->
    Parent = self(),
    Fwd = spawn_link(fun() ->
        erllama_tp_rank:forward(7, [Parent], monitor(process, Parent), 0)
    end),
    try
        Reset = {reset_context, make_ref(), Parent},
        Cmds = [{1, first}, {2, Reset}, {1, next}, {2, Reset}, {1, last}, {3, gap}],
        lists:foreach(fun({Native, Cmd}) -> Fwd ! {erllama_tp, Native, Cmd} end, Cmds),
        Wire = [
            receive
                {erllama_tp, 7, Seq, Cmd} -> Seq
            after 1000 -> timeout
            end
         || {_, Cmd} <- Cmds
        ],
        ?assertEqual([1, 2, 3, 4, 5, 7], Wire)
    after
        unlink(Fwd),
        exit(Fwd, shutdown)
    end.
