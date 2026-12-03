%% Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
-module(erllama_tp_hosts_tests).

-include_lib("eunit/include/eunit.hrl").

peer_shutdown_waits_for_last_rank_test() ->
    {Lead, LeadRef} = spawn_monitor(fun() -> ok end),
    receive
        {'DOWN', LeadRef, process, Lead, normal} -> ok
    end,
    Follower = spawn_link(fun() ->
        receive
            cleanup_done -> ok
        end
    end),
    {Waiter, Ref} = spawn_monitor(fun() -> erllama_tp_hosts:await_ranks([Lead, Follower]) end),
    try
        await_monitor(Waiter, Follower, 100),
        Follower ! cleanup_done,
        receive
            {'DOWN', Ref, process, Waiter, Why} -> ?assertEqual(normal, Why)
        after 1000 -> error(shutdown_did_not_finish)
        end
    after
        Follower ! cleanup_done
    end.

await_monitor(_, _, 0) ->
    error(follower_was_not_awaited);
await_monitor(Waiter, Follower, Retries) ->
    case process_info(Waiter, monitors) of
        {monitors, Monitors} ->
            case lists:member({process, Follower}, Monitors) of
                true ->
                    ok;
                false ->
                    timer:sleep(2),
                    await_monitor(Waiter, Follower, Retries - 1)
            end;
        undefined ->
            error(peer_shutdown_started_early)
    end.
