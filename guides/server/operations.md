# Operating the release

Use the CLI or HTTP probes to monitor the models shared by clients,
inspect active runs and diagnose failures.

## What runs, what waits, what failed

```bash
R=_build/prod/rel/erllama_server
$R/bin/erllama status
```

```text
release   erllama_server@127.0.0.1
versions  erllama_server <server-vsn>, erllama <library-vsn>, api 2
memory    36401 of 49152 MiB used (system)
models
  demo:latest  running  ctx 8192  2 of 4 sequences busy
runs      2 running: 2 generating
cache     0 hit(s), 4 miss(es), 1 save(s), 0 eviction(s); 29.4 MiB in RAM, 0.0 MiB on disk
failures  (none)
```

- `models`: each loaded model, how many of its sequences are busy, and
  how many requests wait for one (`N waiting for one`).
- `runs` counts requests loading a model, waiting for a sequence or generating.
- `cache`: hits, misses, saves and evictions since the release
  started, and the bytes each tier holds now.
- `failures`: the latest failures, each with what the release did next.

One job in detail:

```bash
$R/bin/erllama runs
$R/bin/erllama inspect run_d65f1d43c1caaef7
```

`inspect` shows the job ID, model, status, start time, next event
sequence and, for an active run, the current phase.

Over HTTP (with an API key when keys are configured):

| Path | Gives |
|---|---|
| `GET /status` | HTTP status API 3 with runtime counters and failures as JSON, plus tensor-parallel group health in `groups` |
| `GET /metrics` | Prometheus text: HTTP metrics, erllama's cache counters, `erllama_server_models_loaded`, `erllama_server_active_runs`, `erllama_server_waiting_runs`, `erllama_server_active_pulls`, `erllama_server_failures_total{kind}` |
| `GET /health`, `GET /ready` | the process is up; the engine and the model registry answer (no key needed) |

From Erlang, `erllama_server_api:status/0`, `inspect/1` and
`failures/1` return the same maps.

## What a failure affects

Each run, download and model has its own process. Check `failures` for
the affected job or model and the outcome.

| What fails | What it affects | What happens next | Test |
|---|---|---|---|
| a run process | that run | the release frees its slot and records the failure | `erllama_server_ops_SUITE:run_crash_stays_with_its_run` |
| a model process (crash, kill) | the runs on that model | they end with `{model_down, Reason}`; runs on other models go on; the next request loads the model again | `erllama_server_ops_SUITE:model_crash_stays_with_its_model` |
| a request the model's native code rejects | that request | `{error, badarg}`; the model keeps serving | `erllama_real_model_SUITE:bad_request_leaves_the_model_running` |
| a CLI or Erlang client | nothing | the run goes on; attach again to follow it | `erllama_server_rpc_SUITE:run_survives_client_disconnect` |
| an HTTP client that disconnects | its request | the run is cancelled (an HTTP response has no one to go to) | `erllama_server_http_SUITE:disconnect_cancels_the_run` |
| the release | all work in flight | clients can submit new requests once the release restarts | `erllama_server_demo_SUITE` |

Native code is the limit of this isolation. llama.cpp and the NIF run
inside the BEAM: a crash or abort there (a segfault, a failed GGML
assertion) ends the whole VM, with every model and run in it,
as a release crash does. Dirty schedulers keep long native calls off
the normal schedulers; they do not isolate crashes.

## Reattach, recover, restart

Use [attach](rpc.md#detach-reattach-cancel) to follow a live run or
replay a retained result. The event ring holds the latest
`run_buffer_events` events. A restart clears the ring and all run IDs.

The registry, downloaded models and [stored responses](http.md#openai-responses)
survive a restart. To continue from a stored response, submit a new request
with `previous_response_id`. Other clients must supply their own history.

## Limits

- Requests on one model share its hardware: more of them at once means
  each goes slower. A model serves `parallel` requests at once; the
  release refuses more runs than `max_active_runs` (HTTP 429).
- The failure log keeps the last 200 entries, in memory: a restart
  clears it.
