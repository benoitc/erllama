# Server design

This page records why erllama_server is shaped the way it is: the
decisions a change to the release must keep, or revisit on purpose.
You need it before you change the supervision tree, the service API,
how jobs reach the library or what the release writes
to disk. For an overview, see the
[server README](https://github.com/benoitc/erllama/blob/main/apps/erllama_server/README.md).
To run the release, follow the [installation guide](../guides/server/install.md)
and the [walkthrough](../guides/server/demo.md).

## One facade: `erllama_server_api`

Every front end goes through one versioned module. The CLI and other
Erlang nodes call it over distribution; the HTTP adapters call it in
process for model access, runs, embeddings and token counts.

- A client calls `hello/1` first with the API version it speaks; any
  other version is refused with `{error, {incompatible_api, _}}`.
- Every function answers `ok`, `{ok, Value}` or `{error, Reason}`
  for valid argument types. A remote caller can distinguish a refusal
  from a crash.
- New behaviour gets an API function first; a front end never reaches
  past it into the job processes.

## Supervision: `rest_for_one`, in dependency order

```
erllama_server_sup              rest_for_one
├── erllama_server_failures     the failure log (every child records into it)
├── erllama_server_registry     the model registry
├── erllama_server_models       loaded models and their holders
├── erllama_server_runs         the job table and the run slots
├── erllama_server_responses    stored responses
├── erllama_server_run_sup      runs (temporary)
├── erllama_server_pull_sup     downloads (temporary)
└── erllama_server_http         the HTTP listener
```

- Each child depends only on those before it. When one restarts,
  everything after it restarts too, so no table keeps pointing at a
  stale pid.
- The HTTP listener comes last: it takes requests only once everything
  it calls is up.
- Jobs are temporary: a crashed run or download is reported to
  its subscribers by its exit, not restarted.

## A run is its stream's receiver

`erllama_server_run` owns the `erllama:stream/3` ref and is the
process the stream sends to. erllama watches every stream's receiver
and cancels the request when it exits, however it exits (shutdown,
crash, kill), so a dead run never leaves its model generating. (The
first version trapped exits and cancelled in `terminate/2`, because
erllama did not watch the receiver then; a brutal kill leaked until the
token limit. The library fix made that unnecessary.)

## Admission by the work

- A generation is a run and takes one of the `max_active_runs` slots.
- An embedding is not a run, but it occupies the engine: it holds a
  slot from `erllama_server_runs` for as long as it runs
  (`erllama_server_inference`) and is refused with `too_many_runs`
  (HTTP 429) when they are full. The runs server monitors the holder,
  so a crashed holder frees its slot.
- Token counts and model lookups take no slot: they stay available
  when the release is full. A token count that needs its model loaded
  goes through the same load path as a run.

## The CLI never loads erllama

The `erllama` escript is built by `scripts/build_cli.escript` from
erllama_server's own modules, and `erllama_server_client` calls the
release only through `erpc`. The client node never loads `erllama`, its
NIF or a cache module: `erllama_server_cli_tests` checks it in a
fresh node, and `erllama_server_rpc_SUITE` (`leaked/1`) after every
case.

## Stateless runs and stored responses

Each run takes a raw prompt or a complete list of messages. It returns
text and parsed tool calls to the caller, which decides whether and how
to execute them. The run process holds the result and a bounded ring of
events for reattachment until `run_retention_ms` expires.

Only the OpenAI Responses adapter handles `previous_response_id`. For
a stored response it writes the public response object, the input
messages including prior history, the assistant reply and the optional
finish key to `<data_dir>/responses/<id>.json`. The file is synced
before the snapshot becomes visible in ETS. Cache keys are base64 in
JSON and binaries in memory. An absent key is JSON `null`.

A continuation prepends the saved messages and supplies the key as
`parent_key` when available. Two requests can branch from the same
snapshot. Deleting the parent leaves both children intact. A cancelled
response retains its partial output for retrieval and uses the previous
completed history and key for continuation. If the HTTP client leaves,
a separate process waits for the terminal result and saves it.
