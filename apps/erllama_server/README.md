# erllama_server

erllama_server is an inference daemon. One release manages models and
tensor-parallel rank groups for the `erllama` CLI, HTTP clients and
other Erlang nodes. To call a model directly from an OTP application,
use the [erllama library](https://hexdocs.pm/erllama/readme.html).

## What you get

- **Several clients share one loaded model.** A model serves `parallel`
  requests at once, batched into each decode step (default 4). Past the
  release's limits, work is refused (HTTP 429) instead of queued
  without end. See [Managing models](../../guides/server/models.md).
- **Follow a run from another terminal.** A CLI run continues when its
  terminal closes. Use its ID to replay buffered events and follow live
  output. See [A walkthrough](../../guides/server/demo.md).
- **Check capacity and failures.** `erllama status` shows which models
  are busy, how many requests are waiting and what failed.
  See [Operating the release](../../guides/server/operations.md).
- **Reuse exact prefixes.** The KV cache can restore shared prompts
  and earlier turns when clients supply matching history.
- **The engine stays a library.** The same erllama runs inside your OTP
  application; the release is the service around it.

A native crash in llama.cpp or the NIF ends the VM. Restarting restores
the model registry and stored OpenAI responses. Runs and their event
buffers live only for the lifetime of the release.

## Build and run the release

From the repository root:

```bash
rebar3 release
_build/default/rel/erllama_server/bin/erllama_server daemon
_build/default/rel/erllama_server/bin/erllama_server ping
_build/default/rel/erllama_server/bin/erllama_server stop
```

The node is named `erllama_server@127.0.0.1` and Erlang distribution
listens on the loopback interface only. The cookie is not stored in
the release: the node and the control commands (`ping`, `stop`) use
`~/.erlang.cookie` of the user that runs them. `RELX_COOKIE` only
changes the cookie the control commands use, not the node's own.

For a self-contained release that carries its own Erlang runtime, use
`rebar3 as prod release` (output in `_build/prod/rel/erllama_server`).

## Talk to the release with the CLI

`bin/erllama` is the command-line client shipped beside the release.
It runs on the release's own runtime when the release carries one, and
connects to the running node from a temporary hidden node. It never
starts the inference application or loads the NIF itself.

```bash
R=_build/prod/rel/erllama_server
$R/bin/erllama status
$R/bin/erllama pull hf://ggml-org/models/tinyllamas/stories260K.gguf
$R/bin/erllama load ~/Models/tinyllama-1.1b-chat.gguf --name tiny --n-ctx 2048
$R/bin/erllama run tiny "Say hello in one short sentence."
RUN=$($R/bin/erllama run tiny --max-tokens 400 --detach "Count to a hundred.")
$R/bin/erllama attach "$RUN"
$R/bin/erllama cancel "$RUN"
$R/bin/erllama help
```

Runs belong to the release: they keep going when the CLI exits, and
you can attach to them again by id. `erllama status` shows what runs,
waits and failed, and `erllama inspect JOB` one run or download in
detail. See
[Driving the release from the CLI](../../guides/server/rpc.md) for
reattachment, the node and cookie setup, TLS for remote
administration, and what each error means, and
[Managing models](../../guides/server/models.md) for downloads, the
registry, keep-alive and memory pressure.

## Serve the HTTP APIs

The release listens on `127.0.0.1:8080` and answers OpenAI
(`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/v1/models`, `/v1/responses`), Anthropic (`/v1/messages`) and Ollama
(`/api/...`) requests, plus `/health`, `/ready`, `/metrics` and
`/status`. See
[The HTTP APIs](../../guides/server/http.md) for every supported field,
API keys and limits.

Clients supply the message history and execute any tool calls returned
by the model. For a server-managed continuation, send
`previous_response_id` to `/v1/responses`. Each stored response has
its own immutable history and optional KV cache key.

## Configuration

The `erllama_server` application environment (`config/sys.config` in
the release). A bad value stops the release from starting. To use more than
one GPU process, follow [Start a serving node and two ranks](../../guides/server/tensor-parallel.md).

| Key | Default | Meaning |
|---|---|---|
| `role` | `serving` | a serving node owns the configured groups; a `rank` serves the health, readiness and rank probes |
| `run_buffer_events` | `1024` | events kept per run for reattachment |
| `subscriber_max_unacked` | `256` | unread events after which a slow client is cut off (it reattaches) |
| `run_retention_ms` | `300000` | how long a finished run stays available to `attach` and `result` |
| `max_active_runs` | `64` | generating runs at once; more are refused |
| `data_dir` | `ERLLAMA_DATA_DIR`, else the platform user data directory | the model registry, downloads and stored responses |
| `keep_alive_ms` | `300000` | idle time before a model unloads (`infinity` keeps it) |
| `default_n_ctx` | `4096` | context size when a model sets none (capped at its training context) |
| `default_parallel` | `4` | requests a model serves at once (its `parallel` load option overrides it) |
| `kv_unified` | `true` | those requests share one KV pool of `n_ctx` (`false`: each gets `n_ctx / parallel`) |
| `default_model` | none | the model a request without one uses |
| `models` | `[]` | local files registered at boot: `#{name, path}` plus `n_ctx`, `n_gpu_layers`, `parallel`, `kv_unified`, `mmproj`, `keep_alive`, or a tensor-parallel `group` |
| `hf_token` | `HF_TOKEN` | Hugging Face token for gated repositories |
| `hf_base_url`, `ollama_base_url` | the public registries | where pulls go (a mirror) |
| `max_active_pulls` | `4` | downloads at once |
| `pull_idle_timeout_ms` | `60000` | a transfer silent for this long is resumed |
| `http` | off (`#{port => 8080}` in the release) | the HTTP listener; `ip` defaults to loopback |
| `api_keys` | `[]` | HTTP API keys (`Authorization: Bearer` or `x-api-key`) |
| `allow_unauthenticated` | `false` | allow a public `ip` without keys |
| `max_body_bytes` | `33554432` | HTTP request body limit |
| `max_http_requests` | `64` | HTTP requests in flight |

The library's own settings (cache tiers, scheduler) go under `erllama`;
see the [configuration guide](https://hexdocs.pm/erllama/configuration.html).

## Where the code is

Every front end goes through `erllama_server_api`: the CLI and other
Erlang nodes over distribution, the HTTP adapters in process (model
access, runs, embeddings, token counts). Why the release is shaped this
way is in [the server design record](../../internals/server-design.md).

Service API and jobs:

| Module | Role |
|---|---|
| `erllama_server_api` | the versioned service API every front end calls |
| `erllama_server_runs` | the table of live jobs (runs and downloads); starts them, enforces the limits, holds the embedding slots |
| `erllama_server_job` | the calls every job process answers: attach, detach, cancel, result, info |
| `erllama_server_events` | a job's numbered, buffered, flow-controlled event stream |
| `erllama_server_ring` | the bounded event buffer behind reattachment and gaps |
| `erllama_server_run_sup` | supervises the runs (temporary) |
| `erllama_server_run` | one run: owns the erllama stream, numbers and buffers its events, serves subscribers |
| `erllama_server_generate` | renders chat or prompt requests into an erllama stream and parses the result |
| `erllama_server_inference` | inference that is not a run: embeddings (they hold a run slot) and token counts |
| `erllama_server_ids` | the ids of runs, downloads and tool calls |

Release and operations:

| Module | Role |
|---|---|
| `erllama_server_app` | the application; a bad environment fails the start |
| `erllama_server_sup` | the top supervisor, `rest_for_one` in dependency order |
| `erllama_server_config` | the application environment: defaults, validation, reads |
| `erllama_server_status` | the runtime view behind `erllama status`, `inspect` and `GET /status` |
| `erllama_server_failures` | the bounded log of recent failures and what the release did next |

Models:

| Module | Role |
|---|---|
| `erllama_server_registry` | the persistent model registry (`registry.json`) |
| `erllama_server_models` | loads registry models on demand, keep-alive, the scheduler's model evictor |
| `erllama_server_pull_sup` | supervises the downloads (temporary) |
| `erllama_server_pull` | one download: plan, resumable transfer, integrity check, registration |
| `erllama_server_source` | what `hf://`, `ollama://` and `https://` sources mean and what to fetch |
| `erllama_server_gguf` | reads GGUF metadata without loading the model |

HTTP:

| Module | Role |
|---|---|
| `erllama_server_http` | the Livery listener: routes and the middleware stack |
| `erllama_server_http_auth` | API keys |
| `erllama_server_http_kit` | shared HTTP plumbing: JSON bodies, protocol error shapes, driving a run from a handler |
| `erllama_server_http_ops` | `/health`, `/ready`, `/metrics`, `/status` |
| `erllama_server_openai`, `erllama_server_openai_req` | the OpenAI chat, completion, embedding and model endpoints, and the request translation the other dialects share |
| `erllama_server_openai_responses`, `erllama_server_openai_responses_stream` | the OpenAI Responses API and its typed event stream |
| `erllama_server_responses` | immutable OpenAI response snapshots on disk and in ETS |
| `erllama_server_anthropic` | the Anthropic Messages API |
| `erllama_server_ollama`, `erllama_server_ollama_models` | the Ollama generation and model-management endpoints |

CLI (none of these loads an erllama module):

| Module | Role |
|---|---|
| `erllama_server_client` | the client side of the service API: connection, bounded calls, following a job |
| `erllama_server_cli` | the `erllama` command: argument parsing and output |
| `erllama_server_cli_status` | how `erllama status` and `inspect` show the release |
| `erllama_server_cli_format` | output formatting |

## Tests

Common Test suites, from the repository root with
`rebar3 ct --dir apps/erllama_server/test` (most run on erllama's stub
backend; the real-model cases skip unless `LLAMA_TEST_MODEL` is set):

| Suite | Covers |
|---|---|
| `erllama_server_SUITE` | the application starts on top of erllama and stops without taking it down |
| `erllama_server_rpc_SUITE` | the service API from a separate hidden node, as the CLI uses it; concurrent CLI processes; `leaked/1` checks the client loaded no erllama module |
| `erllama_server_tls_SUITE` | the same over TLS distribution |
| `erllama_server_models_SUITE` | loading on demand, keep-alive, eviction, requests sharing a model |
| `erllama_server_pull_SUITE` | downloads from a local stand-in for Hugging Face and Ollama (`erllama_server_fake_registry`) |
| `erllama_server_http_SUITE` | the HTTP APIs over a socket: shapes, streaming, strict fields, errors, keys, limits |
| `erllama_server_group_SUITE` | serving groups, rank health and failure handling |
| `erllama_server_ops_SUITE` | what an operator sees, and failures staying with their owner |
| `erllama_server_demo_SUITE` | the walkthrough of [guides/server/demo.md](../../guides/server/demo.md) |

EUnit and PropEr modules (`rebar3 eunit`, `rebar3 proper`):
`erllama_server_api_tests` (configuration, request options, response persistence and the version check),
`erllama_server_cli_tests` (commands and options), `erllama_server_generate_tests` (option
conflicts), `erllama_server_openai_tests` and
`erllama_server_protocols_tests` (the HTTP dialects),
`erllama_server_registry_tests` (the registry and the GGUF reader),
`erllama_server_ring_tests` and `prop_erllama_server_ring` (the event
buffer).
