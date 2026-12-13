# Driving the release from the CLI

The `erllama` command talks to a running `erllama_server` release over
Erlang distribution. You need this page to run generations from a
terminal, to follow or cancel them, to point the CLI at a release on
another node or machine, and to understand what the CLI reports when
something goes wrong.

The release owns models, KV state and runs.
The CLI only sends commands and prints the events it receives, so
closing the terminal never stops a generation, unloads a model or
stops the release.

## Start the release and load a model

```bash
rebar3 as prod release
R=_build/prod/rel/erllama_server
$R/bin/erllama_server daemon
$R/bin/erllama load ~/Models/tinyllama-1.1b-chat.gguf --name tiny --n-ctx 2048
$R/bin/erllama status
```

`load` registers a GGUF file on the release machine and loads it;
`pull` downloads one. See [Managing models](models.md).

## Stream a single request

```bash
$R/bin/erllama run tiny "Say hello in one short sentence."
$R/bin/erllama run tiny --max-tokens 400 "Write a short story about a cat."
```

Each `run` sends a fresh request and streams the reply. For multi-turn
requests, pass the full `messages` list to `erllama_server_api:start_run/1`
or use [OpenAI Responses](http.md#openai-responses) with
`previous_response_id`. A client that receives a tool call is responsible
for executing it and passing the result back.

## Detach, reattach, cancel

```bash
RUN=$($R/bin/erllama run tiny --max-tokens 600 --detach "Count to two hundred.")
$R/bin/erllama runs
$R/bin/erllama attach "$RUN"
$R/bin/erllama attach "$RUN" --from 120
$R/bin/erllama cancel "$RUN"
$R/bin/erllama result "$RUN"
```

- `--detach` prints the run id and returns. The run goes on.
- `attach` prints the run from an event sequence number (`--from`,
  default 0) to its end. If you press Ctrl-C or lose the connection,
  the run keeps going, and you can attach again.
- `cancel` stops the generation. The run ends with `[cancelled]`.
- `result` prints a finished run's text, finish reason and token
  counts. The release keeps finished runs for `run_retention_ms`
  (default 5 minutes), then drops them.

Every event of a run has a sequence number. The release keeps the last
`run_buffer_events` events of each run (default 1024). If you attach
from a sequence the release no longer holds, the CLI says which events
were lost and continues from the oldest one still held. A client that
reads too slowly is cut off after `subscriber_max_unacked` unread
events (default 256) and reattaches on its own from where it stopped.

## Point the CLI at a release

| Variable | Default | Meaning |
|---|---|---|
| `ERLLAMA_NODE` | `erllama_server@127.0.0.1` | the release node |
| `ERLLAMA_COOKIE` | the cookie in `~/.erlang.cookie` | distribution cookie |
| `ERLLAMA_TIMEOUT` | `10000` | timeout of a control command, in ms |
| `ERLLAMA_DIST_OPTFILE` | unset | use TLS distribution with this `-ssl_dist_optfile` |

The CLI starts a temporary hidden node named `erllama_cli_<N>@<host of
the release>`. Hidden means it does not appear in the release's
`nodes()` and is not connected to the release's other nodes.

The release node uses the cookie in `~/.erlang.cookie` of the user that
starts it. Create that file before the first `daemon` on a new machine:
the start script reads the cookie before the node exists, and without
one it waits forever for a node it cannot reach.

```bash
head -c 24 /dev/urandom | base64 | tr -dc A-Za-z0-9 > ~/.erlang.cookie
chmod 400 ~/.erlang.cookie
```
 Run the CLI as the same user, or set `ERLLAMA_COOKIE` to
that cookie. `RELX_COOKIE` only changes the cookie of the release's own
control commands (`ping`, `stop`, `eval`), not the node's.

## Administer a release on another machine

By default the release listens on the loopback interface only
(`-kernel inet_dist_use_interface {127,0,0,1}` in `config/vm.args.src`).
To reach it from another machine, use TLS distribution on both sides.
For a tensor-parallel group, you can copy the release's `etc/tp-dist.conf`
beside the CLI host's certificate, private key and cluster CA, and point
`ERLLAMA_DIST_OPTFILE` there. Use the service account's cookie file.
See [Put the follower on a second host](tensor-parallel.md#put-the-follower-on-a-second-host).

1. Write an `ssl_dist.conf` for each side, with certificates both sides
   trust:

```erlang
[{server, [{certfile, "/etc/erllama/server_cert.pem"},
           {keyfile, "/etc/erllama/server_key.pem"},
           {cacertfile, "/etc/erllama/ca.pem"},
           {verify, verify_peer},
           {fail_if_no_peer_cert, true}]},
 {client, [{certfile, "/etc/erllama/client_cert.pem"},
           {keyfile, "/etc/erllama/client_key.pem"},
           {cacertfile, "/etc/erllama/ca.pem"},
           {verify, verify_peer}]}].
```

2. In the release's `vm.args`, replace the loopback line with the TLS
   flags and a host name the certificates cover:

```text
-name erllama_server@llm.example.com
-proto_dist inet_tls
-ssl_dist_optfile /etc/erllama/ssl_dist.conf
```

3. Run the CLI with the client side's file:

```bash
ERLLAMA_NODE=erllama_server@llm.example.com \
ERLLAMA_DIST_OPTFILE=$HOME/.erllama/ssl_dist.conf \
    bin/erllama status
```

The release includes the `ssl` application. Paths passed to `load` refer
to files on the release machine.

## Events you receive

A process attached to a job (`erllama_server_api:attach/3`) receives
`{erllama_server_run, JobId, Event}`, where `Event` is
`#{seq := N, type := Type, data := Data}`. Ack with
`JobPid ! {ack, self(), Seq}`; a subscriber that falls too far behind
gets `{erllama_server_run, JobId, {dropped, NextSeq}}` and reattaches
from `NextSeq`.

A run:

| Type | When |
|---|---|
| `started` | the run begins with `run_id` and `model` |
| `loading` | its model is not loaded yet and is being loaded |
| `token` | a piece of the reply's content |
| `thinking` | a piece of the reasoning |
| `tool_call` | a parsed tool call (the run never executes it) |
| `logprobs` | token log-probabilities, when the request asked for them |
| `done` | terminal: the result, with `finish_reason`, the text, tool calls and stats |
| `cancelled` | terminal: the run was cancelled |
| `error` | terminal: `#{error => Reason}` |

A download (`pull`):

| Type | When |
|---|---|
| `started` | the download begins: `job_id`, `source` |
| `progress` | the `file` being fetched, bytes `done` and `total` |
| `done`, `cancelled`, `error` | terminal; `done` carries the registered `model` |

## When something goes wrong

| Message | What it means |
|---|---|
| `release not reachable at NODE` | the node is not running, the name is wrong, or the cookie differs |
| `the release speaks API version S and this client C` | the CLI comes from another build; use the `bin/erllama` shipped with the release |
| `has no erllama service API` | the node runs but is not an erllama_server release, or an older one |
| `model M is not loaded` | load it first, or check `erllama models` |
| `the release is running its maximum number of runs` | `max_active_runs` runs are generating; try again later |

## Notes

- The CLI never starts the inference application or loads the NIF; it
  runs on the release's bundled runtime when the release has one.
- The CLI calls `hello(2)` on every connection. A 0.3.0 CLI sends
  version 1 and receives an `incompatible_api` error. The CLI, other Erlang
  nodes and the HTTP adapters use the same `erllama_server_api` module.
- Ctrl-C exits the CLI. The release keeps the job running until it
  finishes or you call `erllama cancel JOB`.
