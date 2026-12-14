# Changelog

All notable changes to erllama_server are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.4.0] - 2026-12-14

### Removed / Breaking

Built on erllama 0.15.1, the release focuses on inference, tensor-parallel
serving and the operations CLI ([#150](https://github.com/benoitc/erllama/pull/150)).
Upgrading from `erllama_server 0.3.0` (`v0.15.0`) requires the following changes.

- Removed the interactive chat UI, coding agent, workspace and shell tools,
  ACP, MCP clients and `/mcp`, the conversation store and automatic compaction.
  Their CLI commands, RPC functions and configuration settings are gone.
  Clients now execute tool calls and manage their own context window.
- `start_run/1` returns only the run ID. Send the full message history
  with each run. Run events and listings no longer carry `conversation_id`
  or compaction phases. Use `erllama cancel JOB` to stop work after leaving
  the CLI.
- The RPC API advances from 1 to 2. `hello/1` rejects the 0.3.0 CLI
  with `incompatible_api`. Use the CLI shipped with the release.
- The HTTP `/status` API advances from 2 to 3. Both `/status` and
  `erllama status` drop the `agents` and `mcp` fields.
- OpenAI Responses still supports `previous_response_id`. New snapshots
  contain the messages and cache key in one file. The server does not
  import the conversation logs or response references written by 0.3.0.

### Fixed

- If saving an OpenAI Responses snapshot fails, the server logs a warning
  and still delivers the completed HTTP response or final stream event.
  The unsaved response ID cannot be retrieved or continued.
- The CLI now explains that stopping one rank stops the entire split
  model group.

## [0.3.0] - 2026-12-09

### Upgrading

- Stopping any one rank release of a loaded split model, including with
  SIGTERM, now ends the whole group: the serving node kills the other rank
  releases. Restart them all with the next generation.
- Unloading or removing a loaded split model, or a `keep_alive` of 0 for
  it, is now refused with HTTP 409 `split_model`.
- An embedding request for a model that is generating answers 503. Load a
  separate embedding model to embed while generating.
- Built on erllama 0.15.0. Read its upgrading notes too.

### Added

- A split serving group can load a companion MTP head on rank 0 via
  `group.draft_model`. See the [GLM recipe](../../guides/server/glm-two-gb10.md).

### Changed

- erllama_server builds and is tested on Erlang/OTP 29 as well as OTP 28.

- An embedding request for a model that is generating now answers 503 and
  can be retried when the model is idle. Before, it was computed in the middle
  of the running requests and disturbed them.

### Fixed

- A model split across a rank group is no longer unloaded by a short
  keep-alive or by memory pressure, and an unload or remove request for it
  is refused with a clear error (HTTP 409). Before, any of these stopped
  the group for good: every request failed until all its releases were
  restarted with a new generation.

- When a rank of a ready split model fails or its release is stopped, the
  serving node now kills the other rank releases. Before, a rank stuck
  waiting on its lost peer kept running and held its GPU until stopped by
  hand. Supervise the rank releases and restart them with the next
  generation.

## [0.2.0] - 2026-11-28

### Added

- The release includes a mutual TLS distribution profile for groups across hosts.
- HTTP status API 2 reports grouped models, rank readiness and loss reasons. Prometheus exposes group state and lost slots.
- Start serving and rank roles from the same release with separate config files.
- Register a tensor-parallel group to serve a model by name and see when a rank is lost.
- Tested with two GB10 hosts on RoCE and TCP. Fleet served chat, withdrew the
  replica after follower loss, and served again with a new generation. See the
  [two-host guide](../../guides/server/tensor-parallel.md#fleet-acceptance-and-matched-transport-comparison).

### Changed

- Model pulls and local registration accept numbered GGUF shards as one
  model. The registry verifies the complete set before serving it.

- An embedding request (OpenAI `/v1/embeddings`, Ollama `/api/embed`)
  now counts against `max_active_runs`, like a generation: when every
  slot is in use it answers 429 instead of running on top of them.
  Model listings and token counts take no slot and still answer.
- A remote caller can no longer choose the module an agent session
  generates with (the undocumented `generator` key of `agent_start`);
  it was a test hook.
- A streamed Responses request that stops at `max_output_tokens` now
  ends with `response.incomplete` instead of `response.completed`, as
  OpenAI does; the response it carries already had status `incomplete`.
  A client that waits only for `response.completed` must also accept
  `response.incomplete`.

### Fixed

- A cancelled Responses request was reported and stored as completed.
  It now ends with status `cancelled` and the text made so far, and the
  stream ends with `response.incomplete` carrying that response. Stored,
  it reads back the same way, also when the client went away before the
  run had stopped; with `store: false` nothing is kept. Continuing it
  starts from the last turn that completed.
