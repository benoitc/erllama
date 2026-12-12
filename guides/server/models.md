# Managing models

The release keeps a registry of the models it knows: GGUF files you
register from disk and models it downloads for you. You need this page
to get a model onto the release, to choose what stays loaded and for
how long, and to free memory.

A request names a model; the release loads it on demand, keeps it
while requests use it, and unloads it once it has been idle for its
keep-alive.

## Download a model

```bash
R=_build/prod/rel/erllama_server
$R/bin/erllama pull hf://ggml-org/models/tinyllamas/stories260K.gguf
$R/bin/erllama pull hf://bartowski/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
$R/bin/erllama pull llama3.2:1b
$R/bin/erllama pull https://example.com/model.gguf --sha256 9f86d0...
```

| Source | What is fetched | Registered as |
|---|---|---|
| `hf://ORG/REPO/FILE.gguf` | that file | `hf.co/org/repo:file` |
| `hf://ORG/REPO[:QUANT]` | the GGUF for `QUANT` (default `Q4_K_M`, else the only one) and the repository's mmproj projector, if any | `hf.co/org/repo:quant` |
| `ollama://[NS/]NAME[:TAG]`, or `NAME[:TAG]` | the model layer, the projector layer and the default parameters (stop strings, sampling) | `name:tag` |
| `https://...gguf` | that file, checked against `--sha256` when given | the file name |

- The progress shows on the terminal, and `--detach` returns the job id
  at once: `erllama attach JOB` follows it again and `erllama cancel
  JOB` stops it.
- Each file is checked against the size and sha256 the source
  publishes. A file that does not match is deleted and the pull fails
  with `integrity_mismatch`.
- A transfer that breaks off resumes from the bytes already on disk.
  So does a pull you cancelled: run the same `pull` again.
- Set `HF_TOKEN` (or the `hf_token` setting) for gated Hugging Face
  repositories. The token is sent to huggingface.co only, never to the
  CDN it redirects to.
- An Ollama model's Go template is not used; the chat template inside
  the GGUF file is.

## Serve a model on a rank group

For release startup, follow [Start a serving node and two ranks](tensor-parallel.md).
For manual registration, follow the
[library's tensor-parallel guide](https://hexdocs.pm/erllama/tensor-parallel.html#2-start-a-coordinator)
to start a named coordinator on the serving node and configure each rank.
Register the same absolute GGUF path on the serving node. Here is an example for two ranks.

```erlang
Group = #{group_id => <<"glm">>, generation => 1, world => 2,
          coordinator => <<"glm_group">>, followers => [<<"rank1@gpu1.internal">>]},
{ok, _} = erllama_server_api:register_model("/models/glm.gguf",
              #{name => <<"glm">>, group => Group}),
{ok, _} = erllama_server_api:load(<<"glm">>, #{}).
```

Use the coordinator's registered name and list follower nodes in rank order,
starting at rank 1. The server discovers rank 0 through the coordinator.
It uses the model and context options loaded by the ranks. If you also set
`n_ctx`, `parallel`, `kv_unified`, or `n_gpu_layers` on the entry, match
those settings to the ranks. A grouped model stays loaded: request and entry
`keep_alive` values do not apply to it, and memory pressure never evicts it.

You can now start and stream runs with the registered model name. If a rank
exits, active runs fail with `{tp_rank_lost, Reason}` and the registry shows
`status => lost`. To serve again, form a fresh generation and register the
entry with that generation. The server refuses to unload or remove a loaded
grouped model, with `{error, {split_model, Id}}` (HTTP 409, code
`split_model`), because stopping it stops rank 0 and loses the group. To free
it, stop the rank releases: stopping any one of them, even with SIGTERM, ends
the whole group, and the coordinator kills the others (`kill -9`). Restart
all the releases with the next generation. `erllama:unload/1` on the serving
node still unloads it and stops the ranks without killing them. The registry
file contains only the group declaration.

## Register a file you already have

```bash
$R/bin/erllama load ~/Models/tinyllama-1.1b-chat.gguf --name tiny --n-ctx 2048
$R/bin/erllama load ~/Models/smolvlm/SmolVLM-256M-Instruct-Q8_0.gguf --name smolvlm \
    --mmproj ~/Models/smolvlm/mmproj-SmolVLM-256M-Instruct-f16.gguf
```

An argument ending in `.gguf` is a file on the release machine: it is
registered under `--name` (default: the file name) and loaded. The file
stays where it is; removing the model from the registry never deletes
it.

## See what you have

```bash
$R/bin/erllama models          # the registry, and what is loaded
$R/bin/erllama show tiny       # file, size, sha256, architecture, quantisation, context
$R/bin/erllama ps              # loaded models, who holds them, when they unload
$R/bin/erllama status          # versions, memory pressure, active runs and downloads
```

`show` reads the GGUF header, so it works on a model that is not
loaded. A model whose file has disappeared is listed as `FILE MISSING`.

## Names, copies and the default model

```bash
$R/bin/erllama cp tiny tiny:chat
$R/bin/erllama default tiny
$R/bin/erllama run tiny "Hello"
$R/bin/erllama rm tiny:chat
```

A name without a tag means `:latest`. `default` sets the model used
when a request names none. `rm` unloads the model and forgets it; a
downloaded file that no other name uses is deleted. A loaded split
model is refused with `split_model` (see above).

## Choose how long a model stays loaded

```erlang
%% config/sys.config
{erllama_server, [
    {keep_alive_ms, 300000},   %% idle time before unloading (ms or infinity)
    {default_n_ctx, 4096}      %% context size when a model sets none
]}
```

- A model stays loaded while any request uses it. Once the last one
  ends, it stays for its keep-alive, then unloads.
- The keep-alive comes from the request (`keep_alive`), else the
  model's registry entry, else `keep_alive_ms`. `0` unloads as soon as
  the request ends; `infinity` keeps the model loaded. A split model
  ignores keep-alives and stays loaded.
- `erllama load NAME` loads a model now and starts its keep-alive.
  `erllama unload NAME` unloads it at once. Runs still using it then
  end with an error. A loaded split model is refused with
  `split_model` (HTTP 409 on the HTTP API).
- The context size is the model entry's `n_ctx`, else `default_n_ctx`
  capped at the context length the model was trained for.

## Serve several clients at once

A model serves several requests at the same time: by default 4, set by
`parallel`. llama.cpp batches them into one decode per step, so a short
question from an HTTP client gets its first token while an agent is in
the middle of a long reply on the same model, instead of waiting for
the reply to end.

```bash
$R/bin/erllama load ~/Models/qwen2.5-1.5b-instruct-q4_k_m.gguf --name qwen --n-ctx 8192 --parallel 4
$R/bin/erllama ps
qwen:latest  generating  ctx 8192  q4_k_m  2 of 4 sequences busy  in use by 2
```

```erlang
%% config/sys.config
{erllama_server, [
    {default_parallel, 4},   %% requests a model serves at once (1 to 64)
    {kv_unified, true}       %% one shared KV pool (see below)
]}
```

- `parallel` is set when a model is registered (`erllama load PATH
  --parallel N`, `register_model/2`, or the `models` list in the
  config); without it, `default_parallel` applies.
- With `kv_unified` (the default), the requests share one pool of
  `n_ctx` cells, and each one may use up to `n_ctx`. Size `n_ctx` for
  the requests you expect at the same time. Long agent conversations
  take most of it, and a request that does not fit ends with an error.
- With `kv_unified => false`, each request gets a fixed
  `n_ctx / parallel`.
- `parallel => 1` serves one request at a time: the others wait for
  it, which keeps the whole context for one long conversation.
- While a request is being prefilled, and while a cache checkpoint is
  saved, the model's other streams pause briefly (tens of milliseconds
  for a short prompt on a 1.5B model).
- Changing `parallel` or `kv_unified` changes the KV layout, so cache
  rows saved under the old layout are no longer used: the first turns
  after the change start cold.

To try early first-token sampling for a local GGUF, register the path with
`erllama load /path/to/model.gguf --early-stream-token`, or set
`early_stream_token => true` in its registry options. This applies to
ordinary and MTP text streams, including models served through a tensor-parallel
group. [Behaviour and cache semantics](https://hexdocs.pm/erllama/0.15.0/generation.html#streaming)

## Memory pressure

The release turns on erllama's scheduler: when memory runs short it
evicts KV cache rows first, then asks the server to unload the least
recently used model that no request holds. It never unloads a split
model. Configure it under
`erllama` in `config/sys.config` (see the
[configuration guide](https://hexdocs.pm/erllama/configuration.html)); `model_evictor` must stay
`erllama_server_models`.

## Where things are stored

| Setting | Default | Holds |
|---|---|---|
| `data_dir` | `ERLLAMA_DATA_DIR`, else `~/.local/share/erllama` (Linux) or `~/Library/Application Support/erllama` (macOS) | `registry.json` and `blobs/` (models), `conversations/` (one log per conversation) and `responses/` (stored responses) |

- `registry.json` is rewritten atomically on each change.
- A registry file that cannot be read is renamed
  `registry.json.corrupt-<time>`, and the release starts with an empty
  registry. Your files in `blobs/` are untouched: pull or register them
  again.

## Notes

- Downloads use these settings:
  - `hf_base_url` and `ollama_base_url` (point them at a mirror);
  - `max_active_pulls` (default 4);
  - `pull_idle_timeout_ms` (default 60000: a transfer that sends nothing
    for that long is resumed).
- For a split GGUF, register any numbered part in the directory containing
  the complete set, or pull its Hugging Face quant or a numbered part URL.
  erllama checks each part and registers one model using the first shard.
  With a plain HTTP URL, the parts must be siblings with the same query
  parameters. An explicit URL checksum applies to the named part. Hugging
  Face downloads check each published digest. Retrying reuses verified blobs.
  The model size and cache fingerprint cover the whole set.
