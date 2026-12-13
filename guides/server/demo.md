# A walkthrough with one release and several clients

Run two long requests on the same model, follow one from a second
terminal, then cancel the other. The CLI connects to a running release
and prints its events. The release owns each request.

## Run it

From the repository root, with a local GGUF model available, run

```bash
rebar3 as prod release
scripts/demo.sh ~/Models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

The script uses a scratch data directory and stops its release on exit.
If a release already uses the default node name, the script exits.
For a repeatable check with the stub backend, run
`rebar3 ct --dir apps/erllama_server/test --suite erllama_server_demo_SUITE`.

## What to look for

1. The script loads the model as `demo` with four sequences and a shared
   context of 8192 tokens.
2. Two `run --detach` commands print independent run IDs, A and B.
3. A short question can use a spare sequence while the long replies stream.
4. The first client attaches to A and exits. A second client uses
   `attach --from 200` to replay buffered events and follow live output.
   If a requested event has expired, the CLI reports the gap.
5. `status` shows how many sequences are busy. `inspect` shows A's
   phase and next event number.
6. `cancel` stops B if it is still running. A continues until the model
   finishes or hits its token limit. Timing depends on the model.
7. After a restart, `models` still lists the registered model. The script
   sends a fresh request, which loads the model on demand. The previous
   run IDs and event buffers have expired.

See [CLI commands](rpc.md) for reattachment and cancellation and
[operations](operations.md) for the status fields and failure log.
