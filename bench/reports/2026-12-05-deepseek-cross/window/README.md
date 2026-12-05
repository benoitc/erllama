# DeepSeek V4 Flash cross-model window

This harness measures split DeepSeek V4 Flash on the two GB10s with the client and protocol of the GLM parity runs, captures one GPU trace per rank, and runs ds4 on the same weights as the comparator. Use it to check whether the costs that dominate the GLM forward also dominate another model.

## Prepare

```sh
bash launch.sh prepare <new-id>
```

This copies and compiles the harness on both hosts. It performs no GPU operation. The engine is the 1 December DSpark serving build (llama.cpp v1.1.0) in `~/erllama-tp/dspark-serve-0731/engine`, the weights are the 86.72 GB mixed GGUF and the 0731 head already on the hosts, and ds4 is revision `b3f5018` in `~/erllama-tp/ds4-b3f5018`.

The `ds4-dspark` arm needs the ds4 support file, which is not kept on the hosts. Fetch it on both before the window:

```sh
mkdir -p ~/erllama-tp/models/deepseek-v4-flash/ds4-support && cd ~/erllama-tp/models/deepseek-v4-flash/ds4-support
curl -fL --retry 3 -o head.gguf https://huggingface.co/antirez/deepseek-v4-gguf/resolve/f71f23d552d664e523b422157b2befbf74040380/DeepSeek-V4-Flash-DSpark-support-0731.gguf
echo "7e319924541db3f7a163ed7e11d7532a70d48228ab59d36cb81e1d4511885360  head.gguf" | sha256sum --check
```

## Run

```sh
bash launch.sh run <new-id> ordinary dspark trace ds4 ds4-batched ds4-dspark
```

This is the reservation. It stops TensorFold once, runs the arms in order and restores TensorFold on exit. The window is detached from the launching connection. The first arm must pass; a later arm that fails is recorded and skipped.

| Arm | What it loads | Legs |
|---|---|---|
| `ordinary` | erllama, target only | one user, then four users |
| `dspark` | erllama with the DSpark head | one user, then four users |
| `trace` | erllama, target only, ranks under Nsight | one four-user leg and one one-user leg, two seconds captured in each |
| `ds4` | ds4, one resident session | one user, then four clients queued |
| `ds4-batched` | ds4 with four session slots | four users |
| `ds4-dspark` | ds4 with its DSpark support file | one user |

A one-user leg sends the four prompts one after another. A four-user leg sends them at once. Every request is greedy, thinking off, 250 tokens, streamed, cache off. Each arm pays its load through a direct call, sends one short request alone, then runs one warm-up leg and `DSC_REPEATS` measured legs (default 3; ds4 arms use `DS4_REPEATS`, default 2). erllama drafts DSpark for a lone request only, so its four-user leg is ordinary batching in both erllama arms.

## Results

`result/summary.json` holds the median and range per arm and stream count. The Nsight captures stay in `result/trace/` on each host; export them with `export_v110.py` from the 30 November harness before analysis.
