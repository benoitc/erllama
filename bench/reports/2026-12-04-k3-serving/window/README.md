# Mixed K3 serving trial

The pilot replaces the routed gate/up weights at layers 18 and 43 on both ranks. It runs shape, HTTP and cache checks. A throughput comparison requires all 42 routed layers, 3 through 44, on both hosts. Both arms use the same integrated NIF, Q4_K down projections and Q8_0 MTP head. The stock arm leaves the plugin disabled. The public serving configuration is untouched.

## Prepare

From this directory, `bash launch.sh prepare <new-id>` copies and compiles the harness on both machines. It uses two Erlang schedulers and CPUs 0–3. Preparation performs no GPU operations. Each phase forwards the rank settings through `ERLLAMA_TP_NCCL_ENV_0` and `_1`. The per-arm pack identity comes from the same two-rank receipt list on both hosts. The loaded effective KV key must differ between stock, pilot and full. A shared file-backed cache is unnecessary for these tests.

The controller extracts the original Q4_K replay and the plugin oracle receipts from the two fixed-checksum host archives before stopping TensorFold. It validates each stock input and both layers' guarded, success-only oracle output on each rank, then checks the linked plugin against the replayed binary. The original process monitor and build identities travel with each pilot archive.

`bash launch.sh run <new-id> pilot|full` is the separately authorized reservation. `full` requires full layer receipts and full same-window control. It performs the pilot checks first. Staging alone never launches this command.

## Speed scope

`bash launch.sh run <new-id> speed` answers the throughput question first. After the linked oracles it runs the shape and smoke gates, then the timed Q4_K control and the timed full arm. Each timed arm first runs a one-token completion through a direct call, which carries the one-time pack load (`load_ms` in `first.json`). The HTTP listener closes a connection that stays silent for five minutes, so the load must not ride on an HTTP request. The arm then sends one short HTTP request alone (`wall_ms`), one warm-up leg and `TRIAL_REPEATS` measured legs (default 5) on the same loaded model. The smoke gate loads the same way.

- `K3_NATIVE=native-sha2` selects the plugin built with hardware SHA-256. Its digests come from `k4-expected-sha2.json`.
- `K3_EXTRA_ARMS="timed-busy timed-two"` adds optional full arms after the two decisive ones: scheduler busy-wait on every peer, and two MTP guesses. A failed optional arm is logged and skipped.
- Each phase records memory availability and uptime of both hosts before it loads.

The speed scope proves the candidate ran every forward (dispatch counters against rank reductions). It skips the fixed-history, correctness, cache and quality phases. Run the `full` scope before adopting a format.

## Measurements

- Exact HTTP, state and shape prerequisites run before the timed arm. A four-user, 16-token streaming smoke must draft, accept, return visible text and report equal layer reductions. In another context, explicit decodes of 1, 4 and 8 rows must have finite logits, 90 layer reductions apiece, and exactly three GPU executions and thirteen rows on every enabled layer and rank. End-of-context device counters include graph replays. The candidate must cover every counted forward in the HTTP workload. A pilot result can only demonstrate the selected two layers.
- The cache fixture checks a real two-turn HTTP request, draft and accept counters from both surfaces, a recorded prefix hit and checkpoint unpack. On the full arm the hardware suite runs forced accept/reject, cancellation, checkpoint/resume and recorded-schedule rollback. A fixed-history replay checks 1,000 decisions and eight state digests within each format. Across formats, use quality scores.
- Four matched normal-server requests use lengths 27/23/30/24, greedy one-guess MTP, thinking off, no cache hits, 250 visible tokens each. The unchanged Dec 3 client and `nv_matched` instrument one warm-up and three measured repetitions per arm. The report retains individual first-visible-text times, wall time, throughput, accepted/drafted guesses, rounds, verify time and reduction counts. The controller checks that native candidates cover all timing forwards and all decoded rows of the quality fixture, including unscored context tokens.
- The frozen 56-document next-token set, SHA-256 `6fa7e227d33c555782ba222a89f061d4299d9a95126ce7316096bca0d75678e0`, supplies paired NLL, fixed-history greedy agreement and margins on every flip, and next-token top-1 accuracy. The four separate *downstream* task-evaluation fixtures, scorers and frozen tolerances for chat, code, multilingual and long context were absent from the December 3 report and the serving harness. Their results stay open. Any high-margin disagreements still require the release owner's review. The harness will never qualify a serving default on the screening scores alone. [Previous quality contract](https://github.com/erllama/erllama/blob/64506e4b6710ca02a3ac6816c67f0b29f5361934/bench/reports/2026-12-03-glm-nvfp4/README.md)

The reservation verifies the deployed command, waits for idle traffic, and stops TensorFold only once. The exit handler cleans up this run's ranks, starts TensorFold, checks its DFlash2/four-stream/12 GiB settings and a real completion, and checks archives on both machines. Failed and partial experiments retain their evidence. A failed gate skips subsequent comparisons.

The controller includes the original matched client, scoring and smoke helpers from `64506e4` and the HTTP setup helper from `ca27faf`. Both benchmark arms run these same fixtures.
