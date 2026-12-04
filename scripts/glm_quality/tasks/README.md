# GLM downstream task pilot

These 16 cases measure whether a serving configuration can follow an instruction and produce the requested result. Four cases in each workload give a paired pass/fail comparison against the same-window Q4_K control. This pilot can detect a regression on these tasks. A pass alone gives insufficient coverage to qualify a general serving model.

| Workload | Task and scoring |
| --- | --- |
| Chat | Apply a revision across turns, filter records, carry forward a prior instruction, or sort with an explicit tie rule. |
| Code | Predict the output of fixed Erlang, C, Python and SQL snippets. The scorer compares returned data. It never executes a generated program. |
| Multilingual | Follow a short instruction in French, German, Chinese or Arabic. A case requires the specified values, such as a German weekday or Chinese city names. |
| Long context | Retrieve two seals in order from a register of 1,024 distinct records. Four separate registers probe the beginning, middle, end and distant positions. Both arms must report the same prompt-token count for each case and at least 8,192 tokens per long case. Configure sufficient per-slot context and disable truncation. |

All tasks ask for one JSON value. Object key order and surrounding whitespace are free. Lists, value types, case and accents count. Duplicate keys, prose around the JSON, code fences or a length cutoff fail the case. The scorer reports each paired result, including new failures that an equal number of gains could otherwise hide. Four cases per domain mean one failure changes its score by 25 percentage points. These cases cover neither translation quality nor open-ended programming.

## Freeze before collecting or scoring

The downstream acceptance proposal is **pending release-owner approval**. It requires the Q4_K control to solve at least three cases per workload and allows zero new failures per workload. A weak control yields an inconclusive result. These are counts for this pilot. They do not replace the frozen NLL, greedy-agreement and margin-review gates, the next-token accuracy screen, the throughput gate or a broader downstream evaluation.

Review the cases, scorer and tolerances before viewing any model output. Use `python3 task_eval.py manifest` to compare the fixture, scorer and per-request hashes with `manifest.json`. To authorize a run, the release owner commits a copy of `freeze.proposed.json` with the reviewed counts, their name in `approved_by` and `status` set to `frozen`. The client and scorer require that file. Any change to the cases, scorer or request payload invalidates the freeze. These checks detect changes and do not authenticate the reviewer.

## Run

From this directory, the offline checks use Python's standard library.

```sh
python3 -m unittest -v test_task_eval
python3 task_eval.py manifest
```

For a matched model window, use the same GLM tokenizer, template, serving build and per-slot context for both arms. Enable one-guess MTP with its paired head. The client sends identical non-streaming prompts with thinking off, no sampling fields, and a 96-token output limit. It records HTTP usage and requires native-backed response counters showing active drafting. A different served-model ID is allowed. Set each artifact SHA to the model's SHA-256 or the SHA-256 of a manifest listing every model shard. Verify the loaded model and head against the deployment logs.

```sh
python3 task_eval.py collect --freeze freeze.json --url "$CHAT_ENDPOINT" \
    --model "$CONTROL_MODEL" --model-sha256 "$CONTROL_SHA" --arm q4k --output q4k.jsonl
python3 task_eval.py collect --freeze freeze.json --url "$CHAT_ENDPOINT" \
    --model "$CANDIDATE_MODEL" --model-sha256 "$CANDIDATE_SHA" --arm candidate --output candidate.jsonl
python3 task_eval.py compare --freeze freeze.json q4k.jsonl candidate.jsonl > paired.json
```

Use the full `/v1/chat/completions` URL. Run one request at a time in a fixed order. Collection writes to a new file, flushes each response and leaves partial evidence if the server fails. Comparison requires both complete corpora in the frozen order. Keep the two JSONL files, paired result, freeze commit and deployment receipts with the window archive. The `compare` command prints the paired report and returns a nonzero status on a candidate failure or an inconclusive control. Input and collection errors also return a nonzero process exit.
