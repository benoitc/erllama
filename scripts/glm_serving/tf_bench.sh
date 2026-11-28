#!/usr/bin/env bash
# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
#
# TensorFold's side of the serving comparison, from this machine:
#
#   scripts/glm_serving/tf_bench.sh HOST OUT.jsonl [WINDOW_END_UNIX]
#
# Two passes over its drafters in opposite orders (dflash2, mtp, none,
# then none, mtp, and a plain ./start.sh, its deployed settings, last, so
# the window ends on them). After each start: one real completion, one
# warm-up leg of four streams, then two repeats of the one- and
# four-stream legs (order alternated) with bench_client.py, the same
# client erllama is measured with. One JSON line per leg.
set -euo pipefail
HOST=${1:?host}
OUT=${2:?out.jsonl}
# Leave five minutes for a running leg to finish and the deployed model to load.
WINDOW_END=${3:-}
if [[ -n "$WINDOW_END" && ! "$WINDOW_END" =~ ^[0-9]+$ ]]; then
  echo "WINDOW_END_UNIX must be a UTC Unix timestamp" >&2
  exit 2
fi
in_window() {
  if [[ -n "$WINDOW_END" ]] && (( $(date +%s) + 300 >= WINDOW_END )); then
    echo "Benchmark window closed for new work; reserving time for restoration." >&2
    return 1
  fi
}
in_window
RECIPE='~/GLM-5.3-Flash-DGX-Sparks-1104'
URL=http://10.0.11.22:8020
MODEL=GLM-5.3-Flash
HERE=$(cd "$(dirname "$0")" && pwd)
scp -q "$HERE/bench_client.py" "$HOST:/tmp/erllama_bench_client.py"

leg() { # config pass repeat streams
  in_window
  local line
  line=$(ssh "$HOST" "python3 -I /tmp/erllama_bench_client.py $URL $MODEL $4 chat_template_kwargs")
  python3 -I -c 'import json, sys
r=json.load(sys.stdin)["requests"]
if len(r) != 4 or any(q["status"] != 200 or q["completion_tokens"] != 250 or q["ttft"] is None or q["reasoning_bytes"] or q["cached_tokens"] != 0 for q in r):
    sys.exit("invalid TensorFold leg: expected four uncached visible completions of 250 tokens")' <<< "$line"
  printf '{"system":"tensorfold","config":"%s","pass":%s,"repeat":%s,"streams":%s,"leg":%s}\n' "$1" "$2" "$3" "$4" "$line" >> "$OUT"
}

start() { # config ('' = deployed settings)
  ssh "$HOST" "cd $RECIPE && ./stop.sh"
  if [[ -z "$1" ]]; then
    ssh "$HOST" "cd $RECIPE && ./start.sh"
  else
    ssh "$HOST" "cd $RECIPE && DRAFTER=$1 ./start.sh"
  fi
  ssh "$HOST" "grep -m1 'serving GLM' $RECIPE/logs/current/rank0.log" || true
  ssh "$HOST" "curl -s --max-time 120 $URL/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three planets.\"}],\"max_tokens\":32,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}'" \
    | python3 -I -c "import json,sys; r=json.load(sys.stdin); print('completion:', repr(r['choices'][0]['message']['content'][:60]), r['usage']['completion_tokens'])"
}

run() { # config label pass
  in_window
  restore_needed=1
  start "$1"
  if [[ -z "$1" ]]; then restore_needed=0; fi
  leg "$2" "$3" 0 4
  for rep in 1 2; do
    if (( (rep + $3) % 2 )); then leg "$2" "$3" "$rep" 1; leg "$2" "$3" "$rep" 4
    else leg "$2" "$3" "$rep" 4; leg "$2" "$3" "$rep" 1; fi
  done
}

# If a trial stops midway, restore the deployed configuration and probe it.
restore_on_failure() {
  status=$?
  trap - EXIT
  if (( status != 0 && restore_needed )); then start ""; fi
  exit "$status"
}
restore_needed=0
trap restore_on_failure EXIT
run dflash2 dflash2 1
run mtp mtp 1
run none none 1
run none none 2
run mtp mtp 2
run "" dflash2 2
echo "tensorfold legs written to $OUT"
