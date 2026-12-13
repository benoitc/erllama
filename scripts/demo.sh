#!/usr/bin/env bash
# Concurrent inference, reattachment and cancellation from guides/server/demo.md.
#
#   rebar3 as prod release
#   scripts/demo.sh ~/Models/qwen2.5-1.5b-instruct-q4_k_m.gguf
#
# It starts its own release with a scratch data directory and stops it
# at the end. The model's answers vary; the release's behaviour does not.
set -euo pipefail

GGUF=${1:?usage: scripts/demo.sh MODEL.gguf}
R=${R:-_build/prod/rel/erllama_server}
E=$R/bin/erllama
DATA=$(mktemp -d)
export ERLLAMA_DATA_DIR=$DATA ERLLAMA_HTTP_PORT=${ERLLAMA_HTTP_PORT:-18100}

say() { printf '\n== %s\n' "$*"; }
up() { for _ in $(seq 1 60); do "$R/bin/erllama_server" ping >/dev/null 2>&1 && return; sleep 0.5; done; exit 1; }
field() { "$E" inspect "$1" | awk -v k="$2" '$1 == k {print $2}'; }

if "$R/bin/erllama_server" ping >/dev/null 2>&1; then
    echo "a release is already running; stop it first" >&2
    exit 1
fi

say "1. one release, one model, four sequences"
"$R/bin/erllama_server" daemon
up
trap '"$R/bin/erllama_server" stop >/dev/null 2>&1 || true' EXIT
"$E" load "$GGUF" --name demo --n-ctx 8192 --parallel 4

say "2. two independent runs"
A=$("$E" run demo --detach --max-tokens 2500 "List every number from 1 to 800, one per line.")
B=$("$E" run demo --detach --max-tokens 2500 "List every even number from 2 to 1600, one per line.")
echo "run A $A, run B $B"

say "3. a short request on the same model"
T0=$(date +%s)
"$E" run demo --max-tokens 20 "What is the capital of France? Answer in one word."
echo "[took $(( $(date +%s) - T0 )) s]"

say "4. two clients follow run A in succession"
"$E" attach "$A" >"$DATA/attach1.log" 2>&1 &
FOLLOWER=$!
sleep 1
# The client goes away (its process is killed), as a closed terminal.
kill -TERM $FOLLOWER 2>/dev/null || true
wait $FOLLOWER 2>/dev/null || true
echo "the first client saw $(wc -l <"$DATA/attach1.log" | tr -d ' ') lines, then went away"
"$E" attach "$A" --from 200 | head -3
echo "[the second client left too; run A goes on]"

say "5. model capacity and run status"
"$E" status
"$E" inspect "$A"

say "6. cancel run B while run A continues"
"$E" cancel "$B"
"$E" runs
while [ "$(field "$A" status)" = running ]; do sleep 1; done
"$E" result "$B" | tail -1
"$E" result "$A" | tail -1

say "7. restart the release and send a fresh request"
"$R/bin/erllama_server" stop >/dev/null
"$R/bin/erllama_server" daemon
up
"$E" models
"$E" run demo --max-tokens 40 "Name a city on the Seine."
