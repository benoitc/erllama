#!/usr/bin/env bash
# The comparator: ds4 at the pinned revision, the same weights and client.
#   ds4          one resident session: one-user legs, then four clients queued
#   ds4-batched  four session slots: four-user legs
#   ds4-dspark   one resident session with the DSpark support file: one-user legs
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:?ds4, ds4-batched or ds4-dspark}; out=${2:?output directory}; follower=${3:?follower host}
[[ $mode == ds4 || $mode == ds4-batched || $mode == ds4-dspark ]]
bin="$HOME/erllama-tp/ds4-b3f5018"; weights="$HOME/erllama-tp/models/deepseek-v4-flash"
repeats=${DS4_REPEATS:-2}; url=http://127.0.0.1:19912
tp=(--cuda -m "$weights/dspark-0731/model.gguf" --ctx 4096 --tensor-parallel --transport rdma)
server=()
case $mode in
  ds4-batched) server=(--batched-session 4);;
  ds4-dspark) tp+=(--dspark --mtp-model "$weights/ds4-support/head.gguf");;
esac
mkdir -p "$out"; cd "$out"
rssh(){ command ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20 "$@"; }
rssh "$follower" "mkdir -p $out && cd $bin && echo \$\$ > $out/worker.pid && exec ./ds4 ${tp[*]} --role worker --coordinator 10.100.168.2 19911" > worker.log 2>&1 &
worker=$!
(cd "$bin" && exec ./ds4-server "${tp[@]}" "${server[@]}" --role coordinator --listen 10.100.168.2 19911 --host 127.0.0.1 --port 19912) > server.log 2>&1 &
coord=$!
stop(){
  kill -TERM "$coord" 2>/dev/null || :
  rssh "$follower" "p=\$(cat $out/worker.pid 2>/dev/null); [[ \$p =~ ^[0-9]+\$ ]] && [[ \$(readlink /proc/\$p/exe) == $bin/ds4 ]] && kill -TERM \$p" || :
  for _ in {1..20}; do kill -0 "$coord" 2>/dev/null || break; sleep .5; done
  kill -KILL "$coord" 2>/dev/null || :
  rssh "$follower" "p=\$(cat $out/worker.pid 2>/dev/null); [[ \$p =~ ^[0-9]+\$ ]] && [[ \$(readlink /proc/\$p/exe) == $bin/ds4 ]] && kill -KILL \$p" || :
  wait "$coord" 2>/dev/null || :; wait "$worker" 2>/dev/null || :
}
trap stop EXIT; trap 'exit 143' TERM HUP INT
t0=$(date +%s)
for ((i = 0; i < 240; i++)); do
  curl -sf --max-time 1 "$url/v1/models" > models.json && break
  kill -0 "$coord" && kill -0 "$worker"
  sleep 1
done
test -s models.json
model=$(python3 -Ic 'import json,sys; d=json.load(open("models.json")); print((d.get("data") or [d])[0]["id"])')
client=(python3 -I "$root/bench_client.py" "$url" "$model")
extra='{"think":false}'
"${client[@]}" probe chat_template_kwargs '{"think":false,"max_tokens":16}' > probe.json
python3 -I - "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys
http = json.load(open("probe.json"))
assert http["status"] == 200, http
json.dump(dict(load_ms=int(sys.argv[1]) * 1000, http=http, pin="ds4 b3f5018"), open("first.json", "w"))
PY
leg(){
  local streams=$1 i=$2
  "${client[@]}" "$streams" chat_template_kwargs "$extra" > "raw-s$streams-$i.json"
  python3 -I - "raw-s$streams-$i.json" "s$streams-$i.json" <<'PY'
import json, sys
http = json.load(open(sys.argv[1]))
assert len(http["requests"]) == 4 and http["tokens"] > 0, http
assert all(r["status"] == 200 and r["text_bytes"] > 0 for r in http["requests"]), http
json.dump(dict(http=http, rank_reductions=None), open(sys.argv[2], "w"))
PY
  rm "raw-s$streams-$i.json"
}
case $mode in
  ds4) plan=(1 4);;
  ds4-batched) plan=(4);;
  ds4-dspark) plan=(1);;
esac
for streams in "${plan[@]}"; do for ((i = 0; i <= repeats; i++)); do leg "$streams" "$i"; done; done
