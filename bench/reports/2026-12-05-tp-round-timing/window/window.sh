#!/usr/bin/env bash
# The reservation: stops TensorFold once, runs the phases, restores TensorFold.
set -euo pipefail
id=$1; shift
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ && $# -gt 0 ]]
for p in "$@"; do [[ $p == nccl || $p == glm ]]; done
job=erllama-tp/tp-timing-9e1c7ba; stage="$job/windows/$id"; follower=gx10-e25e.local
[[ $PWD == "$HOME/$stage" ]]
h="$HOME/erllama-tp/ab-v110-20261130/harness"; recipe="$HOME/GLM-5.3-Flash-DGX-Sparks-1104"
endpoint=http://10.0.11.22:8020
export TPT_TAG="tptiming_$id"
# A connection that dies during a network interruption must fail, not hang:
# TensorFold stays down until this script exits.
ssh(){ command ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20 "$@"; }
on_host(){
  if [[ $1 == gx10-fa8e.local ]]; then (cd "$HOME" && bash -c "$2"); else ssh "$@"; fi
}
root=$PWD; out=$root/result; test ! -e "$out"; mkdir "$out"; exec >> "$out/window.log" 2>&1
for host in gx10-fa8e.local "$follower"; do
  on_host "$host" "cd $stage && sha256sum --quiet -c controller.sha256 && grep -q '^rc=0' ~/$job/build.log && test -s ~/$job/_build/test/lib/erllama/priv/erllama_nif.so && cd ~/$job && sha256sum apps/erllama/c_src/*.c apps/erllama/c_src/*.cpp apps/erllama/c_src/*.h apps/erllama/src/*.erl | sha256sum" > "$out/build-$host.txt"
  on_host "$host" 'test -z "$(pgrep -x beam.smp || true)"'
  on_host "$host" "timedatectl show -p NTPSynchronized; chronyc tracking 2>/dev/null || true" > "$out/clock-$host.txt" || true
done
cmp "$out/build-gx10-fa8e.local.txt" "$out/build-$follower.txt"
docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/deployed.json"; python3 -I "$h/deployment.py" deployed "$out/deployed.json"
probe(){ curl --noproxy '*' -fsS --retry 2 --max-time 60 "$endpoint/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Name one planet in one word."}],"temperature":0,"max_tokens":24,"chat_template_kwargs":{"enable_thinking":false}}' > "$1" && python3 -Ic 'import json,sys; assert json.load(open(sys.argv[1]))["choices"][0]["message"]["content"].strip()' "$1"; }
probe "$out/before.json"; idle=0
for ((i=0;i<60;i++)); do
  if curl --noproxy '*' -fsS --max-time 4 "$endpoint/health" > "$out/health.json" && python3 -Ic 'import json,sys; r=json.load(open(sys.argv[1]))["live"]; sys.exit(bool(r["connections"] or r["waiting"]))' "$out/health.json"; then idle=$((idle+1)); else idle=0; fi
  (( idle<3 )) || break; sleep 3
done
(( idle>=3 )) || exit 75
finish(){
  rc=$?;trap - EXIT TERM HUP INT;set +e
  python3 -I "$root/ranks.py" stop "$TPT_TAG" && ssh "$follower" "cd $stage && python3 -I ranks.py stop $TPT_TAG" || rc=1
  # GB10 can release a rank's unified memory after its VM has exited.
  for ((i=0;i<60;i++)); do
    ready=1
    for host in gx10-fa8e.local "$follower"; do
      on_host "$host" "awk '/^MemAvailable:/ {exit (\$2 < 104857600)}' /proc/meminfo" || ready=0
    done
    (( ready )) && break
    sleep 3
  done
  if ! (cd "$recipe" && ./start.sh) > "$out/restore.log" 2>&1; then
    if grep -Fq '[E_MEMORY]' "$out/restore.log"; then
      sleep 12
      (cd "$recipe" && ./start.sh) > "$out/restore-retry.log" 2>&1 || rc=1
    else
      rc=1
    fi
  fi
  docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/after-cmd.json" && cmp "$out/deployed.json" "$out/after-cmd.json" && probe "$out/after.json" || rc=1
  for host in gx10-fa8e.local "$follower"; do on_host "$host" 'test -z "$(pgrep -x beam.smp || true)"' || rc=1; done
  echo "$rc" > "$out/exit";date -u > "$out/ended"
  dest="erllama-tp/results/tp-timing-$id"; mkdir "$HOME/$dest" || exit 1
  cd "$root"; cp controller.sha256 "$out/"
  (cd "$out" && find . -type f ! -name window.log ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum --quiet -c SHA256SUMS && tar --exclude=./window.log -czf "$HOME/$dest/results.tgz" .) || exit 1
  (cd "$HOME/$dest" && sha256sum results.tgz > archive.sha256 && sha256sum --quiet -c archive.sha256) || exit 1
  ssh "$follower" "mkdir $dest" && tar -C "$HOME/$dest" -cf - archive.sha256 results.tgz | ssh "$follower" "cd $dest && tar xf - && sha256sum --quiet -c archive.sha256" || exit 1
  exit "$rc"
}
trap finish EXIT;trap 'exit 143' TERM HUP INT
date -u > "$out/started"; (cd "$recipe" && ./stop.sh)

run(){
  local phase=$1 target="$out/$1" rc=0
  mkdir -p "$target"; date -u "+%FT%TZ $phase" >> "$out/phases"
  for host in gx10-fa8e.local "$follower"; do
    on_host "$host" "grep -E '^(MemAvailable|MemFree|Cached):' /proc/meminfo; uptime" > "$target/host-$host.txt" || true
  done
  bash "$root/phase.sh" "$phase" "$target" > "$target/controller.log" 2>&1 || rc=$?
  echo "$rc" > "$target/exit"
  # A failed phase must not leave its ranks for the next one.
  python3 -I "$root/ranks.py" stop "$TPT_TAG"; ssh "$follower" "cd $stage && python3 -I ranks.py stop $TPT_TAG"
  return "$rc"
}
# Every phase runs; a failed one is recorded and fails the window at the end.
for p in "$@"; do run "$p" || echo "$p" >> "$out/failed-phases"; done
date -u "+%FT%TZ done" >> "$out/phases"
[[ ! -d "$out/glm" ]] || python3 -I summary.py "$out/glm" > "$out/summary.txt" || echo summary >> "$out/failed-phases"
test ! -e "$out/failed-phases"
