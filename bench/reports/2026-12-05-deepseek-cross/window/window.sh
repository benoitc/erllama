#!/usr/bin/env bash
# The reservation: stops TensorFold once, runs the arms, restores TensorFold.
set -euo pipefail
id=$1; shift
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ && $# -gt 0 ]]
for arm in "$@"; do [[ $arm == ordinary || $arm == dspark || $arm == trace || $arm == ds4 || $arm == ds4-batched || $arm == ds4-dspark ]]; done
job=erllama-tp/ds-cross-20261205; stage="$job/windows/$id"; follower=gx10-e25e.local
[[ $PWD == "$HOME/$stage" ]]
dsp="$HOME/erllama-tp/dspark-serve-0731"; recipe="$HOME/GLM-5.3-Flash-DGX-Sparks-1104"
model=erllama-tp/models/deepseek-v4-flash/dspark-0731
endpoint=http://10.0.11.22:8020
export DSC_TAG="dscross_$id"
# A connection that dies during a network interruption must fail, not hang:
# TensorFold stays down until this script exits.
ssh(){ command ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20 "$@"; }
on_host(){
  if [[ $1 == gx10-fa8e.local ]]; then (cd "$HOME" && bash -c "$2"); else ssh "$@"; fi
}
root=$PWD; out=$root/result; test ! -e "$out"; mkdir "$out"; exec >> "$out/window.log" 2>&1
for host in gx10-fa8e.local "$follower"; do
  # The engine was built on each host from the same sources, so each library
  # is checked against its own recorded digest.
  on_host "$host" "cd $stage && sha256sum --quiet -c controller.sha256 && (cd $dsp && sha256sum --quiet -c candidate-nif.sha256 && cut -d' ' -f1 integrated-source.sha256) && stat -c %s ~/$model/model.gguf" > "$out/build-$host.txt"
  on_host "$host" 'test -z "$(pgrep -x beam.smp || true)"'
done
cmp "$out/build-gx10-fa8e.local.txt" "$out/build-$follower.txt"
# The DSpark head is loaded on rank 0 only.
[[ $(sed -n 2p "$out/build-$follower.txt") == 86720111488 && $(stat -c %s "$HOME/$model/head.gguf") == 12517747808 ]]
docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/deployed.json"; python3 -I "$dsp/harness/deployment.py" deployed "$out/deployed.json"
probe(){ curl --noproxy '*' -fsS --retry 2 --max-time 60 "$endpoint/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Name one planet in one word."}],"temperature":0,"max_tokens":24,"chat_template_kwargs":{"enable_thinking":false}}' > "$1" && python3 -Ic 'import json,sys; assert json.load(open(sys.argv[1]))["choices"][0]["message"]["content"].strip()' "$1"; }
probe "$out/before.json"; idle=0
for ((i=0;i<60;i++)); do
  if curl --noproxy '*' -fsS --max-time 4 "$endpoint/health" > "$out/health.json" && python3 -Ic 'import json,sys; r=json.load(open(sys.argv[1]))["live"]; sys.exit(bool(r["connections"] or r["waiting"]))' "$out/health.json"; then idle=$((idle+1)); else idle=0; fi
  (( idle<3 )) || break; sleep 3
done
(( idle>=3 )) || exit 75
finish(){
  rc=$?;trap - EXIT TERM HUP INT;set +e
  python3 -I "$root/ranks.py" stop "$DSC_TAG" && ssh "$follower" "cd $stage && python3 -I ranks.py stop $DSC_TAG" || rc=1
  nsys shutdown --session=erllama_tp0 --kill sigkill > /dev/null 2>&1
  pkill -u "$USER" -x ds4-server; ssh "$follower" 'pkill -u "$USER" -x ds4'
  ssh "$follower" 'nsys shutdown --session=erllama_tp1 --kill sigkill > /dev/null 2>&1'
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
  for host in gx10-fa8e.local "$follower"; do on_host "$host" 'test -z "$(pgrep -x beam.smp || pgrep -x ds4 || pgrep -x ds4-server || true)"' || rc=1; done
  echo "$rc" > "$out/exit";date -u > "$out/ended"
  # Raw results and scripts go in the archive; the Nsight captures stay in the stage directory.
  dest="erllama-tp/results/ds-cross-$id"; mkdir "$HOME/$dest" || exit 1
  cd "$root"; cp controller.sha256 "$out/"
  (cd "$out" && find . -type f ! -name window.log ! -name SHA256SUMS ! -name '*.nsys-rep' ! -name '*.sqlite' ! -path './*/http-state/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum --quiet -c SHA256SUMS && tar --exclude=./window.log --exclude='*.nsys-rep' --exclude='*.sqlite' --exclude='http-state' -czf "$HOME/$dest/results.tgz" .) || exit 1
  (cd "$HOME/$dest" && sha256sum results.tgz > archive.sha256 && sha256sum --quiet -c archive.sha256) || exit 1
  ssh "$follower" "mkdir $dest" && tar -C "$HOME/$dest" -cf - archive.sha256 results.tgz | ssh "$follower" "cd $dest && tar xf - && sha256sum --quiet -c archive.sha256" || exit 1
  exit "$rc"
}
trap finish EXIT;trap 'exit 143' TERM HUP INT
date -u > "$out/started"; (cd "$recipe" && ./stop.sh)

run(){
  local arm=$1 target="$out/$1" rc=0
  mkdir -p "$target"; ssh "$follower" "mkdir -p $stage/result/$arm"; date -u "+%FT%TZ $arm" >> "$out/phases"
  for host in gx10-fa8e.local "$follower"; do
    on_host "$host" "grep -E '^(MemAvailable|MemFree|Cached):' /proc/meminfo; uptime" > "$target/host-$host.txt" || true
  done
  if [[ $arm == trace ]]; then
    bash "$root/trace.sh" "$target" "$follower" > "$target/trace.log" 2>&1 || rc=$?
  elif [[ $arm == ds4* ]]; then
    timeout -k 15 720 bash "$root/ds4.sh" "$arm" "$target" "$follower" > "$target/controller.log" 2>&1 || rc=$?
  else
    bash "$root/phase.sh" "$arm" "$target" > "$target/controller.log" 2>&1 || rc=$?
  fi
  echo "$rc" > "$target/exit"
  # A failed arm must not leave its ranks for the next one.
  python3 -I "$root/ranks.py" stop "$DSC_TAG"; ssh "$follower" "cd $stage && python3 -I ranks.py stop $DSC_TAG"
  pkill -u "$USER" -x ds4-server || true; ssh "$follower" 'pkill -u "$USER" -x ds4 || true'
  return "$rc"
}
# The first arm decides whether the window is usable. Later arms are recorded and skipped on failure.
first=$1; shift
run "$first"
for arm in "$@"; do run "$arm" || echo "$arm" >> "$out/failed-arms"; done
python3 -I summary.py "$out" > "$out/summary.json"
test ! -e "$out/failed-arms"
