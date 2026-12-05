#!/usr/bin/env bash
set -euo pipefail
id=$1; scope=$2
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ && ( $scope == full || $scope == pilot || $scope == speed ) ]]
width=${ERLLAMA_EXLR8_WIDTH:-3}; [[ $width == 3 || $width == 4 ]]
native=${K3_NATIVE:-native}; [[ $native == native || ($native == native-sha2 && $width == 4) ]]
extra_arms=${K3_EXTRA_ARMS:-}; [[ $extra_arms =~ ^((timed-busy|timed-two)( |$))*$ ]]
export ERLLAMA_EXLR8_WIDTH=$width K3_NATIVE=$native
base=erllama-tp/k${width}-serving-20261204; stage="$base/windows/$id"; follower=gx10-e25e.local
[[ $PWD == "$HOME/$stage" ]]; h="$HOME/erllama-tp/ab-v110-20261130/harness"; recipe="$HOME/GLM-5.3-Flash-DGX-Sparks-1104"
# A connection that dies during a network interruption must fail, not hang:
# TensorFold stays down until this script exits.
ssh(){ command ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20 "$@"; }
on_host(){
  if [[ $1 == gx10-fa8e.local ]]; then (cd "$HOME" && bash -c "$2"); else ssh "$@"; fi
}
root=$PWD; out=$root/result; test ! -e "$out"; mkdir "$out"; exec >> "$out/window.log" 2>&1
export K3_WINDOW_ID="k${width}_$id"
candidate=$base/runtime; stock=$candidate
endpoint=http://10.0.11.22:8020
[[ -d offline ]] || taskset -c 0-3 python3 -I replay_receipts.py
if [[ $width == 3 ]]; then python3 -I control.py offline offline; fi
# Require the offline checks to belong to the plugin actually used in this window.
for host in gx10-fa8e.local "$follower"; do
   on_host "$host" "cd $stage && sha256sum --quiet -c controller.sha256 && test -s ~/$candidate/_build/test/lib/erllama/priv/erllama_nif.so && sha256sum ~/$candidate/_build/test/lib/erllama/priv/erllama_nif.so ~/$base/$native/liberllama_k3.so && ldd ~/$base/$native/liberllama_k3.so | tee /dev/stderr | (! grep 'not found')" > "$out/build-$host.txt"
done
cmp "$out/build-gx10-fa8e.local.txt" "$out/build-$follower.txt"
read -r plugin _ < offline/plugin.sha256
[[ $plugin =~ ^[a-f0-9]{64}$ && $plugin == "$(tail -1 "$out/build-gx10-fa8e.local.txt" | cut -d ' ' -f1)" ]]
for arm in pilot $( [[ $scope != pilot ]] && echo full || true ); do
  taskset -c 0-3 python3 -I control.py readiness "$arm" 0 > "$out/$arm-r0.id"
  ssh "$follower" "cd $stage && ERLLAMA_EXLR8_WIDTH=$width K3_NATIVE=$native taskset -c 0-3 python3 -I control.py readiness $arm 1" > "$out/$arm-r1.id"
  cmp "$out/$arm-r"{0,1}.id
done
sha256sum "$HOME/erllama-tp/nvfp4-WQRBsc/final-dec03/quality_set.json" | grep -q '^6fa7e227d33c555782ba222a89f061d4299d9a95126ce7316096bca0d75678e0 '
sha256sum bench_client.py | grep -q '^749d679fab050d28e19954a6e202df33cb8260f9d1af2e9485d351e6421e8b38 '
if [[ $width == 4 ]]; then
  python3 -I k4_oracle.py verify 0
  ssh "$follower" "cd $stage && K3_NATIVE=$native python3 -I k4_oracle.py verify 1"
fi
for host in gx10-fa8e.local "$follower"; do on_host "$host" 'test -z "$(pgrep -x beam.smp || true)"'; done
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
  python3 -I "$root/cleanup.py" "$K3_WINDOW_ID" && ssh "$follower" "cd $stage && python3 -I cleanup.py $K3_WINDOW_ID" || rc=1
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
  # Include raw results (and failures), immutable scripts, manifests and offline gates. Exclude live append-only window.log from its own archive.
  dest="erllama-tp/results/k${width}-serving-$id"; mkdir "$HOME/$dest" || exit 1
  cd "$root"; cp controller.sha256 "$out/"; cp -R offline "$out/"; (cd "$out" && find . -type f ! -name window.log ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum --quiet -c SHA256SUMS && tar --exclude=./window.log -czf "$HOME/$dest/results.tgz" .) || exit 1
  (cd "$HOME/$dest" && sha256sum results.tgz > archive.sha256 && sha256sum --quiet -c archive.sha256) || exit 1
  ssh "$follower" "mkdir $dest" && tar -C "$HOME/$dest" -cf - archive.sha256 results.tgz | ssh "$follower" "cd $dest && tar xf - && sha256sum --quiet -c archive.sha256 && mkdir verify && tar xzf results.tgz -C verify && cd verify && sha256sum --quiet -c SHA256SUMS" || exit 1
  exit "$rc"
}
trap finish EXIT;trap 'exit 143' TERM HUP INT
date -u > "$out/started"; (cd "$recipe" && ./stop.sh)
if [[ $width == 4 ]]; then
  date -u "+%FT%TZ pilot linked-oracles" >> "$out/phases"
  taskset -c 0-3 python3 -I k4_oracle.py run 0 > offline/plugin-r0.csv &
  p0=$!
  ssh "$follower" "cd $stage && K3_NATIVE=$native taskset -c 0-3 python3 -I k4_oracle.py run 1" > offline/plugin-r1.csv &
  p1=$!
  rc=0; wait "$p0" || rc=1; wait "$p1" || rc=1; (( rc==0 )) || exit 1
  (cd offline && sha256sum plugin-r{0,1}.csv >> SHA256SUMS)
  python3 -I control.py offline offline
fi

run(){
  local arm=$1 phase=$2 name=${3:-$2} rel="$stage/result/$1/${3:-$2}"; local target="$HOME/$rel" rc=0 readrc=0
  mkdir -p "$target"; ssh "$follower" "mkdir -p $rel"; date -u "+%FT%TZ $arm $name" >> "$out/phases"
  # Host memory state before each load: fragmentation lowers usable bandwidth.
  for host in gx10-fa8e.local "$follower"; do
    on_host "$host" "grep -E '^(MemAvailable|MemFree|Cached|AnonHugePages):' /proc/meminfo; cat /sys/kernel/mm/transparent_hugepage/enabled; uptime" > "$target/host-$host.txt" || true
  done
  bash "$root/phase.sh" "$arm" "$phase" "$target" "$candidate" > "$target/controller.log" 2>&1 || rc=$?
  if [[ $arm != stock ]]; then ssh "$follower" "cat $rel/rank1.csv" > "$target/rank1.csv" || readrc=$?; fi
  echo "$rc" > "$target/exit"; (( rc==0 && readrc==0 )) || return 1
  python3 -I "$root/control.py" dispatch "$arm" "$phase" "$target" > "$target/dispatch.json"
}
if [[ $scope == speed ]]; then
  # Throughput first: the gates here prove the candidate ran every forward
  # (shapes, dispatch counters, reductions). The state and quality gates of the
  # full scope are still required before a format is adopted.
  run stock shapes; run full shapes; run full smoke
  run stock timed; run full timed
  legs=(stock/timed full/timed)
  for extra in $extra_arms; do
    if run full "$extra"; then legs+=("full/$extra"); else echo "optional arm $extra failed"; fi
  done
  python3 -I checks.py http "$out" "${legs[@]}" > "$out/matched-http.json"
  exit 0
fi
run stock smoke; run pilot shapes; run pilot smoke;
python3 -I - "$out" <<'PYKEY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
a, b = [json.loads((root / arm / "smoke/cache-key.json").read_bytes()) for arm in ("stock", "pilot")]
assert all(a[k] == b[k] for k in ("fingerprint", "quant_type")), (a, b)
assert a["ctx_params_hash"] != b["ctx_params_hash"], "cache namespaces collide"
PYKEY
run pilot cache
[[ $scope == full ]] || exit 0
for arm in stock full; do
  run "$arm" shapes; if [[ $arm == full ]]; then
    run full smoke
    for other in stock pilot; do ! cmp -s "$out/$other/smoke/cache-key.json" "$out/full/smoke/cache-key.json" || { echo "cache key collision with $other"; exit 1; }; done
  fi
  run "$arm" cache
  run "$arm" fixed fixed-1; run "$arm" fixed fixed-2; python3 -I control.py fixed "$out/$arm" > "$out/$arm/fixed.out"
  run "$arm" quality
  # The checkpoint regression compares greedy continuations only where the
  # lead is clear, so its verdict depends on the sampled text. A failure is
  # recorded and fails the window at the end, after the other evidence.
  run "$arm" correctness || echo "$arm" >> "$out/correctness-failed"
done
mkdir "$out/quality-comparison"; python3 -I checks.py quality "$out" "$out/quality-comparison"
run stock timed; run full timed; python3 -I checks.py http "$out" > "$out/matched-http.json"
test ! -e "$out/correctness-failed"
