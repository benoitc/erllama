#!/usr/bin/env bash
# One traced run: the rank nodes start under `nsys launch`, and two seconds of
# GPU activity are captured on both ranks during the four-user leg, then
# during the one-user leg.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == capture ]]; then
  rank=$2; base=$3
  mkdir -p "$(dirname "$base")"
  taskset -c 0-3 nsys start --session="erllama_tp$rank" --sample=none --cpuctxsw=none --output="$base-r$rank"
  sleep 2
  taskset -c 0-3 nsys stop --session="erllama_tp$rank"
  exit
fi
out=${1:?output directory}; follower=${2:?follower host}
mkdir -p "$out"
export ERLLAMA_TP_NSYS=1
bash "$root/phase.sh" trace "$out" > "$out/controller.log" 2>&1 & controller=$!
for streams in 4 1; do
  for ((i = 0; i < 900; i++)); do
    [[ -s $out/ready-s$streams ]] && break
    kill -0 "$controller" 2>/dev/null || { wait "$controller"; exit 1; }
    sleep 1
  done
  [[ -s $out/ready-s$streams ]]
  sleep 6
  bash "$root/trace.sh" capture 0 "$out/trace-s$streams" > "$out/capture-s$streams-r0.log" 2>&1 & left=$!
  command ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$follower" \
    "bash $root/trace.sh capture 1 $out/trace-s$streams" > "$out/capture-s$streams-r1.log" 2>&1 & right=$!
  wait "$left" || echo "capture s$streams rank 0 failed" >> "$out/capture-failed"
  wait "$right" || echo "capture s$streams rank 1 failed" >> "$out/capture-failed"
done
wait "$controller"
test ! -e "$out/capture-failed"
