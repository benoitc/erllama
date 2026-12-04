#!/usr/bin/env bash
set -euo pipefail
mode=${1:-run}
[[ "$mode" == run || "$mode" == resident ]]
resident=0
[[ "$mode" != resident ]] || resident=1
job=$PWD; name=${PWD##*/}
[[ "$name" =~ ^exlr8-window-[a-zA-Z0-9_-]+$ ]]
host=gx10-e25e.local
follower="erllama-tp/$name"
recipe="$HOME/GLM-5.3-Flash-DGX-Sparks-1104"
h="$HOME/erllama-tp/ab-v110-20261130/harness"
ep=http://10.0.11.22:8020
out="$job/receipts"
mkdir "$out"
exec >> "$out/window.log" 2>&1
docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/deployed.json"
python3 -I "$h/deployment.py" deployed "$out/deployed.json"
test -z "$(pgrep -x beam.smp || true)"
ssh "$host" 'test -z "$(pgrep -x beam.smp || true)"'
wait_idle(){
idle=0
for ((i=0;i<60;i++)); do
    if curl -fsS --max-time 4 "$ep/health" > "$out/health.json" && python3 -Ic 'import json,sys;s=json.load(open(sys.argv[1]))["live"];sys.exit(s["connections"]!=0 or s["waiting"]!=0)' "$out/health.json"; then
        idle=$((idle+1))
    else idle=0
    fi
    ((idle<3)) || break
    sleep 3
done
((idle>=3))
}
probe(){
    curl -fsS --noproxy '*' --retry 2 --max-time 60 "$ep/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Name one planet in one word."}],"temperature":0,"max_tokens":24,"chat_template_kwargs":{"enable_thinking":false}}' > "$1" &&
        python3 -Ic 'import json,sys;s=json.load(open(sys.argv[1]))["choices"][0]["message"]["content"];assert s.strip();print(s)' "$1"
}
wait_idle

phase(){
    # Debian timeout creates a process group. Only the recorded job may be signalled.
    local which=$1;shift
    local env_prefix=
    if ((resident)); then env_prefix=EXLR8_RESIDENT=1; fi
    local widths="$*" rc=0
    timeout -k 10 900 taskset -c 0-3 env $env_prefix python3 -I replay.py "$which" 0 "$@" > "$out/$which-r0.log" 2>&1 & lead_pid=$!
    ssh "$host" "cd $follower; timeout -k 10 900 taskset -c 0-3 env $env_prefix python3 -I replay.py $which 1 $widths > result/$which.log 2>&1 & p=\$!; echo \$p > phase.pid; wait \$p; rc=\$?; rm -f phase.pid; exit \$rc" & ssh_pid=$!
    wait "$lead_pid" || rc=1
    wait "$ssh_pid" || rc=1
    lead_pid=
    return "$rc"
}

archive(){
    # Gather both ranks only after deployment restoration; retain failures for diagnosis.
    local stage="$job/archive-data"
    mkdir -p "$stage/result-r1"
    ssh "$host" "cd $follower/result && tar czf - ." | tar -C "$stage/result-r1" -xzf -
    cp -R "$job/result" "$stage/result-r0"
    cp -R "$out" "$stage/receipts"
    local dest="$HOME/erllama-tp/results/$name" rel="erllama-tp/results/$name"
    mkdir "$dest"
    local items=(replay.py resident_guard.py remote.sh launch.sh stock build.log ldd.log kernel.cu q4_stock.cpp build_stock.py layers.tsv rank0.json rank1.json unpack.py)
    cp "${items[@]}" "$stage/"
    cp -R oracle "$stage/"
    (cd "$stage"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS; tar -czf "$dest/evidence.tgz" .)
    (cd "$dest"; sha256sum evidence.tgz > archive.sha256)
    ssh "$host" "mkdir $rel"
    tar -C "$dest" -cf - archive.sha256 evidence.tgz | ssh "$host" "cd $rel && tar xf -"
    for where in local remote; do
        local verify='sha256sum -c archive.sha256 && mkdir verify && tar xzf evidence.tgz -C verify && (cd verify && sha256sum -c SHA256SUMS > ../verified.log) && rm -r verify'
        if [[ "$where" == local ]]; then (cd "$dest"; bash -eu -c "$verify"); else ssh "$host" "cd $rel && $verify"; fi
    done
    cat "$dest/archive.sha256"
}

finish(){
    rc=$?
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n "${lead_pid:-}" ]]; then kill -TERM "$lead_pid" 2>/dev/null; wait "$lead_pid" 2>/dev/null; fi
    ssh "$host" "cd $follower; if test -s phase.pid; then p=\$(cat phase.pid); if [[ \$p =~ ^[0-9]+$ ]] && test \"\$(readlink /proc/\$p/cwd)\" = \"\$PWD\" && test \"\$(cat /proc/\$p/comm)\" = timeout; then kill -TERM \$p; fi; fi"
    if (( !resident )); then
        cd "$recipe" && ./start.sh > "$out/restoration.log" 2>&1 || rc=1
    fi
    docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/restored-cmd.json" && cmp "$out/deployed.json" "$out/restored-cmd.json" || rc=1
    if ((resident)); then
        wait_idle || rc=1
        if [[ -n "${watch_pid:-}" ]]; then kill "$watch_pid"; wait "$watch_pid"; fi
    fi
    if [[ "${idle:-0}" -ge 3 ]] || ((!resident)); then probe "$out/restored.json" || rc=1; fi
    test -z "$(pgrep -x beam.smp || true)" && ssh "$host" 'test -z "$(pgrep -x beam.smp || true)"' || rc=1
    date -u > "$out/ended"
    echo "$rc" > "$out/exit"
    cd "$job" || exit 1
    set -e
    archive
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' HUP TERM INT
date -u > "$out/started"
if ((resident)); then
    probe "$out/before.json"
    wait_idle
    python3 -I resident_guard.py --watch "$out/activity.jsonl" & watch_pid=$!
else
    (cd "$recipe" && ./stop.sh)
fi
phase check
mkdir result-r1-tmp
ssh "$host" "cd $follower && cat result/exactness.json" > result-r1-tmp/exactness.json
ln -s result result-r0
ln -s result-r1-tmp result-r1
widths=$(python3 -I replay.py common)
if [[ -n "$widths" ]]; then
    [[ "$widths" =~ ^[234]([\ ][234])*$ ]]
    read -r -a enabled <<< "$widths"
    phase time --widths "${enabled[@]}"
    ssh "$host" "cd $follower && cat result/times.json" > result-r1-tmp/times.json
fi
python3 -I replay.py decision > "$out/decision.json"
rm result-r1
