#!/usr/bin/env bash
# Run from the controller. Batch mode keeps TensorFold resident.
set -euo pipefail
mode=${1:-}; id=${2:-}
[[ "$mode" == batch || "$mode" == prepare || "$mode" == validate || "$mode" == run || "$mode" == resident ]]
[[ "$id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ ]]
d=erllama-tp/exlr8-window-"$id"
h0=gx10-fa8e.local; h1=gx10-e25e.local
here=$(cd "$(dirname "$0")" && pwd)
if [[ "$mode" == prepare || "$mode" == batch ]]; then
    stage_host(){
        local host=$1
        ssh "$host" "mkdir -- $d"
        COPYFILE_DISABLE=1 tar -czf - -C "$here" build_stock.py q4_stock.cpp replay.py resident_guard.py remote.sh launch.sh -C "$here/.." oracle/compare.py oracle/expected.json -C "$here/../../2026-12-03-q4k-expert-placement/replay" kernel.cu -C "$here/../inputs" unpack.py rank0.json rank1.json |
            ssh "$host" "cd $d && tar xzf -"
    }
    stage_host "$h0" & s0=$!
    stage_host "$h1" & s1=$!
    rc=0
    wait "$s0" || rc=1
    wait "$s1" || rc=1
    ((rc==0)) || exit 1
    ssh "$h0" "cd $d && taskset -c 0,1 python3 -I build_stock.py > build.log 2>&1"
    ssh "$h0" "cd $d && cat stock" | ssh "$h1" "cd $d && cat > stock && chmod 755 stock && cp ~/erllama-tp/ab-v110-20261130/replay/layers.tsv ."
    for host in "$h0" "$h1"; do
        ssh "$host" "cd $d && ldd -r ./stock > ldd.log && ! grep -Eq 'not found|undefined symbol' ldd.log && sha256sum stock" >&2
    done
    [[ "$mode" == batch ]] || exit 0
    mode=resident
fi
ssh "$h0" "cd $d && taskset -c 0,1 python3 -I replay.py preflight 0" & p0=$!
ssh "$h1" "cd $d && taskset -c 0,1 python3 -I replay.py preflight 1" & p1=$!
rc=0
wait "$p0" || rc=1
wait "$p1" || rc=1
((rc==0)) || exit 1
[[ "$(ssh "$h0" "cd $d && sha256sum stock")" == "$(ssh "$h1" "cd $d && sha256sum stock")" ]]
[[ "$mode" == run || "$mode" == resident ]] || exit 0
ssh "$h0" "cd $d && flock -n ~/erllama-tp/.exlr8-replay.lock bash remote.sh $mode"
for host in "$h0" "$h1"; do
    ssh "$host" "set -eu; test -s erllama-tp/results/exlr8-window-$id/verified.log; test -f $d/stock; find $d -xdev -depth -delete; cat erllama-tp/results/exlr8-window-$id/archive.sha256"
done
