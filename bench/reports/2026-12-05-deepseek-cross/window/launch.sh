#!/usr/bin/env bash
set -euo pipefail
mode=${1:?prepare or run}; id=${2:?unique run id}; [[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ ]]
here=$(cd "$(dirname "$0")" && pwd)
job=erllama-tp/ds-cross-20261205; stage="$job/windows/$id"; host0=gx10-fa8e.local; host1=gx10-e25e.local
if [[ $mode == prepare ]]; then
  for host in "$host0" "$host1"; do
    ssh "$host" "mkdir -p $job/windows && mkdir $stage && mkdir $stage/beam"
    COPYFILE_DISABLE=1 tar -czf - -C "$here" ds_cross.erl bench_client.py phase.sh trace.sh ds4.sh window.sh ranks.py summary.py | \
      ssh "$host" "cd $stage && tar xzf - && ERL_FLAGS='+S 2:2 +SDcpu 1 +SDio 1' taskset -c 0-3 ~/erllama-tp/otp-28.3.1/bin/erlc -W0 -pa ~/erllama-tp/dspark-serve-0731/harness/suite -o beam ds_cross.erl && sha256sum *.erl *.py *.sh beam/* > controller.sha256"
  done
elif [[ $mode == run ]]; then
  shift 2; (( $# > 0 )) || set -- ordinary dspark trace
  repeats=${DSC_REPEATS:-3}; [[ $repeats =~ ^[1-9]$ ]]
  # Detached from this connection: a dropped session must not stop the window.
  ssh "$host0" "cd $stage && DSC_REPEATS=$repeats nohup setsid flock --close -n ~/erllama-tp/.serving-window.lock bash window.sh $id $* > launch.log 2>&1 < /dev/null & echo started"
else exit 2; fi
