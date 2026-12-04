#!/usr/bin/env bash
set -euo pipefail
mode=${1:?prepare or run}; id=${2:?unique run id}; [[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ ]]
here=$(cd "$(dirname "$0")" && pwd); report=$(cd "$here/../.." && pwd); repo=$(cd "$report/../.." && pwd)
width=${ERLLAMA_EXLR8_WIDTH:-3}; [[ $width == 3 || $width == 4 ]]
base=erllama-tp/k${width}-serving-20261204; stage="$base/windows/$id"; host0=gx10-fa8e.local; host1=gx10-e25e.local
if [[ $mode == prepare ]]; then
  for host in "$host0" "$host1"; do
    ssh "$host" "mkdir -p $base/windows && mkdir $stage && mkdir $stage/beam"
    COPYFILE_DISABLE=1 tar -czf - -C "$here" stage_quality.py replay_receipts.py k4_oracle.py k4-expected.json k4-expected-sha2.json control.py k3_probe.erl launch.sh phase.sh window.sh checks.py cleanup.py README.md \
        -C "$here/fixtures" nv_matched.erl bench_client.py nv_quality.erl compare_rows.py nv_smoke.erl place_http.erl \
        -C "$report/2026-12-03-expert-formats/inputs" rank0.json rank1.json \
        -C "$repo/apps/erllama/test" erllama_tp_mtp_SUITE.erl erllama_tp_mtp_bench.erl erllama_tp_mtp_sched.erl | \
          ssh "$host" "cd $stage && tar xzf - && mv rank0.json inputs-r0.json && mv rank1.json inputs-r1.json && python3 -I stage_quality.py && ERL_FLAGS='+S 2:2 +SDcpu 1 +SDio 1' taskset -c 0-3 ~/erllama-tp/otp-28.3.1/bin/erlc +export_all -W0 -o beam *.erl && sha256sum *.erl *.py *.sh *.json beam/* > controller.sha256"
  done
elif [[ $mode == run ]]; then
  scope=${3:?pilot, full or speed}; [[ $scope == full || $scope == pilot || $scope == speed ]]
  native=${K3_NATIVE:-native}; [[ $native == native || $native == native-sha2 ]]
  extra=${K3_EXTRA_ARMS:-}; [[ $extra =~ ^((timed-busy|timed-two)( |$))*$ ]]
  repeats=${TRIAL_REPEATS:-5}; [[ $repeats =~ ^[1-9][0-9]?$ ]]
  # The caller stages independently produced, checksum-verified receipts here first.
  ssh "$host0" "cd $stage && ERLLAMA_EXLR8_WIDTH=$width K3_NATIVE=$native K3_EXTRA_ARMS='$extra' TRIAL_REPEATS=$repeats flock --close -n ~/erllama-tp/.serving-window.lock bash window.sh $id $scope"
else exit 2; fi
