#!/usr/bin/env bash
# bash launch.sh build CHECKOUT    build commit 9e1c7ba on both hosts (no GPU)
# bash launch.sh prepare ID        copy and compile the harness on both hosts (no GPU)
# bash launch.sh run ID [nccl] [glm]   the window, detached from this connection
set -euo pipefail
mode=${1:?build, prepare or run}
here=$(cd "$(dirname "$0")" && pwd)
job=erllama-tp/tp-timing-9e1c7ba; host0=gx10-fa8e.local; host1=gx10-e25e.local
if [[ $mode == build ]]; then
  checkout=${2:?a git checkout holding commit 9e1c7ba}
  for host in "$host0" "$host1"; do
    ssh "$host" "mkdir $job"
    git -C "$checkout" archive --format=tar 9e1c7ba | ssh "$host" "cd $job && tar xf -"
    # Low job count: TensorFold keeps serving during the build, and its memory
    # guard stops it under 2.5 GiB available on gx10-fa8e.
    ssh "$host" "cd $job && T=\$HOME/erllama-tp && PATH=\$T/otp-28.3.1/bin:/usr/local/cuda/bin:\$PATH \
      ERLLAMA_OPTS=\"-DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DNCCL_ROOT=\$T/nccl\" \
      ERLLAMA_BUILDOPTS=-j4 nohup sh -c 'nice -n 10 \$HOME/erllama-tp/rebar3 as test compile; echo rc=\$?' > build.log 2>&1 < /dev/null & echo build started on $host"
  done
  exit 0
fi
id=${2:?unique run id}; [[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$ ]]
stage="$job/windows/$id"
if [[ $mode == prepare ]]; then
  for host in "$host0" "$host1"; do
    ssh "$host" "mkdir -p $job/windows $job/rank-logs && mkdir $stage && mkdir $stage/beam"
    COPYFILE_DISABLE=1 tar -czf - -C "$here" tp_timing.erl erllama_tp_hosts.erl bench_client.py phase.sh window.sh ranks.py summary.py rank-stderr bin/ssh | \
      ssh "$host" "cd $stage && tar xzf - && cp rank-stderr ~/$job/rank-stderr && t=~/$job/apps/erllama/test && ERL_FLAGS='+S 2:2 +SDcpu 1 +SDio 1' taskset -c 0-3 ~/erllama-tp/otp-28.3.1/bin/erlc +export_all -W0 -I ~/$job/apps/erllama/include -pa ~/$job/_build/test/lib/erllama/ebin -o beam tp_timing.erl \$t/erllama_tp_*.erl && ERL_FLAGS= taskset -c 0-3 ~/erllama-tp/otp-28.3.1/bin/erlc +export_all -W0 -o beam erllama_tp_hosts.erl && sha256sum ~/$job/rank-stderr *.erl *.py *.sh bin/ssh beam/* > controller.sha256 && ls beam | wc -l"
  done
elif [[ $mode == run ]]; then
  shift 2; (( $# > 0 )) || set -- nccl glm
  repeats=${TPT_REPEATS:-4}; [[ $repeats =~ ^[1-9]$ ]]
  ssh "$host0" "cd $stage && TPT_REPEATS=$repeats nohup setsid flock --close -n ~/erllama-tp/.serving-window.lock bash window.sh $id $* > launch.log 2>&1 < /dev/null & echo started"
else exit 2; fi
