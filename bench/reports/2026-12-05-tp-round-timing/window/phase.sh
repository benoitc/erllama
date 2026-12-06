#!/usr/bin/env bash
# One phase of the window: nccl (the two-host suite on TinyLlama) or glm
# (tp_timing on split GLM-5.3-Flash Q4_K with its MTP head).
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
phase=${1:?nccl or glm}; out=${2:?output directory}
checkout=erllama-tp/tp-timing-9e1c7ba
mkdir -p "$out"; cd "$out"
export PATH="$root/bin:$HOME/erllama-tp/otp-28.3.1/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/erllama-tp/nccl/lib:$HOME/erllama-tp/openssl/lib"
export OMP_NUM_THREADS=2 ERL_FLAGS='+S 2:2 +SDcpu 1 +SDio 1'
export ERLLAMA_TP_HOSTS=gx10-fa8e.local,gx10-e25e.local ERLLAMA_TP_CHECKOUT=$checkout
export ERLLAMA_TP_NCCL_ENV="NCCL_NET=IB NCCL_IB_HCA==rocep1s0f0 EXPERT_WINDOW_TAG=$TPT_TAG"
cmd=(taskset -c 0-3 erl -noshell -pa "$HOME/$checkout"/_build/test/lib/*/ebin -pa "$root/beam")
case $phase in
  nccl)
    export ERLLAMA_TP_EXPECT_NET=IB
    mkdir -p ct
    expr='R=ct:run_test([{dir,filename:join(os:getenv("TPT_ROOT"),"beam")},{suite,erllama_tp_nccl_SUITE},{auto_compile,false},{logdir,"ct"}]),io:format("~p~n",[R]),{Ok,0,_}=R,true=Ok>=8'
    ;;
  glm)
    export ERLLAMA_TP_GLM=erllama-tp/models/glm53-flash-q4k/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf
    export ERLLAMA_TP_GLM_MTP=erllama-tp/models/glm53-flash-q4k/mtp-GLM-5.3-Flash-Q8_0.gguf
    export TPT_DIR="$out" TPT_CLIENT="$root/bench_client.py" TPT_REPEATS=${TPT_REPEATS:-4}
    expr='ok=tp_timing:run()'
    ;;
  *) exit 2;;
esac
export TPT_ROOT=$root
exec timeout -k 15 2400 "${cmd[@]}" -eval "$expr,halt()."
