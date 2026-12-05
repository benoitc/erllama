#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:?ordinary, dspark or trace}; out=${2:?output directory}
[[ $mode == ordinary || $mode == dspark || $mode == trace ]]
dsp="$HOME/erllama-tp/dspark-serve-0731"
mkdir -p "$out"; cd "$out"
export DSC_MODE=$mode DSC_DIR=$out DSC_CLIENT="$root/bench_client.py" DSC_REPEATS=${DSC_REPEATS:-3}
export DSC_HEAD=erllama-tp/models/deepseek-v4-flash/dspark-0731/head.gguf
export ERL_FLAGS="+S 2:2 +SDcpu 1 +SDio 1" OMP_NUM_THREADS=2
export LD_LIBRARY_PATH="$HOME/erllama-tp/nccl/lib:$HOME/erllama-tp/openssl/lib"
export PATH="$HOME/erllama-tp/results/2026-11-29-final-parity-CtBc6u/bin:$HOME/erllama-tp/otp-28.3.1/bin:$PATH"
export ERLLAMA_TP_CHECKOUT="erllama-tp/dspark-serve-0731/engine"
export ERLLAMA_TP_MODEL=erllama-tp/models/deepseek-v4-flash/dspark-0731/model.gguf
export ERLLAMA_TP_HOSTS=gx10-fa8e.local,gx10-e25e.local
export ERLLAMA_TP_NCCL_ENV="NCCL_NET=IB NCCL_IB_HCA==rocep1s0f0 EXPERT_WINDOW_TAG=$DSC_TAG AB_EXPECT_PIN=v1.1.0"
exec timeout -k 15 1500 taskset -c 0-3 erl -noshell \
  -pa "$dsp"/engine/_build/test/lib/*/ebin "$dsp/harness/suite" -pa "$root/beam" \
  -eval 'ok=ds_cross:run(),halt().'
