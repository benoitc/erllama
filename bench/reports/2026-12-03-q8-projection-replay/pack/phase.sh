#!/usr/bin/env bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
job="$HOME/erllama-tp/nvfp4-WQRBsc"
h="$HOME/erllama-tp/ab-v110-20261130/harness"
mode=$1; out=$2; width=${3:-0}
mkdir -p "$out"; cd "$out"
export PATH="$job/bin:$HOME/erllama-tp/otp-28.3.1/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/erllama-tp/nccl/lib:$HOME/erllama-tp/openssl/lib" OMP_NUM_THREADS=2
export ERL_FLAGS="+S 2:2 +SDcpu 1 +SDio 1" ERLLAMA_TP_HOSTS=gx10-fa8e.local,gx10-e25e.local
export ERLLAMA_TP_CHECKOUT=erllama-tp/nvfp4-WQRBsc/engine
export ERLLAMA_TP_NCCL_ENV="NCCL_NET=IB NCCL_IB_HCA==rocep1s0f0 EXPERT_WINDOW_TAG=nvfp4WQRBsc AB_EXPECT_PIN=111f42974868"
export ERLLAMA_TP_GLM=erllama-tp/models/glm53-flash-q4k/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf
export ERLLAMA_TP_GLM_MTP=erllama-tp/models/glm53-flash-q4k/mtp-GLM-5.3-Flash-Q8_0.gguf
export ADMISSION_DIR="$out" TRIAL_CLIENT="$p/client.py" PACK_PHASE="$mode"
export ERLLAMA_TP_MODEL="$ERLLAMA_TP_GLM"
cmd=(taskset -c 0-3 erl -noshell -pa "$job"/engine/_build/test/lib/*/ebin "$job/engine/_build/test/lib/erllama/test" "$h/suite")
nif="$job/engine/_build/test/lib/erllama/priv/erllama_nif.so"
if [[ $mode != stock ]]; then
 for rank in 0 1; do
    extra="LD_PRELOAD=$p/probe.so PACK_NIF=$nif PACK_MODE=$mode PACK_WIDTH=$width PACK_LOG=$p/$mode-r$rank.csv"
    if [[ $mode == map ]]; then extra+=" GGML_CUDA_DISABLE_GRAPHS=1"; fi
    export "ERLLAMA_TP_NCCL_ENV_$rank=$extra"
 done
fi
exec "${cmd[@]}" -pa "$p" -eval 'ok=place_http:run(),halt().'
