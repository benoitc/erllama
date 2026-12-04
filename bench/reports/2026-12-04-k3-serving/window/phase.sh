#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
arm=$1; phase=$2; out=$3; checkout=$4
[[ $arm == stock || $arm == pilot || $arm == full ]]
[[ $checkout =~ ^erllama-tp/[a-zA-Z0-9._/-]+$ && $checkout != *..* ]]
old="$HOME/erllama-tp/nvfp4-WQRBsc"; harness="$HOME/erllama-tp/ab-v110-20261130/harness"
mkdir -p "$out"; cd "$out"
export PATH="$old/bin:$HOME/erllama-tp/otp-28.3.1/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/erllama-tp/nccl/lib:$HOME/erllama-tp/openssl/lib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ERL_FLAGS='+S 2:2 +SDcpu 1 +SDio 1'
export ERLLAMA_TP_HOSTS=gx10-fa8e.local,gx10-e25e.local ERLLAMA_TP_CHECKOUT="$checkout"
export ERLLAMA_TP_GLM=erllama-tp/models/glm53-flash-q4k/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf
export ERLLAMA_TP_GLM_MTP=erllama-tp/models/glm53-flash-q4k/mtp-GLM-5.3-Flash-Q8_0.gguf ERLLAMA_TP_MODEL="$ERLLAMA_TP_GLM"
export ERLLAMA_TP_NCCL_ENV="NCCL_NET=IB NCCL_IB_HCA==rocep1s0f0 EXPERT_WINDOW_TAG=$K3_WINDOW_ID AB_EXPECT_PIN=111f42974868 K3_WINDOW_ARM=$arm"
export ERLLAMA_TP_BENCH_OUT="$out" ERLLAMA_TP_BATCH_SPEED=0 ADMISSION_DIR="$out" TRIAL_CLIENT="$root/bench_client.py"
export K3_INPUTS="$harness/inputs.json" K3_REFERENCE="$harness/reference.json"
export TRIAL_QUALITY_SET="$old/final-dec03/quality_set.json" TRIAL_SCORE_ROWS="$old/final-dec03/score_rows"
export SMOKE_PIN=111f42974868 NV_HEAD="$ERLLAMA_TP_GLM_MTP" SMOKE_OUT="$out"
export TRIAL_REPEATS=${TRIAL_REPEATS:-5} TRIAL_GUESSES=1
[[ $TRIAL_REPEATS =~ ^[1-9][0-9]?$ ]]
case $phase in
  timed-two) export TRIAL_GUESSES=2;;
  # Schedulers of every peer spin instead of sleeping between rounds. The value
  # is one word for the peer launcher; tabs separate the emulator flags.
  timed-busy) ERLLAMA_TP_NCCL_ENV+=$' ERL_AFLAGS=\'+sbwt\tvery_long\t+sbwtdcpu\tvery_long\t+sbwtdio\tvery_long\'';;
esac
# Configure only rank peers; the HTTP controller opens the original GGUF vocabulary locally.
for r in 0 1; do
   rankenv=$(python3 -I "$root/control.py" env "$arm" "$r" "$out")
   export "ERLLAMA_TP_NCCL_ENV_$r=K3_WINDOW_RANK=$r $rankenv"
done
mkdir -p "$out/ct"
cmd=(taskset -c 0-3 erl -noshell -pa "$HOME/$checkout"/_build/test/lib/*/ebin "$HOME/$checkout/_build/test/lib/erllama/test" "$harness/suite" -pa "$root/beam")
case $phase in
  shapes) expr='ok=k3_probe:shapes()';;
  smoke) expr='ok=k3_probe:run()';;
  cache) expr='ok=nv_smoke:run()';;
  fixed) expr='ok=k3_probe:rows(os:getenv("K3_REFERENCE"),filename:join(os:getenv("ADMISSION_DIR"),"fixed.json"))';;
  correctness) expr='R=ct:run_test([{dir,os:getenv("K3_BEAMS")},{suite,erllama_tp_mtp_SUITE},{testcase,[mtp_batch,mtp_scheduler,rollback_state_matches]},{auto_compile,false},{logdir,filename:join(os:getenv("ADMISSION_DIR"),"ct")}]),io:format("~p~n",[R]),{3,0,{0,0}}=R';;
  timed|timed-busy|timed-two) [[ $arm != pilot ]]; expr='ok=nv_matched:run()';;
  quality) [[ $arm != pilot ]]; expr='ok=nv_quality:run()';;
  *) exit 2;;
esac
export K3_BEAMS="$root/beam"
exec timeout -k 15 3600 "${cmd[@]}" -eval "$expr,halt()."
