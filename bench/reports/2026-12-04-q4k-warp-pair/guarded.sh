#!/bin/sh
set -eu
rank=$1
phase=$2
case "$rank:$phase" in 0:check|1:check|0:time|1:time) ;; *) exit 2 ;; esac
export EXLR8_RESIDENT=1
job=$HOME/erllama-tp/results/2026-11-30-gate-replay
exec taskset -c 0,1 python3 -I resident_guard.py "$phase" 150 ./stock "$rank" "$job" "$phase"
