#!/bin/sh
# Compile outside GPU windows. Arguments: pinned gr8 checkout, output directory.
set -eu
source_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
engine=$1/engine
out=$2
mkdir -p "$out"
check=$(sha256sum "$engine/kernels/tr3.cuh")
test "${check%% *}" = 4bd130d72d52b8bcd879033ac2488ea6947fbc53b0c3153bccdc69e5de8ded08
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -O2 -std=c++17 -gencode=arch=compute_121a,code=sm_121a -DG6_NR=2 -DG6_MODEL_FLASH=1 -DG6_MX=8 \
    -I"$engine" -Xcompiler=-fPIC -shared --cudart shared "$source_dir/erllama_k3.cu" \
    "$engine/loader/devimage.cpp" "$engine/loader/g6pack.cpp" -lpthread \
    -Xlinker=-rpath -Xlinker=/usr/local/cuda/lib64 -o "$out/liberllama_k3.so"
if test -f "$source_dir/oracle.cpp"; then
    c++ -std=c++17 -O2 -I/usr/local/cuda/include "$source_dir/oracle.cpp" -L"$out" -lerllama_k3 \
        -L/usr/local/cuda/lib64 -lcudart -Wl,-rpath,'$ORIGIN' -Wl,-rpath,/usr/local/cuda/lib64 -o "$out/k3_oracle"
fi
