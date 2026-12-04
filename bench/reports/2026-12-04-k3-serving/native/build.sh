#!/bin/sh
# Compile outside GPU windows. Arguments: pinned gr8 checkout, output directory.
set -eu
source_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
engine=$1/engine
out=$2
mkdir -p "$out"
check=$(sha256sum "$engine/kernels/tr3.cuh")
test "${check%% *}" = 4bd130d72d52b8bcd879033ac2488ea6947fbc53b0c3153bccdc69e5de8ded08
pack="$engine/loader/g6pack.cpp"
case "${ERLLAMA_GB10_PACK_SHA2:-0}" in
    0) ;;
    1)
        check=$(sha256sum "$pack")
        test "${check%% *}" = 06ad7405a0078df67e13c45e145d0a4ccc25e4be742a07217e4588e0bfc369bb
        # The pinned loader checks HWCAP_SHA2 before selecting its ARM instructions.
        ${CXX:-c++} -std=c++17 -O2 -fPIC -march=armv8-a+crypto -c "$pack" -o "$out/g6pack-sha2.o"
        pack="$out/g6pack-sha2.o"
        ;;
    *) echo "ERLLAMA_GB10_PACK_SHA2 must be 0 or 1" >&2; exit 2 ;;
esac
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -O2 -std=c++17 -gencode=arch=compute_121a,code=sm_121a -DG6_NR=2 -DG6_MODEL_FLASH=1 -DG6_MX=8 \
    -I"$engine" -Xcompiler=-fPIC -shared --cudart shared "$source_dir/erllama_k3.cu" \
    "$engine/loader/devimage.cpp" "$pack" -lpthread \
    -Xlinker=-rpath -Xlinker=/usr/local/cuda/lib64 -o "$out/liberllama_k3.so"
if test -f "$source_dir/oracle.cpp"; then
    c++ -std=c++17 -O2 -I/usr/local/cuda/include "$source_dir/oracle.cpp" -L"$out" -lerllama_k3 \
        -L/usr/local/cuda/lib64 -lcudart -Wl,-rpath,'$ORIGIN' -Wl,-rpath,/usr/local/cuda/lib64 -o "$out/k3_oracle"
fi
