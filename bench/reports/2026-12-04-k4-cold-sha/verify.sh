#!/usr/bin/env bash
set -euo pipefail
rank=${1:?rank}
[[ $rank == 0 || $rank == 1 ]]
cpu=${VERIFY_CPU:-4}
fast=$HOME/erllama-tp/k4-cold-dec04/fast
original=$HOME/erllama-tp/k4-serving-20261204
gr8=${GR8_SOURCE:-$HOME/erllama-tp/k3-serving-20261204/native/gr8}
cd "$fast"
test "$(sha256sum "$gr8/engine/loader/devimage.cpp" | cut -d' ' -f1)" = 7785193f679d9227922b536477c731a69180721c51ac990f75f00676df4145da
# Both arms exercise the original Checker; only the linked Sha256 implementation differs.
for variant in stock sha2; do
    if [[ $variant == stock ]]; then lib="$original/native"; else lib="$fast"; fi
    c++ -O2 -std=c++17 -I"$gr8/engine" -I/usr/local/cuda/include verify.cpp \
      -L"$lib" -lerllama_k3 -L/usr/local/cuda/lib64 -lcudart -pthread \
      -Wl,-rpath,"$lib":/usr/local/cuda/lib64 -o "verify-$variant"
    objdump -d "$lib/liberllama_k3.so" | awk '/[[:space:]]sha256(h|h2|su0|su1)[[:space:]]/ {n++} END {print n+0}' > "$variant.sha-instructions"
    [[ $(ldd "./verify-$variant" | awk '/liberllama_k3.so/ {print $3}') == "$lib/liberllama_k3.so" ]]
done
[[ $(cat stock.sha-instructions) == 0 && $(cat sha2.sha-instructions) -gt 0 ]]
export CUDA_VISIBLE_DEVICES=
# The canonical packs are opened read-only. Corruption, truncation and padding
# are applied to the bytes in flight.
before=$(sha256sum "$original"/packs/l018/k4/rank"$rank".manifest.json "$original"/packs/l043/k4/rank"$rank".manifest.json)
echo "rank,layer,implementation,mode,bytes,entries,hash_mismatches,nonzero_padding,complete,real_padding,seconds" > checks.csv
for layer in 18 43; do
    printf -v prefix '%s/packs/l%03d/k4/rank%d' "$original" "$layer" "$rank"
    for variant in stock sha2; do
        for mode in intact corrupt truncate padded padded-dirty; do
            result=$(taskset -c "$cpu" "./verify-$variant" "$prefix" "$mode")
            echo "$rank,$layer,$variant,$result" >> checks.csv
        done
    done
done
# Every verdict column must be equal across the two implementations.
awk -F, 'NR > 1 { key = $2 "," $4; verdict = $5 "," $6 "," $7 "," $8 "," $9 "," $10
    if (key in seen && seen[key] != verdict) { print "verdict differs for " key > "/dev/stderr"; bad = 1 }
    seen[key] = verdict; n[key]++ }
    END { for (k in n) if (n[k] != 2) { print "missing arm for " k > "/dev/stderr"; bad = 1 }; exit bad }' checks.csv
test "$before" = "$(sha256sum "$original"/packs/l018/k4/rank"$rank".manifest.json "$original"/packs/l043/k4/rank"$rank".manifest.json)"
sha256sum -- "$fast/liberllama_k3.so" > plugin.sha256
