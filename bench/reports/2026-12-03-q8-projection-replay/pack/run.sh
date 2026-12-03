#!/usr/bin/env bash
# Run from the controller with SSH access to the two prepared GB10 hosts.
set -euo pipefail
pack=$(cd "$(dirname "$0")" && pwd)
lead=gx10-fa8e.local
follower=gx10-e25e.local
run=$(ssh "$lead" 'mktemp -d "$HOME/erllama-tp/gb10-q8-pack.XXXXXX"')
name=${run##*/}
[[ "$name" =~ ^gb10-q8-pack[.][a-zA-Z0-9]+$ ]]
remote="erllama-tp/$name"
tar -C "$pack" -czf - run.sh build.py probe.cpp stream.cu place_http.erl client.py gate.py phase.sh window.sh http_check.py archive.py | ssh "$lead" "cd $remote && tar xzf -"
ssh "$lead" "cd $remote && taskset -c 0,1 python3 -I build.py > build.log 2>&1 && ERL_FLAGS='+S 2:2' ~/erllama-tp/otp-28.3.1/bin/erlc place_http.erl && bash -n window.sh && bash -n phase.sh"
ssh "$follower" "mkdir $remote"
ssh "$lead" "cat $remote/probe.so" | ssh "$follower" "cat > $remote/probe.so"
hashes=()
for host in "$lead" "$follower"; do
    hashes+=("$(ssh "$host" "set -eu; cd $remote; ldd -r ./probe.so > ldd.log; ! grep -Eq 'not found|undefined symbol' ldd.log || exit 1; test -z \"\$(pgrep -x beam.smp || true)\"; test -r ~/erllama-tp/nvfp4-WQRBsc/engine/_build/test/lib/erllama/priv/erllama_nif.so; sha256sum probe.so")")
done
[[ "${hashes[0]}" == "${hashes[1]}" ]]
printf 'Prepared both ranks. Evidence directory on rank 0 is %s/window\n' "$remote"
ssh "$lead" "set -eu; cd $remote; test -s place_http.beam; test ! -e window; bash window.sh"
read -r digest file count <<< "$(ssh "$lead" "cd $remote && python3 -I archive.py .")"
[[ "$digest" =~ ^[0-9a-f]{64}$ && "$file" == "evidence-${digest:0:12}.tgz" && "$count" =~ ^[0-9]+$ ]]
archive_dir="erllama-tp/results/$name"
ssh "$follower" "mkdir -p $archive_dir"
ssh "$lead" "cat $archive_dir/$file" | ssh "$follower" "cd $archive_dir && cat > $file.partial && echo '$digest  $file.partial' | sha256sum -c - && mv $file.partial $file"
for host in "$lead" "$follower"; do
    ssh "$host" "set -eu; cd $archive_dir; echo '$digest  $file' > archive.sha256; sha256sum -c archive.sha256; tar xzf $file; sha256sum -c SHA256SUMS > verified.log; test \"\$(wc -l < verified.log)\" -eq '$count'; test -z \"\$(pgrep -x beam.smp || true)\""
done
for host in "$lead" "$follower"; do
    ssh "$host" "set -eu; test -f $remote/probe.so; test -f $archive_dir/verified.log; find $remote -xdev -depth -delete"
done
printf 'Verified %s files on each rank in ~/%s/%s\n' "$count" "$archive_dir" "$file"
