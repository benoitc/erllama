#!/usr/bin/env bash
# Build the independent gr8 decoder from a pinned, unmodified checkout.
set -eu
gr8=$(cd "$1" && pwd)
build=$2
test "$(git -C "$gr8" rev-parse HEAD)" = ccce11ed1de7c58e2bf24b2fe61994d6a58219b2
mkdir -p "$build/src"
cp "$(dirname "$0")/decode_tiles.rs" "$build/src/main.rs"
python3 - "$gr8" "$build" <<'PY'
import json
import sys
from pathlib import Path
path = json.dumps(str(Path(sys.argv[1]) / "engine/loader-rs"))
(Path(sys.argv[2]) / "Cargo.toml").write_text(
    '[package]\nname = "decode_tiles"\nversion = "0.1.0"\nedition = "2021"\n'
    f'[dependencies]\ng6load = {{ path = {path} }}\n'
)
PY
cp "$(dirname "$0")/Cargo.lock" "$build/Cargo.lock"
cargo build --locked --release -j 2 --manifest-path "$build/Cargo.toml"
