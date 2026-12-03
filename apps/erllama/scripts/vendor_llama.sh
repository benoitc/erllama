#!/usr/bin/env bash
# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
#
# Vendor an upstream llama.cpp release tag into c_src/llama.cpp.
#
#   scripts/vendor_llama.sh v1.0.0
#
# The vendored tree is upstream with the local fixes in scripts/patches/
# applied in name order (each until upstream carries it). Only whole directories are removed (backends we never build,
# unused vendor libs, repo dotfiles). The script ends by diffing the
# result against the patched tarball and fails if any file differs.
set -euo pipefail

TAG="${1:-}"
if [ -z "$TAG" ]; then
    echo "usage: $0 <llama.cpp tag, e.g. v1.0.0 or b12359>" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/c_src/llama.cpp"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

URL="https://github.com/ggml-org/llama.cpp/archive/refs/tags/${TAG}.tar.gz"
if [[ "$TAG" =~ ^[0-9a-f]{40}$ ]]; then
    URL="https://github.com/ggml-org/llama.cpp/archive/${TAG}.tar.gz"
fi
echo "fetching $URL"
curl -fsSL "$URL" | tar -xz -C "$WORK"
# GitHub drops the leading `v' of a semver tag in the tarball's top dir.
SRC="$WORK/llama.cpp-${TAG#v}"
for P in "$ROOT"/scripts/patches/*.patch; do
    patch -f -F 0 -p1 -d "$SRC" < "$P"
done
find "$SRC" -type f -name '*.orig' -delete

# Paths we vendor wholesale.
KEEP="cmake CMakeLists.txt common ggml include src LICENSE vendor tools/mtmd"

# ggml backends we do not build (see c_src/CMakeLists.txt).
PRUNE_GGML="ggml-cann ggml-et ggml-hexagon ggml-hip ggml-musa ggml-opencl \
ggml-openvino ggml-rpc ggml-sycl ggml-virtgpu ggml-vulkan ggml-webgpu \
ggml-zdnn ggml-zendnn"

# vendor/ is kept whole: since b10593 upstream builds it as CMake targets
# (vendor/CMakeLists.txt) that common/ links against.
PRUNE_VENDOR=""

rm -rf "$DEST"
mkdir -p "$DEST"
for p in $KEEP; do
    mkdir -p "$(dirname "$DEST/$p")"
    cp -R "$SRC/$p" "$DEST/$p"
done
for d in $PRUNE_GGML; do
    rm -rf "$DEST/ggml/src/$d"
done
for d in $PRUNE_VENDOR; do
    rm -rf "$DEST/vendor/$d"
done
find "$DEST" -name .gitignore -delete
echo "$TAG" > "$DEST/.version"

# Verify every retained file against the patched reference.
CHANGED="$(for p in $KEEP; do
    diff -rq "$SRC/$p" "$DEST/$p" 2>/dev/null | grep -v "^Only in $SRC" || true
done)"
if [ -n "$CHANGED" ]; then
    echo "vendored tree differs from patched reference $TAG:" >&2
    echo "$CHANGED" >&2
    exit 1
fi
echo "vendored llama.cpp $TAG into c_src/llama.cpp with the hybrid K graph-reuse fix"
du -sh "$DEST"
