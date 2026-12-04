"""Read the native FC1 table and validate every referenced unit against the release index."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import xxhash

from prepare import GR8, route_union


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def validate_pair(cache, group, inputs, owned_halves):
    receipt = json.loads((group / "receipt.json").read_text())
    layer, width = receipt["layer"], receipt["width"]
    size = 65536 * width
    selected, calls = route_union(inputs, layer)
    if selected != receipt["experts"] or calls != receipt["calls"]:
        raise ValueError(f"route mismatch in {group}")
    idx = cache / f"exlr8-layer-{layer:03d}.index.safetensors"
    if digest(idx) != receipt["index_sha256"]:
        raise ValueError(f"index digest in {group}")
    with idx.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))

    def from_index(name):
        ent = header[name]
        dtype = {"U64": "<u8", "I8": "i1", "F16": "<f2"}[ent["dtype"]]
        return np.memmap(
            idx,
            dtype,
            mode="r",
            offset=8 + n + ent["data_offsets"][0],
            shape=tuple(ent["shape"]),
        )

    expected = from_index(f"k{width}.checksum")
    signs = np.stack([from_index("signs.in"), from_index("signs.out")]).astype("<f2")
    records = []
    for rank, row in enumerate(receipt["ranks"]):
        pack = group / f"rank{rank}.pack"
        meta = group / f"rank{rank}.manifest.json"
        if digest(meta) != row["manifest_sha256"] or digest(pack) != row["sha256"]:
            raise ValueError(f"pack or manifest SHA-256 {pack}")
        manifest = json.loads(meta.read_text())
        if manifest["rank"] != rank or pack.stat().st_size != manifest["pack_bytes"]:
            raise ValueError(f"rank or length {pack}")
        tensors = {}
        for t in manifest["tensors"]:
            prefix = f"L{layer:03d}.tr3."
            if not t["name"].startswith(prefix):
                raise ValueError(t["name"])
            arr = np.memmap(
                pack,
                {"u8": "u1", "i64": "<i8", "f16": "<f2"}[t["dtype"]],
                mode="r",
                offset=t["offset"],
                shape=tuple(t["shape"]),
            )
            if arr.nbytes != t["nbytes"]:
                raise ValueError(t["name"])
            tensors[t["name"][len(prefix) :]] = arr
        table = tensors["table"]
        if (
            table.shape != (289, 6)
            or list(np.flatnonzero(table[:, 3])) != selected
            or np.any(table[table[:, 3] == 0])
            or np.any(tensors["v2"][:, 2])
            or not np.array_equal(tensors["sg"], signs)
        ):
            raise ValueError(f"sign, missing expert or extra payload in {pack}")
        nblocks = 0
        for e in selected:
            off, unused, block, count, bits, first = map(int, table[e])
            halves = owned_halves(e, layer, 2, rank)
            if (off, unused, block, count, bits, first) != (
                2 * size * nblocks,
                0,
                nblocks,
                len(halves),
                width,
                halves[0],
            ):
                raise ValueError(f"offset or ownership {pack} expert {e}")
            if halves != row["global_halves"][str(e)]:
                raise ValueError(f"wrong global half map {pack} expert {e}")
            for i, h in enumerate(halves):
                for proj in range(2):
                    start = off + size * (2 * i + proj)
                    chk = xxhash.xxh64(tensors["fc1"][start : start + size])
                    chk.update(tensors["v2"][block + i, proj])
                    chk.update(tensors["v1b"][block + i, proj])
                    if chk.intdigest() != int(expected[e, proj, h]):
                        raise ValueError(
                            f"published checksum mismatch {pack} expert {e}, half {h}, projection {proj}"
                        )
            nblocks += len(halves)
        if 2 * nblocks != row["units"] or 2 * nblocks * size != tensors["fc1"].nbytes:
            raise ValueError(f"coverage mismatch {pack}")
        records.append(
            dict(
                rank=rank,
                sha256=row["sha256"],
                checked_units=2 * nblocks,
                pack_bytes=row["bytes"],
            )
        )
    return dict(
        layer=layer,
        width=width,
        calls=calls,
        selected_experts=len(selected),
        receipt_sha256=digest(group / "receipt.json"),
        ranks=records,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gr8", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("packs", type=Path)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if (
        subprocess.check_output(
            ["git", "-C", str(a.gr8), "rev-parse", "HEAD"], text=True
        ).strip()
        != GR8
    ):
        raise ValueError("wrong gr8 checkout")
    sys.path.insert(0, str(a.gr8.resolve()))
    from tools.convert.v2 import owned_halves

    layers = [a.layer] if a.layer is not None else (4, 18, 31, 43)
    widths = [a.width] if a.width is not None else (2, 3, 4)
    results = [
        validate_pair(
            a.cache, a.packs / f"l{layer:03d}" / f"k{width}", a.inputs, owned_halves
        )
        for layer in layers
        for width in widths
    ]
    a.output.write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"{len(results)} pairs; {sum(r['checked_units'] for row in results for r in row['ranks'])} gate/up units checked"
    )
