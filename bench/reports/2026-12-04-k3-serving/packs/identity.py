"""Fingerprint a complete stage across a named group of contiguous EXLR8 layer packs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from width import RANK_BYTES, WIDTH

REV = "dd31288aa3a2a29456d682e4b135548b596c70f7"
GROUPS = {"pilot": (18, 43), "staged": (3, 4, 18, 43), "full": tuple(range(3, 45))}


def identity(root, name, rank, verify):
    lines = []
    manifests = []
    for layer in GROUPS[name]:
        rel = f"l{layer:03d}/k{WIDTH}"
        folder = root / rel
        blob = (folder / "receipt.json").read_bytes()
        meta = json.loads(blob)
        if (
            meta["revision"],
            meta["width"],
            meta["layer"],
            meta["source_units"],
            meta["ownership"],
            meta["experts"],
        ) != (REV, WIDTH, layer, 9216, "stock-contiguous", list(range(288))):
            raise ValueError(f"{rel}: wrong layer or source")
        if len(meta["ranks"]) != 2:
            raise ValueError("incomplete rank pair")
        for side, arm in enumerate(meta["ranks"]):
            if (
                arm["rank"] != side
                or arm["bytes"] != RANK_BYTES
                or arm["units"] != 4608
            ):
                raise ValueError(f"{rel}: incomplete pack")
            if arm["global_halves"] != {
                str(e): list(range(8 * side, 8 * side + 8)) for e in range(288)
            }:
                raise ValueError(f"{rel}: wrong half owner")
        local = meta["ranks"][rank]
        if (folder / f"rank{rank}.pack").stat().st_size != local["bytes"]:
            raise ValueError(f"{rel}: local pack length differs")
        local_manifest = folder / f"rank{rank}.manifest.json"
        if (
            hashlib.sha256(local_manifest.read_bytes()).hexdigest()
            != local["manifest_sha256"]
        ):
            raise ValueError(f"{rel}: manifest checksum mismatch")
        if verify:
            subprocess.run(
                ["sha256sum", "--quiet", "-c", f"SHA256SUMS.rank{rank}"],
                cwd=folder,
                check=True,
            )
        receipt_sha = hashlib.sha256(blob).hexdigest()
        lines.append(f"{rel} {receipt_sha}\n")
        manifests.append(
            dict(
                layer=layer,
                codebook=meta["codebook"],
                receipt_sha256=receipt_sha,
                rank_sha256=[r["sha256"] for r in meta["ranks"]],
                manifest_sha256=[r["manifest_sha256"] for r in meta["ranks"]],
                unit_sha256=meta["unit_digests_sha256"],
                index_sha256=meta["index_sha256"],
                width_header_sha256=meta["width_header_sha256"],
            )
        )
    layer_hashes = "".join(lines).encode()
    group_id = hashlib.sha256(layer_hashes).hexdigest()
    for file, value in [
        (f"{name}.layers.sha256", layer_hashes),
        (f"{name}.identity", f"{group_id}\n".encode()),
    ]:
        to = root / file
        tmp = to.with_suffix(to.suffix + ".tmp")
        tmp.write_bytes(value)
        tmp.replace(to)
    return dict(
        name=name, identity=group_id, rank=rank, layers=manifests, files_verified=verify
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packs", type=Path)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("--verify-files", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            identity(args.packs, args.group, args.rank, args.verify_files),
            sort_keys=True,
        )
    )
