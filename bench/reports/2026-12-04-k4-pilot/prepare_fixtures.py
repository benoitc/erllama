"""Reorder each archived K4 reference into the stock down-projection's channel order."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(rank, source, prev, reports, out):
    pinned_archive = "afa6160cc1618125951f5b719590ccdf72525116fb3c87664c601ed6cf6eff0e"
    with source.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == pinned_archive
    calls = [(18, 141), (43, 166)]
    expected = {}
    inputs = []
    for side in range(2):
        with (reports / f"gate-up-rank{side}.csv").open() as f:
            for r in csv.DictReader(f):
                expected[side, int(r["width"]), int(r["capture"])] = r[
                    "same_format_reference_sha256"
                ]
        inputs.append(
            {
                r["call"]: r
                for r in json.loads((reports / f"rank{side}.json").read_bytes())
            }
        )
    raw = {}
    names = {
        f"result-r{side}/k{width}/call-{call}.reference.f32le": (side, width, call)
        for side in range(2)
        for _, call in calls
        for width in (3, 4)
    }
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            key = names.get(member.name.removeprefix("./"))
            if key is not None:
                assert (
                    key not in raw
                    and member.isfile()
                    and member.size == 8 * 8 * 1024 * 4
                )
                buf = archive.extractfile(member).read()
                assert sha(buf) == expected[key], (member.name, sha(buf))
                raw[key] = np.frombuffer(buf, dtype=np.uint8).reshape(8, 8, 8, 128 * 4)
    assert len(raw) == len(names)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for layer, call in calls:
        for ext, key in [
            ("f32le", "f32le_sha256"),
            ("routes.i32le", "routes_i32le_sha256"),
        ]:
            name = f"input-{call:04d}." + ext
            buf = (prev / name).read_bytes()
            assert sha(buf) == inputs[0][call][key] == inputs[1][call][key]
            assert inputs[0][call]["layer"] == inputs[1][call]["layer"] == layer
            (out / name).write_bytes(buf)
            hashes[name] = sha(buf)
        for width in (3, 4):
            blocks = []
            for h in range(8 * rank, 8 * rank + 8):
                # The released replay stripes halves by (16*expert + half + layer) % 2.
                owner = (h + layer) % 2
                blocks.append(raw[owner, width, call][:, :, h // 2, :])
            buf = np.stack(blocks, axis=2).tobytes()
            name = f"call-{call}.ref"
            if width == 3:
                assert buf == (prev / name).read_bytes(), "K3 layout control disagrees"
            else:
                (out / name).write_bytes(buf)
                hashes[name] = sha(buf)
    (out / "SHA256SUMS").write_text(
        "".join(f"{h}  {n}\n" for n, h in sorted(hashes.items()))
    )
    print(
        json.dumps(
            {
                "rank": rank,
                "archive_sha256": pinned_archive,
                "k3_layout_controls": 2,
                "k4": hashes,
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rank", type=int, choices=(0, 1))
    for arg in ("archive", "old_fixtures", "reports", "dest"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    prepare(args.rank, args.archive, args.old_fixtures, args.reports, args.dest)
