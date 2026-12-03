"""Publish a verified layer/width to its two native rank hosts. No GPU work."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess

HOSTS = ("gx10-fa8e.local", "gx10-e25e.local")
BASE = "erllama-tp/exlr8-replay-v1/packs"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(layer, width, root, rank):
    host = HOSTS[rank]
    group = f"l{layer:03d}/k{width}"
    loc = root / group
    rem = f"{BASE}/{group}"
    tmp = f"{rem}/.incoming-{rank}"
    data = json.loads((loc / "receipt.json").read_text())
    row = data["ranks"][rank]
    if (data["layer"], data["width"], row["rank"]) != (layer, width, rank):
        raise ValueError("receipt mismatch")
    files = {
        f"rank{rank}.pack": row["sha256"],
        f"rank{rank}.manifest.json": row["manifest_sha256"],
        "receipt.json": sha(loc / "receipt.json"),
    }
    if any(sha(loc / name) != digest for name, digest in files.items()):
        raise ValueError("invalid local checksum")
    sums = "".join(f"{digest}  {name}\n" for name, digest in files.items())

    def ssh(cmd, **kwargs):
        return subprocess.run(["ssh", host, cmd], check=True, **kwargs)

    ssh(f"mkdir -p {tmp}")
    subprocess.run(
        [
            "rsync",
            "-t",
            "--partial",
            *[str(loc / name) for name in files],
            f"{host}:{tmp}/",
        ],
        check=True,
    )
    ssh(
        f"cd {tmp} && cat > SHA256SUMS && sha256sum --check SHA256SUMS && "
        f"mv rank{rank}.pack rank{rank}.manifest.json receipt.json SHA256SUMS .. && cd .. && rmdir .incoming-{rank}",
        input=sums.encode(),
    )
    print(f"{host} {rem}/rank{rank}.pack {row['sha256']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("layer", type=int, choices=(4, 18, 31, 43))
    p.add_argument("width", type=int, choices=(2, 3, 4))
    a = p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda rank: stage(a.layer, a.width, a.root, rank), range(2)))
