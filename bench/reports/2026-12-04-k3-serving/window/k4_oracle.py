"""Verify immutable K4 assets on CPU, or run the linked K4 oracle during a window."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(mode, rank):
    root = Path.home() / "erllama-tp/k4-serving-20261204"
    native = os.environ.get("K3_NATIVE", "native")
    if native not in ("native", "native-sha2"):
        raise ValueError(f"unsupported plugin directory {native}")
    fixtures = root / "native/fixtures"
    name = "k4-expected.json" if native == "native" else "k4-expected-sha2.json"
    expected = json.loads(Path(__file__).with_name(name).read_bytes())[rank]
    if not all(p.startswith(("runtime/", native + "/")) for p in expected["artifacts"]):
        raise ValueError("expected digests name another plugin directory")
    if (
        expected["rank"] != rank
        or (root / "packs/pilot.identity").read_text().strip() != expected["identity"]
    ):
        raise ValueError("unexpected K4 rank or pilot identity")
    for p, sha in expected["artifacts"].items():
        if digest(root / p) != sha:
            raise ValueError(f"unexpected K4 build {p}")
    for p, sha in expected["fixture"].items():
        if digest(fixtures / p) != sha:
            raise ValueError(f"unexpected K4 fixture {p}")
    if mode == "verify":
        return
    if mode != "run":
        raise ValueError(mode)
    for layer, call in [(18, 141), (43, 166)]:
        cmd = [
            root / native / "k3_oracle",
            str(rank),
            str(layer),
            root / f"packs/l{layer:03d}/k4/rank{rank}",
            fixtures / f"input-{call:04d}",
            fixtures / f"call-{call}.ref",
            "4",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=120)
        sys.stdout.buffer.write(proc.stdout)
        sys.stdout.buffer.write(f"exit,{rank},{layer},{proc.returncode}\n".encode())
        sys.stdout.buffer.flush()
        proc.check_returncode()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
