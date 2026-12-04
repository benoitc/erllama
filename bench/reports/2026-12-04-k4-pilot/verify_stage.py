"""Verify the runtime, frozen references and NIF cache namespaces without a GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(root, env):
    erl = Path.home() / "erllama-tp/otp-28.3.1/bin/erl"
    lib = root / "runtime/_build/test/lib/erllama"
    code = 'case try erllama_nif:kv_format() catch error:badarg -> badarg end of badarg -> io:put_chars("badarg"); V when is_binary(V) -> io:put_chars(V) end, halt().'
    return subprocess.check_output(
        [
            erl,
            "+S",
            "2:2",
            "+SDcpu",
            "1",
            "+SDio",
            "1",
            "-noshell",
            "-pa",
            lib / "ebin",
            "-eval",
            code,
        ],
        env=env,
        text=True,
    )


def check(rank):
    parent = Path.home() / "erllama-tp"
    root = parent / "k4-serving-20261204"
    old = parent / "k3-serving-20261204"
    lib = root / "runtime/_build/test/lib/erllama/priv/erllama_nif.so"
    artifacts = [lib, root / "native/liberllama_k3.so", root / "native/k3_oracle"]
    base = "llama.cpp/111f429748689473e3c7250278cb1e45e2b44892/seq-v4"
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": f"{parent}/nccl/lib:{parent}/openssl/lib",
        "CUDA_VISIBLE_DEVICES": "",
    }
    for k in list(env):
        if k.startswith("ERLLAMA_K3_") or k == "ERLLAMA_EXLR8_WIDTH":
            env.pop(k)
    namespaces = {"stock": probe(root, env)}
    assert namespaces["stock"] == base
    for width, home in [(3, old), (4, root)]:
        identity = (home / "packs/pilot.identity").read_text().strip()
        partial = {**env, "ERLLAMA_K3_LAYERS": "18,43", "ERLLAMA_K3_ID": identity}
        actual = probe(root, {**partial, "ERLLAMA_EXLR8_WIDTH": str(width)})
        assert actual == f"{base}/erllama-k{width}-v1={identity}/layers=18,43"
        namespaces[f"k{width}"] = actual
        if width == 3:
            assert probe(root, partial) == actual
    shared = {**env, "ERLLAMA_K3_LAYERS": "18,43", "ERLLAMA_K3_ID": "a" * 64}
    k3 = probe(root, {**shared, "ERLLAMA_EXLR8_WIDTH": "3"})
    k4 = probe(root, {**shared, "ERLLAMA_EXLR8_WIDTH": "4"})
    assert k3 != k4 and probe(root, {**shared, "ERLLAMA_EXLR8_WIDTH": "9"}) == "badarg"
    symbols = subprocess.check_output(
        ["nm", "-D", "--defined-only", artifacts[1]], text=True
    )
    for symbol in ("erllama_k3_load_v1", "erllama_k4_load_v1"):
        assert symbol in {
            row.split()[-1] for row in symbols.splitlines() if row.strip()
        }
    for binary in artifacts:
        result = subprocess.check_output(["ldd", binary], text=True, env=env)
        assert "not found" not in result, result
    print(
        json.dumps(
            {
                "rank": rank,
                "host": socket.gethostname(),
                "gpu_hidden": True,
                "namespaces": namespaces,
                "invalid_width_rejected": True,
                "equal_digest_widths_separated": True,
                "artifacts": {str(p.relative_to(root)): sha(p) for p in artifacts},
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rank", type=int, choices=(0, 1))
    check(cli.parse_args().rank)
