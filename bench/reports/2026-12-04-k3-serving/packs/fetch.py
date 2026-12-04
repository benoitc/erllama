"""Fetch just the published routed EXLR8 gate and up ranges for one target layer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

from width import UNIT, WIDTH

MODEL = "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4"
REV = "dd31288aa3a2a29456d682e4b135548b596c70f7"
ROOT = f"https://huggingface.co/{MODEL}/resolve/{REV}"
CHUNK = 32 * 1024 * 1024
DTYPES = {"U64": "<u8", "I64": "<i8", "I8": "i1", "F16": "<f2"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(path, cap, start=None):
    cmd = [
        "curl",
        "-fsSL",
        "--connect-timeout",
        "20",
        "--max-time",
        "180",
        "--max-filesize",
        str(cap),
    ]
    url = f"{ROOT}/{path}"
    if start is not None:
        end = start + cap - 1
        cmd += ["--range", f"{start}-{end}"]
        url += f"?bytes={start}-{end}"
    for attempt in range(5):
        try:
            data = subprocess.check_output(cmd + [url])
            if start is not None and len(data) != cap:
                raise ValueError(
                    f"wrong length {path} {start}: {len(data)} instead of {cap}"
                )
            return data
        except (subprocess.CalledProcessError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def index_data(idx):
    blob = idx.read_bytes()
    (n,) = struct.unpack_from("<Q", blob)
    header = json.loads(blob[8 : 8 + n])

    def tensor(name):
        ent = header[name]
        return np.ndarray(
            ent["shape"],
            DTYPES[ent["dtype"]],
            buffer=blob,
            offset=8 + n + ent["data_offsets"][0],
        )

    return tensor, header["__metadata__"]


def fetch(root, layer):
    if layer not in range(3, 45):
        raise ValueError(f"{layer} is outside the routed target layers")
    start_t = time.monotonic()
    work = root / f"layer-{layer:03d}"
    work.mkdir(parents=True, exist_ok=True)
    name = f"exlr8-layer-{layer:03d}"
    index = name + ".index.safetensors"
    wfile = name + f".k{WIDTH}.safetensors"
    sidecar = get(f"hashes/{index}.sha256", 1024).decode()
    expected, sz = sidecar.split()[:2]
    sz = int(sz)
    if not (work / index).exists() or digest(work / index) != expected:
        (work / index).write_bytes(get(f"experts/{index}", sz))
    if (work / index).stat().st_size != sz or digest(work / index) != expected:
        raise ValueError(f"{index}: invalid release checksum")
    source, imeta = index_data(work / index)
    if (
        imeta["layer"],
        imeta["hidden_size"],
        imeta["routed_experts"],
        imeta["gate_up_order"],
    ) != (str(layer), "4096", "288", "grouped"):
        raise ValueError("unsupported checkpoint metadata")
    header = get(f"experts/{wfile}", 65536, 0)
    if struct.unpack_from("<Q", header)[0] != 65528:
        raise ValueError("unexpected width header")
    h = json.loads(header[8:])
    meta = h["__metadata__"]
    cb = meta["codebook"].split()[0].rstrip(",")
    if cb not in ("mcg", "pmcgx", "mul1") or meta.get("k") != str(WIDTH):
        raise ValueError(f"unhandled codebook or width: {meta}")
    fd = os.open(work / wfile, os.O_CREAT | os.O_RDWR, 0o600)
    coords = source(f"k{WIDTH}.index")
    fetched = 0
    cached = 0
    chunks = []
    try:
        os.pwrite(fd, header, 0)
        for p, proj in enumerate(("gate", "up")):
            bounds = h[f"trellis.{proj}" + ("" if cb == "mcg" else "." + cb)][
                "data_offsets"
            ]
            lower, upper = [65536 + x for x in bounds]
            offsets = coords[:, p, :, 0].reshape(-1).astype(np.int64)
            if (
                np.any(coords[:, p, :, 1] != UNIT)
                or not np.array_equal(offsets, np.arange(lower, upper, UNIT))
                or len(offsets) != 288 * 16
                or upper - lower != len(offsets) * UNIT
            ):
                raise ValueError(f"noncontiguous routed {proj}")
            for lo in range(lower, upper, CHUNK):
                chunks.append((proj, lo, min(CHUNK, upper - lo)))

        def chunk(spec):
            proj, lo, n = spec
            ck = work / f"{proj}-{lo}.sha256"
            if ck.exists():
                raw = os.pread(fd, n, lo)
                if len(raw) == n and hashlib.sha256(raw).hexdigest() == ck.read_text():
                    return 0, n
            raw = get(f"experts/{wfile}", n, lo)
            if os.pwrite(fd, raw, lo) != n:
                raise OSError("short file write")
            ck.write_text(hashlib.sha256(raw).hexdigest())
            return n, 0

        with ThreadPoolExecutor(max_workers=4) as pool:
            for got, hit in pool.map(chunk, chunks):
                fetched += got
                cached += hit
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    rec = dict(
        layer=layer,
        width=WIDTH,
        revision=REV,
        model=MODEL,
        codebook=cb,
        index_sha256=expected,
        index_bytes=sz,
        width_header_sha256=hashlib.sha256(header).hexdigest(),
        routed_bytes=fetched + cached,
        fetched_bytes=fetched,
        cached_bytes=cached,
        download_seconds=round(time.monotonic() - start_t, 3),
    )
    (work / "download.json").write_text(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec), flush=True)
    return work, rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("layer", type=int)
    a = p.parse_args()
    fetch(a.work, a.layer)
