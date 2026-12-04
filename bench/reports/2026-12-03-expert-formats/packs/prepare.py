"""Write native Flash FC1 packs from the two validated route archives. CPU only."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import xxhash

REV = "dd31288aa3a2a29456d682e4b135548b596c70f7"
MODEL = "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4"
GR8 = "ccce11ed1de7c58e2bf24b2fe61994d6a58219b2"
DTYPES = {"U64": "<u8", "I64": "<i8", "F16": "<f2", "I8": "i1"}
REPORT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path, cap, start=None):
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{path}"
    cmd = [
        "curl",
        "-fsSL",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "20",
        "--max-time",
        "240",
        "--max-filesize",
        str(cap),
    ]
    if start is not None:
        end = start + cap - 1
        url += f"?bytes={start}-{end}"
        cmd += ["--range", f"{start}-{end}"]
    data = subprocess.check_output(cmd + [url])
    if start is not None and len(data) != cap:
        raise ValueError(f"{path} short range at {start}")
    return data


def route_union(inputs, layer):
    ranks = []
    for rank in range(2):
        archived = json.loads((REPORT / "inputs" / f"rank{rank}.json").read_text())
        manifests = {}
        for rec in archived:
            if rec["layer"] != layer:
                continue
            call = rec["call"]
            raw = (
                inputs / f"out{rank}" / f"input-{call:04d}.routes.i32le"
            ).read_bytes()
            if sha(raw) != rec["routes_i32le_sha256"]:
                raise ValueError(f"rank {rank} call {call} has different routes")
            routes = np.frombuffer(raw, "<i4").reshape(8, 8)
            if np.any((routes < 0) | (routes >= 288)) or any(
                len(set(row)) != 8 for row in routes
            ):
                raise ValueError("invalid Flash routes")
            manifests[call] = set(map(int, routes.ravel()))
        ranks.append(manifests)
    if len(ranks[0]) != 4 or ranks[0] != ranks[1]:
        raise ValueError("different rank routes or missing capture")
    return sorted(set.union(*ranks[0].values())), sorted(ranks[0])


def inspect_index(cache, layer):
    name = f"exlr8-layer-{layer:03d}.index.safetensors"
    digest, length = fetch("hashes/" + name + ".sha256", 1024).split()[:2]
    path = cache / name
    if not path.exists() or file_hash(path) != digest.decode():
        data = fetch("experts/" + name, int(length))
        if sha(data) != digest.decode() or len(data) != int(length):
            raise ValueError("incorrect index")
        path.write_bytes(data)
    buf = path.read_bytes()
    n = struct.unpack_from("<Q", buf)[0]
    h = json.loads(buf[8 : 8 + n])
    meta = h.pop("__metadata__")
    if tuple(
        meta[k] for k in ("layer", "hidden_size", "routed_experts", "gate_up_order")
    ) != (str(layer), "4096", "288", "grouped"):
        raise ValueError("unexpected Flash index")

    def tensor(key):
        a = h[key]
        offset = 8 + n + a["data_offsets"][0]
        return np.ndarray(a["shape"], np.dtype(DTYPES[a["dtype"]]), buf, offset)

    return tensor, digest.decode()


def obtain_units(cache, layer, k, experts, t, workers):
    name = f"exlr8-layer-{layer:03d}.k{k}.safetensors"
    path = cache / name
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    key = f"k{k}."
    try:
        # The width header is small and declares both the projection extents and codebook.
        header = fetch("experts/" + name, 65536, 0)
        if struct.unpack_from("<Q", header)[0] != 65528:
            raise ValueError("unexpected width header")
        os.pwrite(fd, header, 0)
        hdr = json.loads(header[8:])
        meta = hdr["__metadata__"]
        cb = meta["codebook"].split()[0].rstrip(",")
        if cb not in ("mcg", "pmcgx") or meta.get("k") != str(k):
            raise ValueError("unknown trellis file")
        offsets = t(key + "index")
        checks = t(key + "checksum")
        width = 65536 * k
        ranges = []
        for p, proj in enumerate(("gate", "up")):
            tensor = "trellis." + proj + ("" if cb == "mcg" else "." + cb)
            bounds = [65536 + a for a in hdr[tensor]["data_offsets"]]
            chan = t(key + proj + ".svh")
            scale = t(key + proj + ".su_block")
            for expert in experts:
                for h, (offset, n) in enumerate(offsets[expert, p]):
                    offset = int(offset)
                    if n != width or not bounds[0] <= offset <= bounds[1] - width:
                        raise ValueError("model offset outside projection")
                    side = (
                        chan[expert, h * 128 : (h + 1) * 128].tobytes()
                        + scale[expert].tobytes()
                    )
                    expected = int(checks[expert, p, h])
                    existing = os.pread(fd, width, offset)
                    if (
                        len(existing) == width
                        and xxhash.xxh64(existing + side).intdigest() == expected
                    ):
                        continue
                    ranges.append((offset, expected, side))
        batches = []
        for unit in sorted(ranges):
            if (
                not batches
                or unit[0] != batches[-1][-1][0] + width
                or len(batches[-1]) * width >= 16 * 1024**2
            ):
                batches.append([])
            batches[-1].append(unit)

        def fill(batch):
            start = batch[0][0]
            raw = fetch("experts/" + name, width * len(batch), start)
            for offset, expected, side in batch:
                local = offset - start
                code = raw[local : local + width]
                if xxhash.xxh64(code + side).intdigest() != expected:
                    raise ValueError(f"unit checksum L{layer} K{k} offset {offset}")
            if os.pwrite(fd, raw, start) != len(raw):
                raise OSError("short local write")

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(fill, batches))
        return cb, sha(header)
    finally:
        os.close(fd)


def build(cache, out, layer, k, t, cb, experts, rank, *, contiguous=False):
    from tools.convert.pack import PackWriter

    pre = f"L{layer:03d}.tr3."
    info = {"expert_format": "exlr8-e4m3" + ("" if cb == "mcg" else "-" + cb)}
    w = PackWriter(out / f"rank{rank}.pack", rank)
    table = np.zeros((289, 6), "<i8")
    nblock = len(experts) * 8
    v1b = np.zeros((nblock, 2, 32), "<f2")
    v2 = np.zeros((nblock, 3, 128), "<f2")
    sg = np.stack([t("signs.in"), t("signs.out")]).astype("<f2")
    if not np.all(abs(sg) == 1):
        raise ValueError("invalid signs")
    width = 65536 * k
    w.begin(
        pre + "fc1",
        "u8",
        (nblock * 2 * width,),
        layout="Flash blocks [2,256,8,32*K]",
        **info,
    )
    key = f"k{k}."
    indices = t(key + "index")
    checks = t(key + "checksum")
    source = cache / f"exlr8-layer-{layer:03d}.k{k}.safetensors"
    owners = {}
    with source.open("rb") as f:
        for i, e in enumerate(experts):
            halves = (
                list(range(8 * rank, 8 * rank + 8))
                if contiguous
                else [h for h in range(16) if (16 * e + h + layer) % 2 == rank]
            )
            if len(halves) != 8:
                raise ValueError("wrong TP=2 slice")
            owners[e] = halves
            table[e] = (i * 8 * 2 * width, 0, i * 8, 8, k, halves[0])
            for j, h in enumerate(halves):
                for p, proj in enumerate(("gate", "up")):
                    off, size = map(int, indices[e, p, h])
                    f.seek(off)
                    code = f.read(size)
                    chan = t(key + proj + ".svh")[e, 128 * h : 128 * (h + 1)]
                    block = t(key + proj + ".su_block")[e]
                    if len(code) != width or xxhash.xxh64(
                        code + chan.tobytes() + block.tobytes()
                    ).intdigest() != int(checks[e, p, h]):
                        raise ValueError("pack checksum failed")
                    w.write(np.frombuffer(code, "u1"))
                    v1b[8 * i + j, p] = block
                    v2[8 * i + j, p] = chan
    w.end()
    for name, val, dtype, layout in [
        ("sg", sg, "f16", "[2,4096] signs"),
        ("v1b", v1b, "f16", "[blocks,2,32] scale"),
        ("v2", v2, "f16", "[blocks,3,128] channel"),
        ("table", table, "i64", "[289,6] offsets"),
    ]:
        w.put(pre + name, val, dtype, layout=layout, **info)
    man = w.close()
    dst = out / f"rank{rank}.pack"
    # Check every tensor against its manifest, including the on-disk rank mapping.
    with dst.open("rb") as f:
        for entry in man["tensors"]:
            f.seek(entry["offset"])
            remaining = entry["nbytes"]
            digest = hashlib.sha256()
            while remaining:
                part = f.read(min(remaining, 4 * 1024**2))
                if not part:
                    raise IOError("short pack")
                digest.update(part)
                remaining -= len(part)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError("pack fingerprint")
    return dict(
        rank=rank,
        units=2 * nblock,
        sha256=file_hash(dst),
        bytes=dst.stat().st_size,
        manifest_sha256=file_hash(out / f"rank{rank}.manifest.json"),
        global_halves=owners,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gr8", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("layer", type=int, choices=(4, 18, 31, 43))
    ap.add_argument("width", type=int, choices=(2, 3, 4))
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = ap.parse_args()
    if (
        subprocess.check_output(
            ["git", "-C", str(a.gr8), "rev-parse", "HEAD"], text=True
        ).strip()
        != GR8
    ):
        raise ValueError("unexpected gr8 revision")
    sys.path.insert(0, str(a.gr8.resolve()))

    a.cache.mkdir(parents=True, exist_ok=True)
    out = a.output / f"l{a.layer:03d}" / f"k{a.width}"
    out.mkdir(parents=True, exist_ok=True)
    selected, calls = route_union(a.inputs, a.layer)
    t, index = inspect_index(a.cache, a.layer)
    cb, header = obtain_units(a.cache, a.layer, a.width, selected, t, a.workers)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        ranks = [
            build(a.cache, tmp, a.layer, a.width, t, cb, selected, r) for r in range(2)
        ]
        for e in selected:
            a0, a1 = [set(row["global_halves"][e]) for row in ranks]
            if a0 & a1 or (a0 | a1) != set(range(16)):
                raise ValueError(f"duplicate or missing rank ownership for expert {e}")
        receipt = dict(
            model=MODEL,
            revision=REV,
            gr8=GR8,
            layer=a.layer,
            width=a.width,
            codebook=cb,
            calls=calls,
            experts=selected,
            index_sha256=index,
            width_header_sha256=header,
            ranks=ranks,
        )
        for f in tmp.iterdir():
            f.replace(out / f.name)
        (out / "receipt.json.tmp").write_text(
            json.dumps(receipt, sort_keys=True) + "\n"
        )
        (out / "receipt.json.tmp").replace(out / "receipt.json")
    print(
        f"L{a.layer} K{a.width}: {len(selected)} experts, {sum(r['bytes'] for r in ranks)} bytes",
        flush=True,
    )
