"""Build and validate a full contiguous TP=2 EXLR8 gate/up pack for each GB10."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

import numpy as np
import xxhash

from fetch import digest, fetch, index_data, REV
import prepare
from width import RANK_BYTES, UNIT, WIDTH

BASE = Path.home() / "erllama-tp" / f"k{WIDTH}-serving-20261204"
PEER = ("gx10-e25e.local", "gx10-fa8e.local")
GR8 = "ccce11ed1de7c58e2bf24b2fe61994d6a58219b2"


def readback(folder, rank, layer, ref, cb, unit_digests):
    group = folder / f"rank{rank}"
    tensor = {}
    manifest = group.with_suffix(".manifest.json")
    pack = group.with_suffix(".pack")
    md = json.loads(manifest.read_text())
    expected_shape = {
        "fc1": (288 * 8 * 2 * UNIT,),
        "sg": (2, 4096),
        "table": (289, 6),
        "v2": (288 * 8, 3, 128),
        "v1b": (288 * 8, 2, 32),
    }
    for t in md["tensors"]:
        short = t["name"].removeprefix(f"L{layer:03d}.tr3.")
        if tuple(t["shape"]) != expected_shape[short] or t["expert_format"] != (
            "exlr8-e4m3" + ("" if cb == "mcg" else "-" + cb)
        ):
            raise ValueError(f"{manifest} unexpected entry {t['name']}")
        tensor[short] = np.memmap(
            pack,
            {"u8": "u1", "i64": "<i8", "f16": "<f2"}[t["dtype"]],
            mode="r",
            offset=t["offset"],
            shape=tuple(t["shape"]),
        )
    if (
        set(tensor) != set(expected_shape)
        or md["rank"] != rank
        or pack.stat().st_size != RANK_BYTES
    ):
        raise ValueError("incomplete pack")
    table = tensor["table"]
    tchk = ref(f"k{WIDTH}.checksum")
    if np.any(table[288]) or np.any(tensor["v2"][:, 2]):
        raise ValueError("unexpected shared or down rows")
    if not np.array_equal(
        tensor["sg"], np.stack([ref("signs.in"), ref("signs.out")]).astype("<f2")
    ):
        raise ValueError("bad layer signs")
    for e in range(288):
        off, unused, start, count, width, first = map(int, table[e])
        if (off, unused, start, count, width, first) != (
            e * 8 * 2 * UNIT,
            0,
            8 * e,
            8,
            WIDTH,
            8 * rank,
        ):
            raise ValueError(f"{layer}/{e} bad native offset")
        for b in range(8):
            h = b + rank * 8
            for p in (0, 1):
                lo = off + (2 * b + p) * UNIT
                data = tensor["fc1"][lo : lo + UNIT]
                chan = tensor["v2"][start + b, p]
                scale = tensor["v1b"][start + b, p]
                chk = xxhash.xxh64(data)
                chk.update(chan)
                chk.update(scale)
                if chk.intdigest() != int(tchk[e, p, h]):
                    raise ValueError(f"{layer}/{e}/{p}/{h} checksum mismatch")
                d = hashlib.sha256(data)
                d.update(chan)
                d.update(scale)
                unit_digests[e, p, h] = np.frombuffer(d.digest(), "u1")


def emit(group, work, download):
    start = time.monotonic()
    layer = download["layer"]
    cb = download["codebook"]
    src_index = work / f"exlr8-layer-{layer:03d}.index.safetensors"
    ref, _ = index_data(src_index)
    experts = list(range(288))
    units = np.zeros((288, 2, 16, 32), dtype="u1")
    ranks = []
    for rank in range(2):
        r = prepare.build(
            work, group, layer, WIDTH, ref, cb, experts, rank, contiguous=True
        )
        readback(group, rank, layer, ref, cb, units)
        ranks.append(r)
    units.tofile(group / "unit-sha256.bin")
    shutil.copyfile(src_index, group / "release.index.safetensors")
    rec = dict(
        model=download["model"],
        revision=REV,
        gr8=GR8,
        width=WIDTH,
        layer=layer,
        codebook=cb,
        ownership="stock-contiguous",
        experts=experts,
        calls=[],
        ranks=ranks,
        unit_digests_sha256=digest(group / "unit-sha256.bin"),
        order="unit-sha256.bin: [expert, gate/up, global half, SHA256(code || FP16 channel scales || FP16 block scales)]",
        source_units=288 * 2 * 16,
        index_sha256=download["index_sha256"],
        width_header_sha256=download["width_header_sha256"],
    )
    (group / "receipt.json").write_text(json.dumps(rec, sort_keys=True) + "\n")
    return time.monotonic() - start


def verify_path(group, rank):
    subprocess.run(
        ["sha256sum", "--quiet", "-c", f"SHA256SUMS.rank{rank}"], cwd=group, check=True
    )
    data = json.loads((group / "receipt.json").read_text())
    if (
        data["width"] != WIDTH
        or data["source_units"] != 9216
        or data["ownership"] != "stock-contiguous"
        or data["revision"] != REV
    ):
        raise ValueError(f"{group} invalid receipt")


def publish(staging, rank, layer):
    peer = PEER[rank]
    other = 1 - rank
    rel = f"erllama-tp/k{WIDTH}-serving-20261204/packs/l{layer:03d}/k{WIDTH}"
    loc = Path.home() / rel
    rem = rel + ".upload"
    common = ["unit-sha256.bin", "release.index.safetensors", "receipt.json"]
    for side in range(2):
        files = common + [f"rank{side}.pack", f"rank{side}.manifest.json"]
        (staging / f"SHA256SUMS.rank{side}").write_text(
            "".join(f"{digest(staging / name)}  {name}\n" for name in files)
        )
    subprocess.run(["ssh", peer, f"mkdir -p {rem}"], check=True)
    peer_files = common + [
        f"rank{other}.pack",
        f"rank{other}.manifest.json",
        f"SHA256SUMS.rank{other}",
    ]
    subprocess.run(
        [
            "rsync",
            "-t",
            "--whole-file",
            "--partial",
            *[str(staging / p) for p in peer_files],
            f"{peer}:{rem}/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "ssh",
            peer,
            f"set -e; cd {rem}; sha256sum --quiet -c SHA256SUMS.rank{other}; "
            f"cd ..; if test -d k{WIDTH}; then cmp k{WIDTH}/receipt.json k{WIDTH}.upload/receipt.json; mv -f k{WIDTH}.upload/* k{WIDTH}/; rmdir k{WIDTH}.upload; else mv k{WIDTH}.upload k{WIDTH}; fi",
        ],
        check=True,
    )
    loc.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=loc.parent) as tmp:
        target = Path(tmp) / f"k{WIDTH}"
        target.mkdir()
        for name in common + [
            f"rank{rank}.pack",
            f"rank{rank}.manifest.json",
            f"SHA256SUMS.rank{rank}",
        ]:
            (staging / name).replace(target / name)
        verify_path(target, rank)
        if loc.exists():
            if (loc / "receipt.json").read_bytes() != (
                target / "receipt.json"
            ).read_bytes():
                raise ValueError(f"{loc}: incompatible existing pack")
            for entry in target.iterdir():
                entry.replace(loc / entry.name)
        else:
            target.replace(loc)


def prepare_source(scratch, layer):
    marker = scratch / f"layer-{layer:03d}" / "download.json"
    if marker.is_file():
        rec = json.loads(marker.read_text())
        if (
            rec["revision"] == REV
            and rec.get("width") == WIDTH
            and rec["routed_bytes"] == 288 * 2 * 16 * UNIT
        ):
            return marker.parent, rec
    return fetch(scratch, layer)


def run(rank, pilot_only):
    scratch = BASE / "scratch"
    scratch.mkdir(exist_ok=True)
    remain = [layer for layer in range(3, 45) if layer not in (18, 43)]
    plan = [(18, 43)[rank]] + ([] if pilot_only else remain[rank::2])
    receipts = BASE / "build-receipts"
    receipts.mkdir(exist_ok=True)
    for layer in plan.copy():
        note = receipts / f"layer-{layer:03d}.json"
        if note.exists():
            loc = BASE / "packs" / f"l{layer:03d}" / f"k{WIDTH}"
            verify_path(loc, rank)
            subprocess.run(
                [
                    "ssh",
                    PEER[rank],
                    f"cd erllama-tp/k{WIDTH}-serving-20261204/packs/l{layer:03d}/k{WIDTH} && sha256sum --quiet -c SHA256SUMS.rank{1 - rank}",
                ],
                check=True,
            )
            plan.remove(layer)
    if not plan:
        return
    with concurrent.futures.ThreadPoolExecutor(1) as network:
        staged = network.submit(prepare_source, scratch, plan[0])
        for i, layer in enumerate(plan):
            start = time.monotonic()
            work, transfer = staged.result()
            if i + 1 < len(plan):
                staged = network.submit(prepare_source, scratch, plan[i + 1])
            with tempfile.TemporaryDirectory(dir=scratch) as out:
                group = Path(out)
                build_s = emit(group, work, transfer)
                before = time.monotonic()
                publish(group, rank, layer)
                record = dict(
                    rank=rank,
                    host=socket.gethostname(),
                    layer=layer,
                    download=transfer,
                    build_s=round(build_s, 3),
                    publish_s=round(time.monotonic() - before, 3),
                    wall_s=round(time.monotonic() - start, 3),
                    available_disk_bytes=shutil.disk_usage(BASE).free,
                    completed_epoch=time.time(),
                )
            (receipts / f"layer-{layer:03d}.json").write_text(
                json.dumps(record, sort_keys=True) + "\n"
            )
            shutil.rmtree(work)
            print(f"L{layer:03d} both ranks OK: {json.dumps(record)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if socket.gethostname().split(".")[0] != ("gx10-fa8e", "gx10-e25e")[a.rank]:
        raise ValueError("wrong rank host")
    run(a.rank, a.pilot)
