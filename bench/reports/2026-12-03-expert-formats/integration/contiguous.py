"""Repack two K3 layers from the checked local unit cache and verify the resulting TP lanes."""

import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "packs"))
import prepare  # noqa: E402
from check import validate_pair  # noqa: E402

CASES = (18, 43)


def index_reader(idx):
    with idx.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))

    def tensor(key):
        entry = hdr[key]
        return np.memmap(
            idx,
            prepare.DTYPES[entry["dtype"]],
            mode="r",
            offset=8 + n + entry["data_offsets"][0],
            shape=tuple(entry["shape"]),
        )

    return tensor


def stock_ownership(dirpath):
    cases = []
    for rank in range(2):
        file = dirpath / f"rank{rank}.csv"
        with file.open() as f:
            rows = list(csv.DictReader(f))
        chosen = {}
        for row in rows:
            layer, call, side = (int(row[k]) for k in ("layer", "call", "half"))
            if side != rank:
                raise ValueError(f"Q4_K lookup for rank {rank}: {row}")
            chosen.setdefault(layer, set()).add(call)
        if set(chosen) != {4, 18, 31, 43} or any(
            len(calls) != 4 for calls in chosen.values()
        ):
            raise ValueError("incomplete stock control")
        cases.append(
            dict(
                rank=rank,
                sha256=prepare.file_hash(file),
                half=rank,
                layers={
                    layer: sorted(calls) for layer, calls in sorted(chosen.items())
                },
            )
        )
    return cases


def stock_halves(rank):
    return [
        int(channel // 128)
        for channel in np.arange(2048, dtype="<i4").reshape(2, 1024)[rank, ::128]
    ]


def repack(args, layer, ownership):
    source_dir = args.striped / f"l{layer:03d}" / "k3"
    source = json.loads((source_dir / "receipt.json").read_text())
    archived = HERE.parent / "packs" / "receipts" / f"l{layer:03d}-k3.json"
    if (source_dir / "receipt.json").read_bytes() != archived.read_bytes():
        raise ValueError("source receipt differs from the archived one")
    selected, calls = prepare.route_union(args.inputs, layer)
    if (
        source["experts"] != selected
        or source["calls"] != calls
        or any(calls != arm["layers"][layer] for arm in ownership)
    ):
        raise ValueError("source inputs differ")
    idx = args.cache / f"exlr8-layer-{layer:03d}.index.safetensors"
    with (args.cache / f"exlr8-layer-{layer:03d}.k3.safetensors").open("rb") as f:
        header_sha = prepare.sha(f.read(65536))
    if (
        prepare.file_hash(idx) != source["index_sha256"]
        or header_sha != source["width_header_sha256"]
    ):
        raise ValueError("unverified cached Flash index or source width header")
    group = args.output / f"l{layer:03d}" / "k3"
    group.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=group) as t:
        temp = Path(t)
        ranks = [
            prepare.build(
                args.cache,
                temp,
                layer,
                3,
                index_reader(idx),
                source["codebook"],
                selected,
                r,
                contiguous=True,
            )
            for r in range(2)
        ]
        receipt = dict(
            source,
            ranks=ranks,
            ownership="stock-contiguous",
            stock_rank0_channel_range=[0, 1024],
            stock_rank1_channel_range=[1024, 2048],
        )
        (temp / "receipt.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
        check = validate_pair(
            args.cache,
            temp,
            args.inputs,
            lambda _expert, _layer, _world, rank: stock_halves(rank),
        )
        for f in temp.iterdir():
            f.replace(group / f.name)
    return check


def projection_probe(args, layer):
    import torch
    import exlr8

    torch.set_num_threads(1)
    group = args.output / f"l{layer:03d}" / "k3"
    receipt = json.loads((group / "receipt.json").read_text())
    call = receipt["calls"][0]
    rec = next(
        r
        for r in json.loads((HERE.parent / "inputs" / "rank0.json").read_text())
        if r["call"] == call
    )
    routes = (args.inputs / "out0" / f"input-{call:04d}.routes.i32le").read_bytes()
    activ = (args.inputs / "out0" / f"input-{call:04d}.f32le").read_bytes()
    if (prepare.sha(routes), prepare.sha(activ)) != (
        rec["routes_i32le_sha256"],
        rec["f32le_sha256"],
    ):
        raise ValueError("changed captured input")
    e = int(np.frombuffer(routes, "<i4")[0])
    x = torch.from_numpy(np.frombuffer(activ, "<f4").copy().reshape(8, 4096)[0:1])
    ref = exlr8.ExpertLayer(args.cache.parent, layer)
    samples = []
    original = []
    rank_results = []
    for rank in range(2):
        pack = group / f"rank{rank}.pack"
        man = json.loads((group / f"rank{rank}.manifest.json").read_text())
        data = {}
        for t in man["tensors"]:
            name = t["name"].split(".")[-1]
            data[name] = np.memmap(
                pack,
                {"u8": "u1", "i64": "<i8", "f16": "<f2"}[t["dtype"]],
                mode="r",
                offset=t["offset"],
                shape=tuple(t["shape"]),
            )
        first, _, base, n, k, start = map(int, data["table"][e])
        if n != 8 or k != 3 or start != rank * 8:
            raise ValueError("bad consumer row")
        rank_output = []
        for i in range(n):
            h = rank * 8 + i
            wg = []
            ref_wg = []
            for p, pname in enumerate(("gate", "up")):
                unit = 65536 * k
                pos = first + (2 * i + p) * unit
                raw = torch.from_numpy(data["fc1"][pos : pos + unit].copy())
                scales = torch.from_numpy(data["v1b"][base + i, p].copy()).float()
                signs = torch.from_numpy(data["sg"][0].copy()).float()
                chan = torch.from_numpy(data["v2"][base + i, p].copy())
                tiles = exlr8.tiles_out_major(raw, k, 4096, 128, receipt["codebook"])
                decoded = exlr8.reconstruct(
                    tiles, signs * scales.repeat_interleave(128), chan
                )
                source = ref.half(e, pname, h, k, verify=True)
                if not torch.equal(decoded.view(torch.int32), source.view(torch.int32)):
                    raise ValueError(
                        f"decoded weights differ L{layer} r{rank} unit {i} {pname}"
                    )
                wg.append((x @ decoded.contiguous()).flatten())
                ref_wg.append((x @ source.contiguous()).flatten())

            def act(gu):
                return torch.nn.functional.silu(gu[0].clamp(max=10)) * gu[1].clamp(
                    -10, 10
                )

            rank_output.append(act(wg))
            original.append(act(ref_wg))
        rank_results.append(torch.cat(rank_output))
        samples.append(
            dict(
                rank=rank,
                first_global_channel=start * 128,
                channel_count=1024,
                activation_sha256=prepare.sha(rank_results[-1].numpy().tobytes()),
            )
        )
    global_act = torch.cat(original)
    if not torch.equal(
        torch.cat(rank_results).view(torch.int32), global_act.view(torch.int32)
    ):
        raise ValueError("SwiGLU channel order differs")
    striped = torch.cat(
        [
            torch.cat([v for h, v in enumerate(original) if (h + layer) % 2 == rank])
            for rank in range(2)
        ]
    )
    diff = int(torch.count_nonzero(striped != global_act))
    if diff == 0:
        raise ValueError("negative-control failed to detect wrong ownership")
    return dict(
        layer=layer,
        codebook=receipt["codebook"],
        call=call,
        token=0,
        top_k_slot=0,
        expert=e,
        weights_per_projection=4096 * 2048,
        source_vs_contiguous_swiglu_changed=0,
        source_vs_striped_as_contiguous_swiglu_changed=diff,
        channels=2048,
        global_activation_sha256=prepare.sha(global_act.numpy().tobytes()),
        ranks=samples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "gr8",
        "quantizer",
        "cache",
        "striped",
        "inputs",
        "stock",
        "output",
        "results",
    ):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.output.resolve().is_relative_to(a.striped.resolve()):
        raise ValueError("use a separate output directory")
    qr = json.loads((HERE.parent / "exlr8-reference.json").read_text())["reference"]
    for src, want in [(a.gr8, prepare.GR8), (a.quantizer, qr)]:
        if (
            subprocess.check_output(
                ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
            ).strip()
            != want
        ):
            raise ValueError(f"unexpected commit {src}")
    sys.path.insert(0, str(a.gr8.resolve()))
    sys.path.insert(0, str(a.quantizer.resolve() / "loader"))
    stocks = stock_ownership(a.stock)
    checks = []
    for layer in CASES:
        checks.append(repack(a, layer, stocks))
        print(f"K3 L{layer}: routed units verified", flush=True)
    examples = [projection_probe(a, layer) for layer in CASES]
    out = dict(
        quantizer=qr,
        gr8=prepare.GR8,
        checkpoint=prepare.REV,
        stock=stocks,
        readback=checks,
        cpu_projection_examples=examples,
    )
    a.results.write_text(json.dumps(out, indent=2) + "\n")
