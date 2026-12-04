"""Generate independent Flash SwiGLU spot checks from the published quantizer."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path}: fingerprint mismatch")
    return bytearray(data)


def build(args):
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(args.quantizer.resolve() / "loader"))
    import exlr8

    references = json.loads((HERE.parent / "exlr8-reference.json").read_text())
    actual = subprocess.check_output(["git", "-C", str(args.quantizer), "rev-parse", "HEAD"], text=True).strip()
    if actual != references["reference"]:
        raise ValueError("unexpected quantizer reference")
    manifest = {r["call"]: r for r in json.loads((HERE.parent / "inputs/rank0.json").read_text())}
    samples = {}
    for entry in references["samples"]:
        call, layer, expert, k, half = (entry[key] for key in ["call", "layer", "expert", "width", "half"])
        src = manifest[call]
        x = torch.frombuffer(checked_bytes(args.inputs / f"input-{call:04d}.f32le", src["f32le_sha256"]),
                             dtype=torch.float32).reshape(8, 4096)
        routes = torch.frombuffer(checked_bytes(args.inputs / f"input-{call:04d}.routes.i32le",
                                  src["routes_i32le_sha256"]), dtype=torch.int32).reshape(8, 8)
        row, slot = torch.where(routes == expert)
        weight = exlr8.ExpertLayer(args.release, layer).half(expert, entry["projection"], half, k, verify=True)
        projection = (x[row] @ weight.contiguous()).contiguous()
        if hashlib.sha256(projection.numpy().tobytes()).hexdigest() != entry["projection_f32_sha256"]:
            raise ValueError("projection disagrees with screened quantizer reference")
        key = (entry["rank"], k, call, half)
        sample = samples.setdefault(key, dict(rows=row.tolist(), slots=slot.tolist(), expert=expert))
        sample[entry["projection"]] = projection

    out = []
    for (rank, k, call, half), sample in sorted(samples.items()):
        g = sample["gate"].clamp(max=10)
        value = torch.nn.functional.silu(g) * sample["up"].clamp(min=-10, max=10)
        for row, slot, block in zip(sample["rows"], sample["slots"], value.tolist(), strict=True):
            out.append(dict(call=call, rank=rank, width=k, row=row, slot=slot, expert=sample["expert"],
                            global_half=half, offset=0, values=block))
    return dict(model_revision=references["revision"], quantizer_revision=actual, samples=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("quantizer", "release", "inputs", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(build(args), separators=(",", ":"), allow_nan=False) + "\n")
