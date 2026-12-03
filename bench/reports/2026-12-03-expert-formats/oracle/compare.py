"""Check an independently reconstructed projection against a native gate/up output."""
import argparse
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compare(golden, rank, width, call, path):
    raw = path.read_bytes()
    if len(raw) != 8 * 8 * 1024 * 4:
        raise ValueError(f"{path}: unexpected native tensor size")
    selected = [s for s in golden["samples"] if (s["rank"], s["width"], s["call"]) == (rank, width, call)]
    if not selected:
        raise ValueError(f"no independent projection for {rank}, K{width}, call {call}")
    results = []
    for s in selected:
        ref = s["values"]
        offset = (s["row"] * 8 + s["slot"]) * 1024 + s["offset"]
        got = struct.unpack_from(f"<{len(ref)}f", raw, offset * 4)
        if not all(map(math.isfinite, got)):
            raise ValueError("nonfinite activation on a routed lane")
        err2 = sum((a - b) ** 2 for a, b in zip(ref, got))
        ref2 = sum(a * a for a in ref)
        if not ref2:
            raise ValueError("zero reference block")
        results.append(dict(row=s["row"], slot=s["slot"], global_half=s["global_half"],
                            relative_l2=math.sqrt(err2 / ref2), peak_abs=max(abs(a-b) for a,b in zip(ref,got))))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int)
    p.add_argument("width", type=int)
    p.add_argument("call", type=int)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    golden = json.loads((HERE / "expected.json").read_text())
    results = compare(golden, args.rank, args.width, args.call, args.path)
    print(json.dumps(results, allow_nan=False))
    if any(row["relative_l2"] > 0.02 for row in results):
        raise SystemExit("native SwiGLU projection differs by more than 2% in relative L2")
