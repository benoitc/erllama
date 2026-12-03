"""Fingerprint a gate and up unit from each TP rank on two routed experts, on CPU.

Usage: python exlr8_reference.py /path/to/pinned/exlr8 /path/to/temporary/cache /path/to/decode_tiles /path/to/unpacked-inputs
Requires curl, CPU PyTorch, pytest, xxhash and numpy.
"""
import argparse
import concurrent.futures
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

MODEL = "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4"
REVISION = "dd31288aa3a2a29456d682e4b135548b596c70f7"
REFERENCE = "4376bd61769ec81e21a630d91e00d673af5bb6ee"
# The first active expert in archived calls 127 and 166.
CASES = [(4, 8), (43, 2)]


def fetch(path, cap, span=None):
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{path}"
    cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", "120",
           "--max-filesize", str(cap)]
    if span is not None:
        start, end = span
        url += f"?bytes={start}-{end}"
        cmd += ["--range", f"{start}-{end}"]
    data = subprocess.check_output(cmd + [url])
    if span is not None and len(data) != end - start + 1:
        raise ValueError(f"{path}: incomplete range")
    return data


def prepare(root, case):
    layer, expert = case
    base = f"exlr8-layer-{layer:03d}"
    name = f"{base}.index.safetensors"
    expected, size = fetch(f"hashes/{name}.sha256", 1024).split()[:2]
    index_data = fetch(f"experts/{name}", int(size))
    if len(index_data) != int(size) or hashlib.sha256(index_data).hexdigest() != expected.decode():
        raise ValueError(f"{name}: index checksum mismatch")
    (root / "experts" / name).write_bytes(index_data)
    index = codec.SafeFile(root / "experts" / name)
    for k in (2, 3, 4):
        name = f"{base}.k{k}.safetensors"
        header = fetch(f"experts/{name}", 65536, (0, 65535))
        if struct.unpack_from("<Q", header)[0] != 65528:
            raise ValueError(f"{name}: unexpected header")
        offsets = index.get(f"k{k}.index")
        with (root / "experts" / name).open("wb") as file:
            file.write(header)
            for p in (0, 1):
                # Full units, one per owner, in the published file layout.
                start, size = map(int, offsets[expert, p, 0].tolist())
                second, size2 = map(int, offsets[expert, p, 1].tolist())
                if (size, second, size2) != (65536 * k, start + size, size):
                    raise ValueError("unexpected unit layout")
                file.seek(start)
                file.write(fetch(f"experts/{name}", 2 * size, (start, start + 2 * size - 1)))
    return expected.decode()


def measure(root, case, decoder, inputs):
    layer, expert = case
    data = codec.ExpertLayer(root, layer)
    call = {4: 127, 43: 166}[layer]
    expected = next(r for r in json.loads((Path(__file__).parent / "inputs/rank0.json").read_text())
                    if r["call"] == call)
    def matrix(suffix, digest, dtype):
        raw = (inputs / f"input-{call:04d}.{suffix}").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[digest]:
            raise ValueError(f"{suffix}: unexpected archive contents")
        return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(8, -1)

    x = matrix("f32le", "f32le_sha256", torch.float32)
    routes = matrix("routes.i32le", "routes_i32le_sha256", torch.int32)
    token_rows = torch.where((routes == expert).any(dim=1))[0]
    if token_rows.numel() == 0:
        raise ValueError("archive does not route to this expert")
    rows = []
    for k in (2, 3, 4):
        store, cb, _ = data.trellis_file(k)
        for p, proj in enumerate(("gate", "up")):
            for h in (0, 1):
                off, size = data.t[f"k{k}.index"][expert, p, h].tolist()
                unit = store.read(off, size)
                tile = unit[:32 * k]
                raw = tile.reshape(1, -1)
                got = codec.decode_tiles(raw, k, cb).reshape(16, 16)
                oracle = spec.spec_decode(tile.tolist(), k, cb)
                if got.numpy().tobytes() != oracle.numpy().tobytes():
                    raise ValueError("scalar tile reference disagrees")
                tiles = unit.reshape(-1, 32 * k)
                ref_bytes = b"".join(codec.decode_tiles(chunk, k, cb).numpy().tobytes()
                                     for chunk in tiles.split(128))
                native_bytes = subprocess.check_output(
                    [decoder, str(k), cb], input=unit.numpy().tobytes())
                if native_bytes != ref_bytes:
                    raise ValueError(f"{case} {proj} K{k} half {h}: native vs reference mismatch")
                w = data.half(expert, proj, h, k, verify=True).contiguous()
                if tuple(w.shape) != (4096, 128) or not torch.isfinite(w).all():
                    raise ValueError("invalid decoded unit")
                projected = (x[token_rows] @ w).contiguous()
                rows.append(dict(call=call, token_rows=token_rows.tolist(),
                                 projection_f32_sha256=hashlib.sha256(projected.numpy().tobytes()).hexdigest(),
                                 layer=layer, expert=expert, width=k, projection=proj,
                                 half=h, rank=(16*expert+h+layer) % 2, codebook=cb,
                                 raw_bytes=size, raw_sha256=hashlib.sha256(unit.numpy().tobytes()).hexdigest(),
                                 tiles_f32_sha256=hashlib.sha256(ref_bytes).hexdigest(),
                                 weight_f32_sha256=hashlib.sha256(w.numpy().tobytes()).hexdigest()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    rev = subprocess.check_output(["git", "-C", str(args.reference), "rev-parse", "HEAD"], text=True).strip()
    if rev != REFERENCE:
        raise ValueError("unexpected EXLR8 reference revision")
    sys.path.insert(0, str(args.reference.resolve() / "loader"))
    import torch
    import exlr8 as codec
    import test_exlr8 as spec

    torch.set_num_threads(1)
    (args.cache / "experts").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        indices = list(pool.map(lambda case: prepare(args.cache, case), CASES))
    results = [r for case in CASES for r in measure(args.cache, case, args.decoder.resolve(), args.inputs)]
    print(json.dumps(dict(model=MODEL, revision=REVISION, reference=rev, torch=torch.__version__,
                          index_sha256=indices, samples=results), indent=2))
