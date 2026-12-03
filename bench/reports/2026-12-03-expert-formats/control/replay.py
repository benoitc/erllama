"""Reproduce the two deployed EXL3 control experts on a single CPU."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REFERENCE_SHA = '072b5233f0e1ec39615a70416a865ca3fbf3043669aa7dc9c5597cd132e8d45d'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f'{path.name}: unexpected SHA-256')
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exllamav3', type=Path)
    parser.add_argument('sample_dir', type=Path)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('--projections', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.projections:
        args.projections.mkdir(parents=True, exist_ok=True)
    ref_file = args.exllamav3 / 'tests/testlib/trellis.py'
    checked(ref_file, REFERENCE_SHA)
    spec = importlib.util.spec_from_file_location('reference_trellis', ref_file)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    records = json.loads((HERE / 'source.json').read_text())['pieces']
    inputs = json.loads((HERE.parent / 'inputs' / 'rank0.json').read_text())
    out = []
    for layer, expert, call in [(4, 8, 127), (43, 2, 166)]:
        manifest = next(row for row in inputs if row['call'] == call)
        stem = f'input-{call:04d}'
        q = checked(args.inputs / (stem + '.f32le'), manifest['f32le_sha256'])
        r = checked(args.inputs / (stem + '.routes.i32le'), manifest['routes_i32le_sha256'])
        x = torch.frombuffer(bytearray(q), dtype=torch.float32).reshape(8, 4096)
        routes = np.frombuffer(r, dtype='<i4').reshape(8, 8)
        rows = np.where((routes == expert).any(axis=1))[0].tolist()
        assert rows
        for proj in ['gate', 'up']:
            prefix = f'l{layer}-e{expert}-{proj}.'
            def read_part(name, dtype):
                key = prefix + name
                raw = checked(args.sample_dir / key, records[key]['sha256'])
                return np.frombuffer(raw, dtype=dtype).copy()
            assert read_part('mcg', '<u4').item() == 0xCBAC1FED
            packed = read_part('trellis', '<i2').reshape(256, 16, 64)
            suh = torch.from_numpy(read_part('suh', '<f2'))
            svh = torch.from_numpy(read_part('svh', '<f2'))
            for h in range(2):
                tiles = packed[:, 8*h:8*(h+1)].copy()
                words = ref.unpack(tiles, 4)
                assert np.array_equal(ref.pack(words, 4), tiles) and ref.is_tail_biting(words, 4)
                out_scales = svh[128*h:128*(h+1)]
                weight64 = ref.dequant(tiles, suh, out_scales, 4, 'mcg')
                weight = weight64.float().contiguous()
                projected = (x[rows] @ weight).contiguous()
                projected64 = x[rows].double() @ weight64
                assert torch.isfinite(projected).all() and torch.isfinite(projected64).all()
                diff = (projected.double() - projected64).abs()
                raw_y = projected.numpy().tobytes()
                if args.projections:
                    (args.projections / f'{prefix}h{h}.f32le').write_bytes(raw_y)
                out.append(dict(call=call, layer=layer, expert=expert, half=h, projection=proj,
                                channels=[128*h,128*(h+1)], token_rows=rows,
                                packed_tile_bytes=tiles.nbytes, packed_sha256=sha(tiles.tobytes()),
                                weight_f32_sha256=sha(weight.numpy().tobytes()),
                                projection_f32_sha256=sha(raw_y), max_abs_vs_f64=diff.max().item()))
    print(json.dumps(dict(torch=torch.__version__,numpy=np.__version__,reference_sha256=REFERENCE_SHA,
                          samples=out),indent=2))


if __name__ == '__main__':
    main()
