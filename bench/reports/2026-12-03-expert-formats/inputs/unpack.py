"""Reconstruct float32 inputs from one rank's archived Q4_K MMQ gate/up calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

TOKENS, SLOTS, HIDDEN, EXPERTS = 8, 8, 4096, 288
ROWS = TOKENS * SLOTS
TILES = 296
GROUP = 32
QBLOCK = 128
BYTES_PER_BLOCK = 144
OUT_BYTES = ROWS * 1024 * 4
WAVES = (3, 9, 19, 32)
LAYERS = {1: 4, 15: 18, 28: 31, 40: 43}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def half_ulp(x):
    return max(2.0**-24, 2.0**(math.frexp(abs(x))[1] - 11))


def unpack_token(packed):
    out = bytearray()
    for b in range(0, len(packed), BYTES_PER_BLOCK):
        for j in range(QBLOCK // GROUP):
            scale, total = struct.unpack_from('<ee', packed, b + j * 4)
            q = struct.unpack_from('<32b', packed, b + 16 + j * GROUP)
            require(math.isfinite(scale) and scale >= 0 and math.isfinite(total), 'invalid half')
            require(max(map(abs, q)) == 127 or (scale == 0 and not any(q)), 'invalid scale group')
            qsum = sum(q)
            # d and d*sum(q) were independently rounded to half.
            error = abs(scale * qsum - total)
            bound = 0.5 * (abs(qsum) * half_ulp(scale) + half_ulp(total))
            require(error <= bound + 2.0**-22 * abs(total), 'inconsistent DS4 scale/sum')
            out.extend(struct.pack('<32f', *(scale * x for x in q)))
    require(len(out) == HIDDEN * 4, 'wrong output shape')
    return out


def unpack_call(blob, sample):
    payload_offset = ROWS * 4 + TILES * 16
    packed_size = HIDDEN // QBLOCK * ROWS * BYTES_PER_BLOCK
    require(len(blob) == payload_offset + packed_size + OUT_BYTES, 'wrong capture size')
    dest = struct.unpack_from('<64i', blob)
    require(sorted(dest) == list(range(ROWS)), 'invalid destination map')
    routes = [-1] * ROWS
    for expert, start, end, _ in struct.iter_unpack('<4i', blob[ROWS * 4:payload_offset]):
        if start == end:
            continue
        require(0 <= start < end <= ROWS and 0 <= expert < EXPERTS, 'invalid tile')
        for d in dest[start:end]:
            require(routes[d] == -1, 'overlapping tiles')
            routes[d] = expert
    packed = blob[payload_offset:-OUT_BYTES]
    require(sha(packed) == sample['activation_sha'], 'packed activation SHA')
    require(sha(blob[-OUT_BYTES:]) == sample['output_sha'], 'archived output SHA')
    require(sha(str(routes).encode('ascii')) == sample['route_sha'], 'archive routing SHA')
    require(-1 not in routes and len(set(routes)) == sample['distinct'], 'missing routes')
    compact_rows = [None] * TOKENS
    for compact, d in enumerate(dest):
        token = d // SLOTS
        start = compact * BYTES_PER_BLOCK
        row = b''.join(packed[i:i+BYTES_PER_BLOCK] for i in
                       range(start, packed_size, ROWS * BYTES_PER_BLOCK))
        if compact_rows[token] is not None:
            require(compact_rows[token] == row, 'expert slots disagree on broadcast input')
        compact_rows[token] = row
    for t in range(TOKENS):
        require(len(set(routes[SLOTS*t:SLOTS*(t+1)])) == SLOTS, 'repeated top-8 expert')
    return b''.join(unpack_token(row) for row in compact_rows), struct.pack('<64i', *routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--expect', type=Path, help='verify generated hashes against the saved rank manifest')
    args = parser.parse_args()
    samples = json.loads((args.capture_dir / 'sample-summary.json').read_text())['samples']
    calls = sorted(42 * wave + ordinal for wave in WAVES for ordinal in LAYERS)
    require(sorted(row['call'] for row in samples) == calls, 'unexpected call set')
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in sorted(samples, key=lambda x:x['call']):
        call = row['call']
        stem = f'input-{call:04d}'
        blob = (args.capture_dir / (stem + '.bin')).read_bytes()
        activations, routes = unpack_call(blob, row)
        records.append(dict(call=call, layer=LAYERS[call % 42], wave=call // 42,
                            capture_sha256=sha(blob), packed_sha256=row['activation_sha'],
                            source_output_sha256=row['output_sha'], distinct=row['distinct'],
                            f32le_sha256=sha(activations), routes_i32le_sha256=sha(routes)))
        if args.output_dir:
            (args.output_dir / (stem + '.f32le')).write_bytes(activations)
            (args.output_dir / (stem + '.routes.i32le')).write_bytes(routes)
    if args.expect:
        require(records == json.loads(args.expect.read_text()), 'reconstruction differs from saved fingerprints')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
