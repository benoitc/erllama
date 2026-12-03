"""Write a tar stream of the two expert samples to stdout, reading selected bytes only."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tarfile

REV = '76c0b5173166d2795dd48860f45d8224817f894c'
ROOT = Path.home() / '.cache/aevonix-glm53/model'


def add(tar, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    tar.addfile(member, io.BytesIO(data))


def main():
    index = json.loads((ROOT / 'model.safetensors.index.json').read_text())['weight_map']
    receipts = ROOT / '.cache/huggingface/download'
    manifest = {'revision': REV, 'pieces': {}}
    expected = {'mcg': ('I32', None), 'suh': ('F16', [4096]),
                'svh': ('F16', [2048]), 'trellis': ('I16', [256, 128, 64])}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as tar:
        for layer, expert in [(4, 8), (43, 2)]:
            for proj in ['gate', 'up']:
                prefix = f'model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.'
                for key, (dtype, shape) in expected.items():
                    shard = index[prefix + key]
                    revision, etag, _ = (receipts / (shard + '.metadata')).read_text().splitlines()
                    assert revision == REV
                    with (ROOT / shard).open('rb') as f:
                        size, = struct.unpack('<Q', f.read(8))
                        header = json.loads(f.read(size))
                        info = header[prefix + key]
                        begin, end = info['data_offsets']
                        assert info['dtype'] == dtype and (shape is None or info['shape'] == shape)
                        start = 8 + size + begin
                        def piece(offset, count):
                            assert offset >= 0 and offset + count <= end - begin
                            f.seek(start + offset)
                            data = f.read(count)
                            assert len(data) == count
                            return data
                        if key == 'trellis':
                            # Output halves 0 and 1 occupy tile columns 0..15 in each k tile.
                            data = b''.join(piece(kt * 128 * 128, 16 * 128) for kt in range(256))
                        elif key == 'svh':
                            data = piece(0, 256 * 2)
                        elif key == 'suh':
                            data = piece(0, 4096 * 2)
                        else:
                            data = piece(0, 4)
                            assert struct.unpack('<I', data) == (0xCBAC1FED,)
                    name = f'l{layer}-e{expert}-{proj}.{key}'
                    add(tar, name, data)
                    manifest['pieces'][name] = dict(tensor=prefix + key, shard=shard,
                        shard_recorded_etag=etag, tensor_offsets=[begin, end], bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest())
        add(tar, 'manifest.json', (json.dumps(manifest, indent=2)+'\n').encode())


if __name__ == '__main__':
    main()
