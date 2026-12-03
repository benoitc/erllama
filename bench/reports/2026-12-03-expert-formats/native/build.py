"""Compile the two-rank GLM Flash replay without opening a CUDA context."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

root, output = (Path(s).resolve() for s in sys.argv[1:])
engine = root / 'engine'
tr3 = (engine / 'kernels/tr3.cuh').read_bytes()
if hashlib.sha256(tr3).hexdigest() != '4bd130d72d52b8bcd879033ac2488ea6947fbc53b0c3153bccdc69e5de8ded08':
    raise ValueError('unexpected gr8 reference source')
s = tr3.decode()
a = s.index('const __half* v2 = A.t_v2', s.index('void tr3_fc2_body('))
b = s.index('                const uint2 sr', s.index('const float4 gu1 = ', a))
parts = s[a:b]
for i, vec in enumerate(['x','y','z','w']):
    term = f'rnd_h(swiglu_f(gu0[{i}], gu1.{vec}))'
    assert term in s[b:b+1100]
    parts += f'                out[((m*8 + picks[slot*8+m])*A.B+b)*128+lane*4+{i}] = {term};\n'
parts += '            }\n        }\n'
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, 'reference.inc').write_text(parts)
    subprocess.run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17',
        '-gencode=arch=compute_121a,code=sm_121a','-DG6_NR=2','-DG6_MODEL_FLASH=1','-DG6_MX=8',
        '-I'+str(engine),'-I'+tmp,str(Path(__file__).with_name('replay.cu')),
        str(engine/'loader/devimage.cpp'),str(engine/'loader/g6pack.cpp'),'-lpthread',
        '-o',str(output)],check=True)
