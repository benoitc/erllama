import json, shlex, shutil, subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
job=Path.home()/'erllama-tp/nvfp4-WQRBsc'
cm=job/'cmake'
entry=next(x for x in json.loads((cm/'compile_commands.json').read_text()) if x['file'].endswith('/mmq-instance-q4_k.cu'))
src=Path(entry['file']).parent.parent
cuda='/usr/local/cuda'
shutil.copyfile(Path.home()/'erllama-tp/ab-v110-20261130/replay/layers.tsv',here/'layers.tsv')
for label, threads in [('stock',256),('warp_pair',128)]:
    inc=src
    if threads!=256:
        inc=here/'overlay'
        shutil.copytree(src,inc,dirs_exist_ok=True)
        f=inc/'mmq-config-ampere.cuh'
        old='CASE(GGML_TYPE_Q4_K, 256, 1, 128,   8, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, true, false);'
        s=f.read_text()
        assert s.count(old)==1
        f.write_text(s.replace(old,old.replace('256, 1','128, 1')))
        # Specialize the one replay shape only. Each physical warp computes two 16×8
        # tiles using shared activation fragments and an independent accumulator for each.
        def in_func(file, fn, stop, edits):
            path = inc/file
            text = path.read_text()
            i=text.index(fn);j=text.index(stop,i+len(fn))
            part=text[i:j]
            if '#else\n    typedef tile<16,  8, int> tile_A;' in part:
                k=part.index('#else\n    typedef tile<16,  8, int> tile_A;')
            else:
                k=0
            before, body=part[:k],part[k:]
            for old,new in edits:
                assert body.count(old)==1,old
                body=body.replace(old,new)
            path.write_text(text[:i]+before+body+text[j:])
        in_func('mmq-vec-dot.cuh','void ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma(','// Used for NVFP4',[
            ('= ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);','= 32;'),
            ('    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);','    // Both fragments use the same eight RHS columns.'),
            ('const int i0 = (threadIdx.y/ntx)*rows_per_warp;','const int i0 = threadIdx.y*rows_per_warp;')])
        in_func('mmq.cuh','void ggml_cuda_mmq_write_back_mma(','// TODO remove this struct',[
            ('= ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);','= 32;'),
            ('const int i0 = (threadIdx.y / ntx) * (ntx*tile_C::I);','const int i0 = threadIdx.y * rows_per_warp;'),
            ('const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);','const int j = j0 + tile_C::get_j(l);')])
    cmd=shlex.split(entry['command'])
    cmd[cmd.index(entry['file'])]=str(here/'kernel.cu')
    cmd[cmd.index('-o')+1]=str(here/(label+'.o'))
    cmd[1:1]=['-DKERNEL='+label,'-DEXPECTED_THREADS='+str(threads),'-I'+str(inc),'-I'+str(src)]
    subprocess.run(cmd,cwd=entry['directory'],check=True)
link=shlex.split((cm/'CMakeFiles/erllama_nif.dir/link.txt').read_text())
libs=link[link.index('llama.cpp/ggml/src/libggml.a'):]
subprocess.run(['/usr/bin/c++','-std=c++17','-O2','-I'+cuda+'/include',str(here/'run.cpp'),str(here/'stock.o'),str(here/'warp_pair.o'),'-o',str(here/'stock'),'-Wl,--start-group',*libs,'-Wl,--end-group','-pthread'],cwd=cm,check=True)
