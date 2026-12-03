import json, shlex, shutil, subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
job=Path.home()/'erllama-tp/nvfp4-WQRBsc'
cm=job/'cmake'
entry=next(x for x in json.loads((cm/'compile_commands.json').read_text()) if x['file'].endswith('/mmq-instance-q4_k.cu'))
src=Path(entry['file']).parent.parent
cuda='/usr/local/cuda'
shutil.copyfile(Path.home()/'erllama-tp/ab-v110-20261130/replay/layers.tsv',here/'layers.tsv')
for label, threads in [('stock',256),('four_warps',128)]:
    inc=src
    if threads!=256:
        inc=here/'overlay'
        shutil.copytree(src,inc,dirs_exist_ok=True)
        f=inc/'mmq-config-ampere.cuh'
        old='CASE(GGML_TYPE_Q4_K, 256, 1, 128,   8, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, true, false);'
        s=f.read_text()
        assert s.count(old)==1
        f.write_text(s.replace(old,old.replace('256, 1','128, 1')))
    cmd=shlex.split(entry['command'])
    cmd[cmd.index(entry['file'])]=str(here/'kernel.cu')
    cmd[cmd.index('-o')+1]=str(here/(label+'.o'))
    cmd[1:1]=['-DKERNEL='+label,'-DEXPECTED_THREADS='+str(threads),'-I'+str(inc),'-I'+str(src)]
    subprocess.run(cmd,cwd=entry['directory'],check=True)
link=shlex.split((cm/'CMakeFiles/erllama_nif.dir/link.txt').read_text())
libs=link[link.index('llama.cpp/ggml/src/libggml.a'):]
subprocess.run(['/usr/bin/c++','-std=c++17','-O2','-I'+cuda+'/include',str(here/'run.cpp'),str(here/'stock.o'),str(here/'four_warps.o'),'-o',str(here/'run'),'-Wl,--start-group',*libs,'-Wl,--end-group','-pthread'],cwd=cm,check=True)
subprocess.run(['/usr/bin/c++','-std=c++17','-O2','-fPIC','-shared','-I'+str(src.parent.parent/'include'),'-I'+cuda+'/include',str(here/'probe.cpp'),'-L'+cuda+'/lib64','-Wl,-rpath,'+cuda+'/lib64','-lcudart','-ldl','-o',str(here/'probe.so')],check=True)
