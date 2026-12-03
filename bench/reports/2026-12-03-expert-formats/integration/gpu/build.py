"""Use the exact include tree, static libraries and CUDA link order of the candidate NIF."""
import json
from pathlib import Path
import shlex
import subprocess

d = Path(__file__).resolve().parent
cm = Path.home() / "erllama-tp/nvfp4-WQRBsc/cmake"
commands = json.loads((cm / "compile_commands.json").read_text())
include = Path(next(c["file"] for c in commands if c["file"].endswith("/ggml.c"))).parents[1] / "include"
link = shlex.split((cm / "CMakeFiles/erllama_nif.dir/link.txt").read_text())
libs = link[link.index("llama.cpp/ggml/src/libggml.a"):]
subprocess.run(["/usr/bin/c++", "-std=c++17", "-O2", "-I"+str(include), str(d/"down.cpp"),
                "-o", str(d/"down"), "-Wl,--start-group", *libs, "-Wl,--end-group",
                "-Wl,-rpath,"+str(Path.home()/"erllama-tp/nccl/lib"), "-pthread"], cwd=cm, check=True)
