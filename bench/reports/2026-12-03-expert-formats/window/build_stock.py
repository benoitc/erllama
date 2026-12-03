"""Build the archived Q4_K replay kernel against the same candidate tree; no device access."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess

here = Path(__file__).resolve().parent
tp = Path.home() / "erllama-tp"
cm = tp / "nvfp4-WQRBsc/cmake"
entry = next(
    c
    for c in json.loads((cm / "compile_commands.json").read_text())
    if c["file"].endswith("/mmq-instance-q4_k.cu")
)
cmd = shlex.split(entry["command"])
cmd[cmd.index(entry["file"])] = str(here / "kernel.cu")
cmd[cmd.index("-o") + 1] = str(here / "stock.o")
cmd[1:1] = [
    "-DKERNEL=stock",
    "-DEXPECTED_THREADS=256",
    "-I" + str(Path(entry["file"]).parent.parent),
]
subprocess.run(cmd, cwd=entry["directory"], check=True)
link = shlex.split((cm / "CMakeFiles/erllama_nif.dir/link.txt").read_text())
libs = link[link.index("llama.cpp/ggml/src/libggml.a") :]
subprocess.run(
    [
        "/usr/bin/c++",
        "-std=c++17",
        "-O2",
        "-I/usr/local/cuda/include",
        str(here / "q4_stock.cpp"),
        str(here / "stock.o"),
        "-o",
        str(here / "stock"),
        "-Wl,--start-group",
        *libs,
        "-Wl,--end-group",
        "-pthread",
    ],
    cwd=cm,
    check=True,
)
shutil.copyfile(tp / "ab-v110-20261130/replay/layers.tsv", here / "layers.tsv")
