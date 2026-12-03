from pathlib import Path
import json, shlex, subprocess

here = Path(__file__).resolve().parent
job = Path.home() / "erllama-tp/nvfp4-WQRBsc"
cm = job / "cmake"
entry = next(
    v
    for v in json.loads((cm / "compile_commands.json").read_text())
    if v["file"].endswith("/mmq-few.cu")
)
src = Path(entry["file"]).parent
cmd = shlex.split(entry["command"])
cmd[cmd.index(entry["file"])] = str(here / "stream.cu")
cmd[cmd.index("-o") + 1] = str(here / "stream.o")
cmd.insert(1, "-I" + str(src))
subprocess.run(cmd, cwd=entry["directory"], check=True)
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-I" + str(src.parent.parent / "include"),
        "-I/usr/local/cuda/include",
        "-L/usr/local/cuda/lib64",
        "-Wl,-rpath,/usr/local/cuda/lib64",
        "probe.cpp",
        "stream.o",
        "-lcudart",
        "-ldl",
        "-o",
        "probe.so",
    ],
    cwd=here,
    check=True,
)
