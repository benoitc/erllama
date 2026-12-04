import os
import runpy
import sys
from pathlib import Path
tp = Path.home() / "erllama-tp/k3-serving-20261204"
rank = int(sys.argv[1])
guard = runpy.run_path("resident_guard.py")
guarded = guard["guarded"]
need = guard["need"]
guarded.__globals__["need"] = lambda argv: need(["native", "--pack", argv[3]])
for layer, call in [(18,141),(43,166)]:
    pack = tp / f"packs/l{layer:03d}/k3/rank{rank}"
    native = tp / "native"
    cmd = [native/"k3_oracle",rank,layer,pack,native/f"fixtures/input-{call:04d}",native/f"fixtures/call-{call}.ref"]
    rc = guarded(f"L{layer}-rank{rank}",90,list(map(str,cmd)))
    if rc!=0: sys.exit(rc)
