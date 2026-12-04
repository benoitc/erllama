"""One resident guarded call per layer, using the fixed rank's archived routes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess

d = Path.cwd()
tp = Path.home() / "erllama-tp"
rank = int(sys.argv[1])
assert rank in (0, 1)
spec = importlib.util.spec_from_file_location("resident_guard", d / "resident_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
native_need = guard.need
guard.need = lambda args: (864 * guard.MIB if args[0] == "./down" else native_need(args))
report = []
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(job, argv):
    if guard.guarded(job, 80, list(map(str, argv))) != 0:
        raise RuntimeError(job)

for call, layer in [(141, 18), (166, 43)]:
    pack = d / f"l{layer:03d}/k3" / f"rank{rank}"
    source = tp / f"exlr8-window-dec03-native/inputs/input-{call:04d}"
    out = d / f"result/call-{call}"
    ref = Path(str(out) + ".ref")
    new = Path(str(out) + ".native")
    cmd = [tp / "exlr8-replay-v1/bin/exlr8_replay", "--pack", pack, "--layer",
           layer, "--archive-input", source]
    run(f"producer-reference-{call}", [*cmd, "--reference", "--dump", ref])
    run(f"producer-native-{call}", [*cmd, "--expect", ref, "--dump", new])
    striped = [Path(f"result-r{r}/k3/call-{call}.reference.f32le").read_bytes() for r in (0,1)]
    assert all(len(s) == 64*1024*4 for s in striped)
    reordered = bytearray()
    for route in range(64):
        for half in range(rank*8, (rank+1)*8):
            owner = (half + layer) % 2
            start = route*4096 + (half//2)*512
            reordered.extend(striped[owner][start:start+512])
    wrong = striped[rank]
    original = new.read_bytes()
    assert ref.read_bytes() == original == reordered and original != wrong
    Path(str(out)+".reordered").write_bytes(reordered)
    Path(str(out)+".wrong").write_bytes(wrong)
    op = Path(str(out)+".down")
    shard = tp/"models/glm53-flash-q4k/GLM-5.3-Flash-Q4_K-00002-of-00002.gguf"
    ids = Path(str(source)+".routes.i32le")
    run(f"down-graph-{call}", ["./down",rank,layer,shard,ids,out,op])
    artifacts = {p.name:sha(p) for p in sorted(out.parent.glob(out.name+".*"))}
    assert artifacts[op.name+".native"] == artifacts[op.name+".reordered"]
    assert artifacts[op.name+".native"] != artifacts[op.name+".wrong"]
    report.append(dict(rank=rank,call=call,layer=layer,pack_manifest=sha(str(pack)+".manifest.json"),
                       striped_native_sha256=[hashlib.sha256(s).hexdigest() for s in striped],
                       routes_sha256=sha(ids),files=artifacts,ggml_graph_output_floats=64*4096,
                       native_vs_striped_reordered_equal=True,wrong_striped_control_differs=True))
Path("result/checked.json").write_text(json.dumps(report,indent=2)+"\n")
