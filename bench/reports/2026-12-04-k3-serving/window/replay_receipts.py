"""Materialize the original, checksummed replay receipts before reserving GPUs."""

import hashlib
import json
import os
import tarfile
from pathlib import Path


def copy_members(folder, digest, names, out):
    src = Path.home() / "erllama-tp/results" / folder / "evidence.tgz"
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, src
    remaining = dict(names)
    with tarfile.open(src, "r|gz") as archive:
        for member in archive:
            target = remaining.pop(member.name.removeprefix("./"), None)
            if target:
                assert member.isfile() and member.size < 10_000_000, member.name
                (out / target).write_bytes(archive.extractfile(member).read())
            if not remaining:
                break
    assert not remaining, remaining


out = Path("offline")
out.mkdir(exist_ok=False)
ranks = range(2)
stock = "afa6160cc1618125951f5b719590ccdf72525116fb3c87664c601ed6cf6eff0e"
plugin = "7423c3a42429a9437e0e21e6f49d130c2b59d250b7e65c75d1cb2b929c12475e"
copy_members(
    "exlr8-window-dec03-resident",
    stock,
    {
        "receipts/exit": "stock-controller.exit",
        **{f"result-r{r}/stock-check.csv": f"stock-r{r}.csv" for r in ranks},
    },
    out,
)
if os.environ.get("ERLLAMA_EXLR8_WIDTH", "3") == "4":
    native = os.environ.get("K3_NATIVE", "native")
    name = "k4-expected.json" if native == "native" else "k4-expected-sha2.json"
    expected = json.loads(Path(name).read_bytes())[0]
    build = {"plugin_sha256": expected["artifacts"][native + "/liberllama_k3.so"]}
    plugin = None  # The linked K4 process receipts are produced inside this window.
else:
    copy_members(
        "2026-12-04-k3-graph-replay",
        plugin,
        {
            "measurements.json": "replay-build.json",
            **{f"evidence/rank{r}/oracle.csv": f"plugin-r{r}.csv" for r in ranks},
            **{
                f"evidence/rank{r}/resident-samples.jsonl": f"guard-r{r}.jsonl"
                for r in ranks
            },
        },
        out,
    )
    build = json.loads((out / "replay-build.json").read_bytes())
(out / "plugin.sha256").write_text(build["plugin_sha256"] + "  liberllama_k3.so\n")
(out / "sources.json").write_text(
    json.dumps({"stock_archive": stock, "plugin_archive": plugin}) + "\n"
)
(out / "SHA256SUMS").write_text(
    "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(out.iterdir())
    )
)
