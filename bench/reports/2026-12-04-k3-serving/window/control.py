"""Validate the pack set, native GPU counters and frozen measurement artifacts."""

import csv
import hashlib
import os
import json
import re
from pathlib import Path


WIDTH = int(os.environ.get("ERLLAMA_EXLR8_WIDTH", "3"))
if WIDTH not in (3, 4):
    raise ValueError(f"unsupported EXLR8 width {WIDTH}")
ROOT = Path.home() / f"erllama-tp/k{WIDTH}-serving-20261204"
NATIVE = os.environ.get("K3_NATIVE", "native")
if NATIVE not in ("native", "native-sha2"):
    raise ValueError(f"unsupported plugin directory {NATIVE}")
PACKS = ROOT / "packs"
LAYERS = {"pilot": (18, 43), "full": tuple(range(3, 45))}
HEX = re.compile("[0-9a-f]{64}")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def collect_id(arm, rank, check_packs=False):
    lines = []
    for layer in LAYERS[arm]:
        loc = PACKS / f"l{layer:03d}/k{WIDTH}"
        receipt = loc / "receipt.json"
        manifest, pack = [
            loc / f"rank{rank}.{ext}" for ext in ("manifest.json", "pack")
        ]
        if check_packs:
            sums = (loc / f"SHA256SUMS.rank{rank}").read_text().splitlines()
            for path in (manifest, pack):
                values = [
                    s.split(maxsplit=1)[0]
                    for s in sums
                    if s.split(maxsplit=1)[1].lstrip(" *") == path.name
                ]
                require(
                    len(values) == 1
                    and HEX.fullmatch(values[0])
                    and sha(path) == values[0],
                    f"local checksum {path}",
                )
        lines.append(f"l{layer:03d}/k{WIDTH} {sha(receipt)}\n")
    content = "".join(lines).encode()
    require(
        content == (PACKS / f"{arm}.layers.sha256").read_bytes(),
        "wrong layer identity manifest",
    )
    identity = hashlib.sha256(content).hexdigest()
    require(
        identity == (PACKS / f"{arm}.identity").read_text().strip(),
        "incorrect common K3 identity",
    )
    return identity


def check_dispatch(arm, phase, out):
    if arm == "stock":
        require(not list(out.glob("rank*.csv")), "stock unexpectedly dispatched K3")
        return
    records = []
    for rank in [0, 1]:
        with (out / f"rank{rank}.csv").open() as f:
            rows = list(csv.DictReader(f))
            calls_by_layer = {i: [0, 0] for i in LAYERS[arm]}
            for r in rows:
                if r["layer"] == "layer":
                    continue
                layer, calls, count, bad = [
                    int(r[k]) for k in ("layer", "calls", "rows", "invalid")
                ]
                require(
                    layer in calls_by_layer and min(calls, count) > 0 and bad == 0,
                    f"invalid/unexpected native receipt: {r}",
                )
                calls_by_layer[layer][0] += calls
                calls_by_layer[layer][1] += count
            totals = set(map(tuple, calls_by_layer.values()))
            require(
                len(totals) == 1, f"unequal or missing layer dispatch: {calls_by_layer}"
            )
            calls, rowcount = totals.pop()
            require(calls > 0 and rowcount >= calls, "no verified K3 dispatch")
            records.append([calls, rowcount])
    require(records[0] == records[1], f"ranks executed different shapes: {records}")
    if phase == "shapes":
        require(
            records[0] == [3, 13]
            and [r["rows"] for r in json.loads((out / "shapes.json").read_bytes())]
            == [1, 4, 8],
            f"expected three known shapes: {records}",
        )
    if phase == "quality":
        docs = [
            json.loads(path.read_bytes())
            for path in out.glob("*.json")
            if path.stem not in ["dispatch"]
        ]
        require(
            len(docs) == 56 and sum(doc["decoded"] for doc in docs) == records[0][1],
            "native K3 covered fewer rows than the frozen scorer decoded",
        )
    if phase == "smoke" or phase.startswith("timed"):
        files = (
            [out / "http-smoke.json"]
            if phase == "smoke"
            else sorted(out.glob("[0-9]*.json")) + list(out.glob("first.json"))
        )
        require(files, "no HTTP records")
        counts = [json.loads(f.read_bytes())["rank_reductions"] for f in files]
        require(
            all(a == b and a > 0 and a % 90 == 0 for a, b in counts),
            "invalid rank reductions",
        )
        require(
            sum(a // 90 for a, b in counts) == records[0][0],
            f"K3 forwards disagree with physical reductions: {records} vs {counts}",
        )
    print(
        json.dumps(
            dict(
                arm=arm, phase=phase, rank_counts=records, layer_count=len(LAYERS[arm])
            )
        )
    )


def fixed(directory):
    a, b = [
        json.loads((directory / f"fixed-{i}/fixed.json").read_bytes()) for i in (1, 2)
    ]
    pairs = list(zip(a["decisions"], b["decisions"], strict=True))
    require(len(pairs) == 250, "invalid history length")
    require(
        all(len(left) == len(right) == 4 and left == right for left, right in pairs),
        "same-format fixed history disagrees",
    )
    require(
        len(a["states"]) == 4
        and all(len(s) == 2 for s in a["states"])
        and a["states"] == b["states"],
        "same-format state differs",
    )
    print("1000 same-format target decisions and 8 checkpoint digests agree")


def offline(root):
    require((root / "SHA256SUMS").is_file(), "missing offline evidence manifest")
    checks = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        source = (root / name).resolve()
        require(
            source.is_relative_to(root.resolve())
            and HEX.fullmatch(digest)
            and sha(source) == digest,
            f"bad offline evidence checksum: {name}",
        )
        checks[name.removeprefix("./")] = digest
    for rank in [0, 1]:
        require("plugin.sha256" in checks, "missing replayed plugin identity")
        require(
            "stock-controller.exit" in checks
            and (root / "stock-controller.exit").read_text().strip() == "0",
            "the archived Q4_K controller failed",
        )
        if WIDTH == 3:
            guard_name = f"guard-r{rank}.jsonl"
            require(guard_name in checks, "missing original plugin process monitor")
            finished = [
                event["job"]
                for line in (root / guard_name).read_text().splitlines()
                if (event := json.loads(line)).get("event") == "finished"
            ]
            # The replay guard publishes stdout only after the child exits successfully.
            require(
                sorted(finished) == [f"L18-rank{rank}", f"L43-rank{rank}"],
                "incomplete oracle processes",
            )
        q4 = f"stock-r{rank}.csv"
        k3 = f"plugin-r{rank}.csv"
        require(
            q4 in checks and k3 in checks,
            "offline gate requires checksummed reports from both ranks",
        )
        inputs = json.loads(
            (Path(__file__).with_name(f"inputs-r{rank}.json")).read_bytes()
        )
        expected = {(r["call"], r["layer"]) for r in inputs}
        q4_rows = [
            tuple(map(int, t[1:]))
            for t in csv.reader((root / q4).open())
            if t and t[0] == "exact"
        ]
        require(
            len(expected) == len(q4_rows) == 16 and set(q4_rows) == expected,
            "archived Q4_K replay incomplete",
        )
        observed = set()
        dimensions = (1, 3, 7, 8, 9, 16, 19)
        counts = {}
        exits = []
        with (root / k3).open() as f:
            for row in csv.reader(f):
                if row and row[0] == "replay":
                    side, layer, n, v, values, changed = map(int, row[1:])
                    require(
                        side == rank and values == n * 8 * 1024 and changed == 0,
                        "K3 replay failed",
                    )
                    key = layer, n, v
                    require(key not in observed, "duplicate replay")
                    observed.add(key)
                if row and row[0] == "exit":
                    exits.append(tuple(map(int, row[1:])))
                if row and row[0] == "count":
                    side, layer, c, total = map(int, row[1:])
                    require(
                        side == rank
                        and layer not in counts
                        and c == len(dimensions) * 2
                        and total == 2 * sum(dimensions),
                        "incomplete native loop",
                    )
                    counts[layer] = True
        if WIDTH == 4:
            require(
                exits == [(rank, 18, 0), (rank, 43, 0)],
                "K4 oracle process did not finish",
            )
        require(
            set(counts) == {18, 43}
            and observed
            == {(layer, n, v) for layer in counts for n in dimensions for v in (0, 1)},
            "same-format K3 replay incomplete",
        )
    print(
        f"archived Q4_K and independent packed K{WIDTH} output checks passed on both ranks"
    )


def main():
    import sys

    cmd, arm, *args = sys.argv[1:]
    if cmd == "env":
        if arm == "stock":
            return
        r = int(args[0])
        d = Path(args[1])
        identity = collect_id(arm, r)
        print(
            f"ERLLAMA_EXLR8_WIDTH={WIDTH} ERLLAMA_K3_ROOT={PACKS} ERLLAMA_K3_PLUGIN={ROOT}/{NATIVE}/liberllama_k3.so ERLLAMA_K3_RANK={r} ERLLAMA_K3_LAYERS={'all' if arm == 'full' else '18,43'} ERLLAMA_K3_ID={identity} ERLLAMA_K3_STATS={d}/rank{r}.csv"
        )
    elif cmd == "readiness":
        print(collect_id(arm, int(args[0]), True))
    elif cmd == "dispatch":
        check_dispatch(arm, args[0], Path(args[1]))
    elif cmd == "fixed":
        fixed(Path(arm))
    elif cmd == "offline":
        offline(Path(arm))
    else:
        raise SystemExit("unknown command")


if __name__ == "__main__":
    main()
