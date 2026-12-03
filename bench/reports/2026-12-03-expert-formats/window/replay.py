"""One rank's replay phases and the two-rank timing decision. Each path is relative to the run."""

import array
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

TP = Path.home() / "erllama-tp"
ARCHIVE = TP / "results/2026-11-30-gate-replay"
PACKS = TP / "exlr8-replay-v1/packs"
ADAPTER = TP / "exlr8-replay-v1/bin/exlr8_replay"
N = 12


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def samples(rank):
    return json.loads(Path(f"rank{rank}.json").read_text())


def record(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(args, log, timeout=160):
    if os.getenv("EXLR8_RESIDENT") and (args[0] == "./stock" or args[0] == ADAPTER):
        args = [sys.executable, "-I", "resident_guard.py", log, str(timeout), *args]
        timeout += 190
    with log.open("wb") as stdout, log.with_suffix(".err").open("wb") as stderr:
        subprocess.run(args, timeout=timeout, check=True, stdout=stdout, stderr=stderr)


def valid_output(path):
    if path.stat().st_size != 64 * 1024 * 4:
        raise ValueError(f"wrong output extent in {path}")
    data = array.array("f")
    data.frombytes(path.read_bytes())
    if not any(data) or not all(math.isfinite(x) for x in data):
        raise ValueError(f"bad output in {path}")


def prefix(rank, row, width):
    return PACKS / f"l{row['layer']:03d}" / f"k{width}" / f"rank{rank}"


def preflight(rank):
    rows = samples(rank)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "unpack.py",
            ARCHIVE,
            "--expect",
            f"rank{rank}.json",
            "--output-dir",
            "inputs",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if not ADAPTER.is_file():
        raise FileNotFoundError(ADAPTER)
    root = Path("result")
    root.mkdir(exist_ok=True)
    pack_files = []
    for layer in sorted({r["layer"] for r in rows}):
        layer_calls = sorted(r["call"] for r in rows if r["layer"] == layer)
        routed = set()
        for call in layer_calls:
            ids = array.array("i")
            ids.frombytes(Path(f"inputs/input-{call:04d}.routes.i32le").read_bytes())
            routed.update(ids)
        for width in (2, 3, 4):
            stem = prefix(rank, {"layer": layer}, width)
            receipt = json.loads((stem.parent / "receipt.json").read_text())
            if (
                receipt["revision"] != "dd31288aa3a2a29456d682e4b135548b596c70f7"
                or receipt["gr8"] != "ccce11ed1de7c58e2bf24b2fe61994d6a58219b2"
                or receipt["layer"] != layer
                or receipt["width"] != width
                or receipt["calls"] != layer_calls
                or set(receipt["experts"]) != routed
            ):
                raise ValueError(f"wrong pack source or routing {stem}")
            entry = receipt["ranks"][rank]
            if entry["rank"] != rank or entry["global_halves"] != {
                str(e): [h for h in range(16) if (16 * e + h + layer) % 2 == rank]
                for e in routed
            }:
                raise ValueError(f"wrong channel ownership {stem}")
            for ext, key in [
                (".pack", "sha256"),
                (".manifest.json", "manifest_sha256"),
            ]:
                path = stem.with_suffix(ext)
                size = path.stat().st_size
                try:
                    digest = sha(path)
                finally:
                    if ext == ".pack":
                        with path.open("rb") as f:
                            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                if (
                    size <= 0
                    or (ext == ".pack" and size != entry["bytes"])
                    or digest != entry[key]
                ):
                    raise ValueError(f"pack fingerprint mismatch {path}")
                pack_files.append(dict(file=str(path), bytes=size, sha256=digest))
    with open("layers.tsv") as f:
        layer_files = [Path(line.split()[2]) for line in f]
    if len(layer_files) != 4 or not all(p.is_file() for p in layer_files):
        raise ValueError("Q4_K layer weight files missing")
    record(
        root / "preflight.json",
        dict(
            rank=rank,
            stock_sha256=sha(Path("stock")),
            adapter_sha256=sha(ADAPTER),
            packs=pack_files,
        ),
    )


def base(rank, row, width):
    stem = f"input-{row['call']:04d}"
    return [
        ADAPTER,
        "--pack",
        prefix(rank, row, width),
        "--layer",
        str(row["layer"]),
        "--archive-input",
        Path("inputs") / stem,
    ]


def check(rank):
    rows = samples(rank)
    dest = Path("result")
    command(
        ["./stock", str(rank), ARCHIVE, "check"], dest / "stock-check.csv", timeout=300
    )
    stock = [
        s.split(",")
        for s in (dest / "stock-check.csv").read_text().splitlines()
        if s.startswith("exact,")
    ]
    if len(stock) != len(rows) or {int(s[1]) for s in stock} != {
        r["call"] for r in rows
    }:
        raise ValueError("stock coverage")
    report = {}
    for width in (3, 4, 2):
        stage = dest / f"k{width}"
        stage.mkdir()
        completed = []
        failures = []
        for row in rows:
            stem = stage / f"call-{row['call']}"
            native = stem.with_suffix(".reference.f32le")
            new = stem.with_suffix(".candidate.f32le")
            args = base(rank, row, width)
            try:
                command(
                    [*args, "--reference", "--dump", native],
                    stem.with_suffix(".reference.log"),
                )
                valid_output(native)
                command([*args, "--dump", new], stem.with_suffix(".check.log"))
                valid_output(new)
                if row["call"] in (127, 166):
                    command(
                        [
                            sys.executable,
                            "-I",
                            "oracle/compare.py",
                            str(rank),
                            str(width),
                            str(row["call"]),
                            native,
                        ],
                        stem.with_suffix(".layout.json"),
                    )
                if native.read_bytes() != new.read_bytes():
                    raise ValueError(f"{stem} byte comparison failed")
                completed.append(
                    dict(call=row["call"], native=sha(native), candidate=sha(new))
                )
            except (ValueError, OSError, subprocess.SubprocessError) as err:
                if (
                    isinstance(err, subprocess.CalledProcessError)
                    and err.returncode == 75
                ):
                    raise
                failures.append(dict(call=row["call"], error=str(err)))
        report[str(width)] = dict(
            exact=not failures, outputs=completed, failures=failures
        )
    record(dest / "exactness.json", report)


def passed(report, width, rank):
    arm = report.get(str(width), {})
    outputs = arm.get("outputs", [])
    expected = {r["call"] for r in samples(rank)}
    return (
        arm.get("exact") is True
        and len(outputs) == len(expected) == 16
        and {r["call"] for r in outputs} == expected
        and all(
            len(r["native"]) == 64 and r["native"] == r["candidate"] for r in outputs
        )
    )


def common(r0, r1):
    return [
        width for width in (3, 4, 2) if passed(r0, width, 0) and passed(r1, width, 1)
    ]


def times(lines, cols):
    rows = [s.split(",") for s in lines if s.startswith("timing_us,")]
    if any(len(r) != cols for r in rows):
        raise ValueError("bad timing record")
    result = {}
    for r in rows:
        key = tuple(map(int, r[1:-1]))
        value = float(r[-1])
        if key in result or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid timing")
        result[key] = value
    return result


def time_rank(rank, widths):
    dest = Path("result")
    rows = samples(rank)
    exactness = json.loads((dest / "exactness.json").read_text())
    if not all(passed(exactness, w, rank) for w in widths):
        raise ValueError("untested width")

    def stock():
        command(
            ["./stock", str(rank), ARCHIVE, "time"],
            dest / "stock-time.csv",
            timeout=300,
        )
        table = times((dest / "stock-time.csv").read_text().splitlines(), 4)
        if set(table) != {(r["call"], i) for r in rows for i in range(N)}:
            raise ValueError("wrong stock timings")
        return {
            r["call"]: statistics.median(table[r["call"], i] for i in range(N))
            for r in rows
        }

    summary = {}
    if rank == 0:
        summary["stock"] = stock()
    for pos, row in enumerate(rows):
        offset = (pos + rank) % len(widths)
        for width in widths[offset:] + widths[:offset]:
            stem = dest / f"k{width}" / f"call-{row['call']}"
            native = stem.with_suffix(".reference.f32le")
            new = stem.with_suffix(".timed.f32le")
            log = stem.with_suffix(".timing.csv")
            command(
                [
                    *base(rank, row, width),
                    "--expect",
                    native,
                    "--dump",
                    new,
                    "--bench",
                    str(N),
                ],
                log,
            )
            if new.read_bytes() != native.read_bytes():
                raise ValueError("timed candidate output changed")
            table = times(log.read_text().splitlines(), 3)
            if set(table) != {(i,) for i in range(1, N + 1)}:
                raise ValueError(f"wrong timing count {log}")
            summary.setdefault(str(width), {})[row["call"]] = statistics.median(
                table.values()
            )
    if rank == 1:
        summary["stock"] = stock()
    record(dest / "times.json", summary)


def decision(results):
    widths = common(*[json.loads((d / "exactness.json").read_text()) for d in results])
    answer = {"exact_on_both": widths, "projection_ms_saved": {}, "eligible": []}
    if not widths:
        return answer
    for width in widths:
        values = []
        for rank, d in enumerate(results):
            t = json.loads((d / "times.json").read_text())
            stock = t["stock"]
            candidate = t[str(width)]
            expected = {str(r["call"]) for r in samples(rank)}
            if set(stock) != expected or set(candidate) != expected:
                raise ValueError("incomplete paired timing")
            values.append(
                42 * statistics.mean(stock[c] - candidate[c] for c in stock) / 1000
            )
        answer["projection_ms_saved"][str(width)] = values
        if min(values) >= 3:
            answer["eligible"].append(width)
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["preflight", "check", "time", "common", "decision"]
    )
    parser.add_argument("rank", type=int, choices=[0, 1], nargs="?")
    parser.add_argument("--widths", nargs="+", type=int, choices=[2, 3, 4])
    args = parser.parse_args()
    if args.phase in ("common", "decision"):
        results = [Path(f"result-r{r}") for r in range(2)]
        if args.phase == "common":
            print(
                *common(
                    *[json.loads((d / "exactness.json").read_text()) for d in results]
                )
            )
        else:
            print(json.dumps(decision(results), indent=2, allow_nan=False))
        return
    if args.rank is None:
        parser.error("rank is required")
    if args.phase == "time" and not args.widths:
        parser.error("widths required")
    if args.phase == "preflight":
        preflight(args.rank)
    if args.phase == "check":
        check(args.rank)
    if args.phase == "time":
        time_rank(args.rank, args.widths)


if __name__ == "__main__":
    main()
