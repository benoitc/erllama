"""Time the November Mac retry workload with probes in temporary copies of the backend."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time


def inject(source, edits):
    for needle, replacement in edits:
        if source.count(needle) != 1:
            raise ValueError(f"probe site changed: {needle}")
        source = source.replace(needle, replacement)
    return source


def prepare(args, beams, python_path, paths, env):
    code = args.repo / "apps/erllama"
    changes = {
        "erllama_model": [
            (
                "case load_payload(Tier, Loc, Key, Data) of",
                "Tread = erlang:monotonic_time(microsecond), Payload = load_payload(Tier, Loc, Key, Data), "
                'io:format("RETRY_READ ~p ~p~n", [Tier, erlang:monotonic_time(microsecond)-Tread]), case Payload of',
            )
        ],
        "erllama_model_mlx": [
            (
                "case file:write_file(File, Bin) of",
                "Tstage = erlang:monotonic_time(microsecond), Write = file:write_file(File, Bin), "
                'io:format("RETRY_STAGE ~p ~p~n", [byte_size(Bin), erlang:monotonic_time(microsecond)-Tstage]), case Write of',
            )
        ],
    }
    sources = []
    for name, edits in changes.items():
        filename = name + ".erl"
        output = beams / filename
        output.write_text(inject((code / "src" / filename).read_text(), edits))
        sources.append(str(output))
    subprocess.run(
        [
            args.otp / "erlc",
            *[v for p in paths for v in ("-pa", p)],
            "-I",
            code / "include",
            "-o",
            beams,
            *sources,
        ],
        env=env,
        check=True,
    )
    worker = inject(
        (code / "priv/mlx/runner.py").read_text(),
        [
            ("import struct", "import struct\nimport time"),
            (
                "    def restore(self, slot):",
                "    def restore(self, slot):\n        start = time.monotonic_ns()",
            ),
            (
                "        self.slots[slot] = Sequence(layers, tokens, True)",
                '        self.slots[slot] = Sequence(layers, tokens, True)\n        print("RETRY_RESTORE", time.monotonic_ns()-start, file=sys.stderr, flush=True)\n        self.measure_next = True',
            ),
            (
                "                    self.prefill(self.slot(slot), ids)",
                '                    start = time.monotonic_ns()\n                    self.prefill(self.slot(slot), ids)\n                    if getattr(self,"measure_next",False):\n                        print("RETRY_PREFILL",len(ids),time.monotonic_ns()-start,file=sys.stderr,flush=True)',
            ),
            (
                "                rows = [self.slot(slot) for slot in decode]",
                "                start = time.monotonic_ns()\n                rows = [self.slot(slot) for slot in decode]",
            ),
            (
                "                for slot, row, token in zip(decode, rows, ids):",
                '                if getattr(self,"measure_next",False):\n                    print("RETRY_FIRST_DECODE",time.monotonic_ns()-start,file=sys.stderr,flush=True)\n                    self.measure_next=False\n                for slot, row, token in zip(decode, rows, ids):',
            ),
        ],
    )
    (beams / "runner.py").write_text(worker)
    python_path.write_text(
        "#!/bin/sh\nshift\nexec "
        + shlex.quote(str(args.python))
        + " "
        + shlex.quote(str(beams / "runner.py"))
        + ' "$@"\n'
    )
    python_path.chmod(0o755)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    beams = args.output / "beams"
    beams.mkdir()
    python_path = beams / "python"
    env = {
        **os.environ,
        "ERL_FLAGS": "+S 2:2 +SDcpu 2 +SDio 2",
        "OMP_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "MAC_BENCH_MODEL": str(args.model),
        "ERLLAMA_MLX_PYTHON": str(python_path),
    }
    paths = sorted(str(p) for p in (args.repo / "_build/test/lib").glob("*/ebin"))
    prepare(args, beams, python_path, paths, env)
    client_path = args.repo / "bench/reports/2026-11-26-mac-qwen-27b/mac_compare.py"
    spec = importlib.util.spec_from_file_location("client", client_path)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    c.PORT = args.port
    cmd = inject(
        c.ERL,
        [
            ("19083", str(args.port)),
            ("n_gpu_layers=>999", "backend=>erllama_model_mlx"),
        ],
    )
    measurements = []
    for run_idx, order in enumerate([(0, 1, 2), (2, 1, 0)]):
        logfile = args.output / f"pass-{run_idx + 1}.log"
        env["MAC_BENCH_DATA"] = str(args.output / f"db-{run_idx}")
        with logfile.open("wb") as log:
            proc = subprocess.Popen(
                [
                    args.otp / "erl",
                    "-noshell",
                    "-pa",
                    *paths,
                    "-pa",
                    str(beams),
                    "-eval",
                    cmd,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=args.output,
            )
            try:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError(logfile.read_text()[-2000:])
                    if "BENCH_READY" in logfile.read_text().splitlines():
                        break
                    time.sleep(0.5)
                else:
                    raise TimeoutError("load")
                c.request("erllama", "Write a short sentence about rain.", 8)
                for idx in order:
                    for phase in ("cold", "retry"):
                        offset = logfile.stat().st_size
                        rec = c.request("erllama", c.PROMPTS[idx], 128)
                        assert rec["tokens"] == 128 and rec["visible_chunks"] > 0
                        # Finish tracing runs asynchronously to the HTTP usage event.
                        for _ in range(51):
                            with logfile.open("rb") as current:
                                current.seek(offset)
                                lines = current.read().decode().splitlines()
                            stats = [
                                json.loads(line.removeprefix("CACHE_STATS "))
                                for line in lines
                                if line.startswith("CACHE_STATS ")
                            ]
                            if stats:
                                break
                            time.sleep(0.02)
                        assert len(stats) == 1, lines
                        cached = stats[0]["cache_delta"]["read"]
                        timings = [line for line in lines if line.startswith("RETRY_")]
                        if phase == "retry":
                            assert cached > 0 and all(
                                sum(s.startswith(k + " ") for s in timings) == 1
                                for k in (
                                    "RETRY_READ",
                                    "RETRY_STAGE",
                                    "RETRY_RESTORE",
                                    "RETRY_FIRST_DECODE",
                                )
                            ), (cached, timings)
                        else:
                            assert cached == 0
                        row = dict(
                            pass_number=run_idx + 1,
                            prompt=idx + 1,
                            phase=phase,
                            ttft_ms=rec["ttft_ms"],
                            wall_s=rec["wall_s"],
                            visible_tokens=rec["tokens"],
                            cached_tokens=cached,
                            timings=timings,
                        )
                        measurements.append(row)
                        (args.output / "requests.json").write_text(
                            json.dumps(measurements, indent=2) + "\n"
                        )
                        print(row, flush=True)
                        time.sleep(0.5)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(25)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("repo", "output", "python", "model", "otp"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--port", type=int, default=19237)
    run(p.parse_args())
