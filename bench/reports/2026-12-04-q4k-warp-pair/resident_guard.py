"""Run one native replay during observed idle time; suppress all timings from overlapped attempts."""

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

MIB = 1024**2
ENDPOINT = "http://10.0.11.22:8020"
POLL = 0.2
QUIET = 1.0
SPARE = 640 * MIB
WAIT = 150.0
COUNTERS = [
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_latency_seconds_count",
]
GAUGES = ["requests_running", "requests_waiting", "generation_tokens_running"]
LOG = Path("result/resident-samples.jsonl")


def fetch(route):
    with urllib.request.urlopen(ENDPOINT + route, timeout=0.6) as response:
        return response.read()


def snapshot():
    health = json.loads(fetch("/health"))
    if health["status"] != "ok" or health["warming"] or health["max_batch_size"] != 4:
        raise ValueError("TensorFold unhealthy")
    metrics = {}
    for line in fetch("/metrics").decode().splitlines():
        if line.startswith("tensorfold:"):
            key, value = line.split()
            key = key.removeprefix("tensorfold:")
            if key in COUNTERS + GAUGES:
                metrics[key] = int(value)
    if set(metrics) != set(COUNTERS + GAUGES):
        raise ValueError("missing activity counters")
    memory = {
        k: int(v.split()[0]) * 1024
        for k, v in (
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        if k in ("MemFree", "MemAvailable")
    }
    return dict(
        at=time.time(),
        connections=health["live"]["connections"],
        waiting=health["live"]["waiting"],
        metrics=metrics,
        **memory,
    )


def idle(s):
    return not any([s["connections"], s["waiting"]] + [s["metrics"][k] for k in GAUGES])


def counters(s):
    return tuple(s["metrics"][k] for k in COUNTERS)


def driver_free():
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    rc = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so").cudaMemGetInfo(
        ctypes.byref(free), ctypes.byref(total)
    )
    if rc != 0:
        raise ValueError(f"cudaMemGetInfo returned {rc}")
    return free.value


def need(args):
    if args[0] == "./stock":
        return 2 * 288 * 1024 * (4096 // 256) * 144 + 8 * MIB
    stem = Path(args[args.index("--pack") + 1])
    pack = stem.with_suffix(".pack").stat().st_size
    return pack + max(3 * 64 * MIB, 65 * 8 * 2 * 16 * 8 * 128 * 4) + 8 * MIB


def record(detail, **fields):
    with LOG.open("a") as f:
        f.write(json.dumps(dict(**detail, **fields)) + "\n")


def can_start(sample, minimum):
    return idle(sample) and sample["MemAvailable"] >= minimum + 1024 * MIB


def disrupted(sample, expected):
    return (
        not idle(sample)
        or counters(sample) != expected
        or sample["MemAvailable"] < 1024 * MIB
        or sample["MemFree"] < 256 * MIB
    )


def guarded(label, timeout, args):
    minimum = need(args)
    deadline = time.monotonic() + WAIT + timeout
    attempts = 0
    last = None
    since = None
    low_retry = 0.0
    while time.monotonic() < deadline:
        try:
            s = snapshot()
        except (OSError, ValueError, KeyError) as err:
            record(dict(at=time.time()), job=label, event="unobserved", error=str(err))
            since = None
            time.sleep(1)
            continue
        record(s, job=label, event="waiting", required=minimum)
        if not can_start(s, minimum) or last != counters(s):
            since = None
        last = counters(s)
        if can_start(s, minimum):
            if since is None:
                since = time.monotonic()
            if time.monotonic() - since >= QUIET and time.monotonic() >= low_retry:
                try:
                    free = int(
                        subprocess.check_output(
                            [sys.executable, "-I", __file__, "--free"], timeout=3
                        )
                    )
                    fresh = snapshot()
                    if (
                        not disrupted(fresh, last)
                        and can_start(fresh, minimum)
                        and free >= minimum + SPARE
                    ):
                        break_now = True
                    else:
                        break_now = False
                    record(
                        fresh,
                        job=label,
                        event="cuda_precheck",
                        driver_free=free,
                        required=minimum + SPARE,
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    subprocess.SubprocessError,
                ) as err:
                    record(
                        dict(at=time.time()),
                        job=label,
                        event="precheck_failed",
                        error=str(err),
                    )
                    break_now = False
                if break_now:
                    attempts += 1
                    with tempfile.TemporaryFile() as output:
                        proc = subprocess.Popen(args, stdout=output)
                        before = time.monotonic()
                        try:
                            while True:
                                try:
                                    s = snapshot()
                                    overlap = disrupted(s, last)
                                    record(
                                        s, job=label, event="active", attempt=attempts
                                    )
                                except (OSError, ValueError, KeyError) as err:
                                    record(
                                        dict(at=time.time()),
                                        job=label,
                                        event="unobserved",
                                        error=str(err),
                                    )
                                    overlap = True
                                if overlap:
                                    break
                                rc = proc.poll()
                                if rc is not None:
                                    # Include one post-completion poll to catch very short requests.
                                    time.sleep(POLL)
                                    try:
                                        post = snapshot()
                                        overlap = disrupted(post, last)
                                        record(
                                            post,
                                            job=label,
                                            event="finished",
                                            attempt=attempts,
                                        )
                                    except (OSError, ValueError, KeyError):
                                        overlap = True
                                    if overlap:
                                        break
                                    if rc:
                                        return rc
                                    output.seek(0)
                                    sys.stdout.buffer.write(output.read())
                                    return 0
                                if time.monotonic() - before > timeout:
                                    raise TimeoutError(label)
                                time.sleep(POLL)
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                try:
                                    proc.wait(0.4)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait()
                        record(
                            dict(at=time.time()),
                            job=label,
                            event="discarded",
                            attempt=attempts,
                        )
                        if "--dump" in args:
                            Path(args[args.index("--dump") + 1]).unlink(missing_ok=True)
                    since = None
                else:
                    low_retry = time.monotonic() + 3
        time.sleep(POLL)
    print(f"{label}: timeout waiting for safe idle headroom", file=sys.stderr)
    return 75


if __name__ == "__main__":
    if sys.argv[1:] == ["--free"]:
        print(driver_free())
    elif sys.argv[1] == "--watch":
        with Path(sys.argv[2]).open("x", buffering=1) as out:
            while True:
                try:
                    obs = snapshot()
                except (OSError, ValueError, KeyError) as err:
                    obs = dict(at=time.time(), error=str(err))
                out.write(json.dumps(obs) + "\n")
                time.sleep(0.5)
    else:
        sys.exit(guarded(sys.argv[1], int(sys.argv[2]), sys.argv[3:]))
