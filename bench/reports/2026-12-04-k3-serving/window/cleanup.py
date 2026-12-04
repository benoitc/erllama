"""Reap only rank/serving VMs carrying this exact run tag."""

from pathlib import Path
import os
import signal
import sys
import time

tag = ("EXPERT_WINDOW_TAG=" + sys.argv[1]).encode()


def owned(pid):
    try:
        return (
            pid.stat().st_uid == os.getuid()
            and (pid / "comm").read_text().strip() == "beam.smp"
            and tag in (pid / "environ").read_bytes().split(b"\0")
        )
    except (PermissionError, FileNotFoundError, ProcessLookupError):
        return False


for sig in (signal.SIGTERM, signal.SIGKILL, None):
    pids = [p for p in Path("/proc").glob("[0-9]*") if owned(p)]
    print("remaining tagged ranks", [p.name for p in pids], flush=True)
    if not pids:
        break
    if sig is None:
        sys.exit(1)
    for proc in pids:
        try:
            if owned(proc):
                os.kill(int(proc.name), sig)
        except ProcessLookupError:
            pass
    time.sleep(2)
