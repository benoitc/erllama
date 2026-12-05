"""Record or terminate only the rank processes tagged by this window."""
import os
import signal
import sys
import time
from pathlib import Path

tag = ("EXPERT_WINDOW_TAG=" + sys.argv[2]).encode()


def rows():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid != os.getuid() or (p / "comm").read_text().strip() != "beam.smp":
                continue
            if tag in (p / "environ").read_bytes().split(b"\0"):
                yield int(p.name)
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            pass


if sys.argv[1] == "record":
    print(sorted(rows()))
elif sys.argv[1] == "stop":
    for sig in (signal.SIGTERM, signal.SIGKILL):
        left = list(rows())
        if not left:
            break
        print("remaining tagged peers:", left, flush=True)
        for pid in left:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(2)
    if list(rows()):
        sys.exit("tagged peers remain")
else:
    sys.exit("expected record or stop")
