"""Archive one finished window. The caller verifies the artifact on both ranks."""

import hashlib
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(job):
    window = job / "window"
    if (window / "exit").read_text().strip() != "0":
        raise ValueError("window did not complete successfully")
    if (window / "deployed.json").read_bytes() != (
        window / "restored-cmd.json"
    ).read_bytes():
        raise ValueError("restored command differs from deployed command")
    dest = job.parent / "results" / job.name
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        stage = tmp / "stage"
        shutil.copytree(window, stage / "window")
        files = [
            "probe.cpp",
            "stream.cu",
            "build.py",
            "place_http.erl",
            "client.py",
            "gate.py",
            "phase.sh",
            "window.sh",
            "http_check.py",
            "build.log",
            "ldd.log",
        ]
        for optional in ["run.sh", "archive.py", "package.tgz"]:
            if (job / optional).exists():
                files.append(optional)
        pack = stage / "pack"
        pack.mkdir()
        for name in files:
            shutil.copyfile(job / name, pack / name)
        evidence = sorted(p for p in stage.rglob("*") if p.is_file())
        sums = stage / "SHA256SUMS"
        sums.write_text(
            "".join(f"{checksum(p)}  {p.relative_to(stage)}\n" for p in evidence)
        )
        artifact = tmp / "evidence.tgz"
        with tarfile.open(artifact, "w:gz") as f:
            for p in [sums] + evidence:
                f.add(p, arcname=str(p.relative_to(stage)), recursive=False)
        digest = checksum(artifact)
        result = dest / f"evidence-{digest[:12]}.tgz"
        artifact.replace(result)
        print(digest, result.name, len(evidence))


if __name__ == "__main__":
    archive(Path(sys.argv[1]).resolve())
