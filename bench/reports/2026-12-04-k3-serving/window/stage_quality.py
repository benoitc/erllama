"""Add the unscored context rows to each coverage receipt; scoring stays identical."""

from pathlib import Path

p = Path("nv_quality.erl")
s = p.read_text()
key = "workload=>W,sha=>Sha,n=>length("
if s.count(key) != 1:
    raise ValueError("quality fixture changed; inspect it")
p.write_text(s.replace(key, "workload=>W,sha=>Sha,decoded=>length(T),n=>length("))
