import json, math, struct, statistics as stats, sys
from collections import defaultdict
from pathlib import Path
a_dir, b_dir = Path(sys.argv[1]) / "stock/quality", Path(sys.argv[1]) / "full/quality"
names = lambda d: {p.name for p in d.glob("*.json") if p.stat().st_size and "rows" in json.loads(p.read_bytes())}
A, B = names(a_dir), names(b_dir)
common = sorted(A & B)
print("stock docs", len(A), "k4 docs", len(B), "common", len(common), "missing in k4:", sorted({json.loads((a_dir/n).read_bytes())["workload"] for n in A-B}))
rows = lambda d, m: list(struct.iter_unpack("<4i2d", (d / m["rows"]).read_bytes()))
groups = defaultdict(list); mism = []
for n in common:
    m, c = [json.loads((d / n).read_bytes()) for d in (a_dir, b_dir)]
    assert m == c
    o, t = rows(a_dir, m), rows(b_dir, m)
    assert len(o) == len(t) == m["n"]
    corr = [0, 0]; diffs = []; agreed = flagged = 0
    for a, b in zip(o, t):
        assert a[:2] == b[:2] and all(math.isfinite(x) for x in (*a[4:], *b[4:]))
        corr[0] += a[1] == a[2]; corr[1] += b[1] == b[2]; diffs.append(b[4] - a[4])
        if a[2] == b[2]: agreed += 1
        else:
            r = max(a[5], b[5]) > 0.5; flagged += r
            mism.append((m["id"], a[0], a[5], b[5], int(r)))
    groups[m["workload"]].append(dict(positions=len(diffs), delta=stats.mean(diffs), agreed=agreed, flagged=flagged, q=corr[0], k=corr[1]))
T = {7: 2.364624252, 15: 2.131449546}
tot = dict(pos=0, agreed=0)
for w, docs in sorted(groups.items()):
    n = sum(d["positions"] for d in docs); ds = [d["delta"] for d in docs]; avg = stats.mean(ds)
    half = T[len(docs)-1] * stats.stdev(ds) / math.sqrt(len(docs))
    ag = sum(d["agreed"] for d in docs); q = sum(d["q"] for d in docs); k = sum(d["k"] for d in docs); fl = sum(d["flagged"] for d in docs)
    tot["pos"] += n; tot["agreed"] += ag
    print(f"{w}: docs {len(docs)} positions {n} nll_delta {avg:+.5f} interval [{avg-half:+.5f},{avg+half:+.5f}] agreement {ag/n:.4f} top1 q4k {q/n:.4f} k4 {k/n:.4f} (diff {(q-k)/n:+.4f}) flagged {fl}")
print("agreement overall", round(tot["agreed"]/tot["pos"],4), "positions", tot["pos"], "disagreements", len(mism), "high-margin", sum(x[4] for x in mism))
print("largest margins among disagreements:", sorted([round(max(x[2],x[3]),3) for x in mism], reverse=True)[:8])
