"""Per-section GPU time of one DeepSeek V4 Flash forward from the Nsight exports.

    analyze.py TRACE_DIR > sections.json

A forward is the interval between two consecutive output projections on one
rank. Each duration sums the GPU activity times of a section inside complete
forwards only.
"""
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

OUTPUT_GRIDS = {8080, 129280}  # the vocabulary projection at four rows and at one


def section(name, grid):
    if "nccl" in name.lower():
        return "collectives"
    quantized = re.match(r"void (mul_mat_vec_q_moe|mul_mat_vec_q|mul_mat_q_few|mul_mat_q)<\(ggml_type\)(\d+)", name)
    if quantized:
        if grid and grid[0] in OUTPUT_GRIDS:
            return "output projection"
        # IQ2_XXS (16) and Q2_K (10) hold the routed experts; Q8_0 (8) the dense weights.
        return "routed experts" if quantized.group(2) in ("16", "10") else "quantized projections"
    if "quantize_" in name:
        return "quantized projections"
    return "other GPU work"


def analyze(path):
    trace = json.loads(gzip.open(path).read())
    names = trace["names"]
    events = sorted(trace["events"])
    marks = [e[1] for e in events if section(names[e[2]], e[4]) == "output projection"]
    spans = list(zip(marks, marks[1:]))
    totals = defaultdict(float)
    count = 0
    j = 0
    for a, b, i, _, grid, _ in events:
        while j < len(spans) and b > spans[j][1]:
            j += 1
        if j == len(spans):
            break
        if b <= spans[j][0]:
            continue
        totals[section(names[i], grid)] += (b - a) / 1e6
        count += 1
    n = len(spans)
    return dict(
        forwards=n,
        forward_ms=mean((y - x) / 1e6 for x, y in spans),
        activities_per_forward=count / n,
        section_ms={k: v / n for k, v in sorted(totals.items(), key=lambda kv: -kv[1])},
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps({p.name.split(".")[0]: analyze(p) for p in sorted(root.glob("trace-*.json.gz"))}, indent=1))
