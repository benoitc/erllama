# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
"""Summaries for erllama_tp_mtp_SUITE:kernel_profile, printed as JSON.

  nsys_summary.py trace REPORT.nsys-rep   kernel time a decode, by family
  nsys_summary.py gguf FILE...            expert and other weight bytes

A decode is a stretch of GPU work with no gap over 2 ms that holds the
model's reductions (NCCL kernels, at least 80% of the most any stretch
holds); the copies and removals of the KV between decodes hold none and
are left out.
"""
import csv
import io
import json
import re
import sqlite3
from pathlib import Path

import subprocess
import sys

FAMILIES = [
    ("nccl", r"nccl"),
    ("moe_matvec", r"mul_mat_vec_q_moe"),
    ("matvec_q", r"mul_mat_vec_q"),
    ("matvec_f", r"mul_mat_vec_f|mul_mat_f"),
    ("mmq", r"mul_mat_q|mmq"),
    ("gemm", r"gemm|cutlass|xmma|cublas|Kernel2"),
    ("flash_attn", r"flash_attn"),
    ("gated_delta", r"gated_delta|delta_net"),
    ("ssm_conv", r"ssm_conv|conv"),
    ("topk_moe", r"topk|argsort|moe"),
    ("norm", r"norm"),
    ("rope", r"rope"),
    ("softmax", r"soft_max"),
    ("rows", r"get_rows|set_rows"),
    ("copy", r"cpy|copy|concat|dup"),
    ("elementwise", r"bin_bcast|unary|scale|silu|glu|add|mul|sum|clamp|sigmoid|exp"),
    ("memcpy", r"\[CUDA mem"),
]


def family(name):
    for fam, rx in FAMILIES:
        if re.search(rx, name):
            return fam
    return "other"


def trace(rep):
    out = subprocess.run(
        ["nsys", "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--output", "-", "--force-export=true", rep],
        capture_output=True, text=True, check=True).stdout
    db = Path(rep).with_suffix(".sqlite").resolve()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        return summarise(out, conn)


def summarise(out, conn=None):
    lines = out.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"Start') or l.startswith("Start"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    ev = sorted((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]) for r in rows)
    segs, cur, end = [], [], None
    for s, d, n in ev:
        if cur and s - end > 2_000_000:
            segs.append(cur)
            cur = []
        cur.append((s, d, n))
        end = max(end or 0, s + d) if cur[:-1] else s + d
    if cur:
        segs.append(cur)
    nccl = [sum(1 for _, _, n in g if "nccl" in n.lower()) for g in segs]
    top = max(nccl, default=0)
    decodes = [g for g, c in zip(segs, nccl) if top > 0 and c >= 0.8 * top]
    k = len(decodes)
    if not k:
        raise ValueError("no decode with an NCCL kernel in the capture")
    fams, counts, names, spans, busys = {}, {}, {}, [], []
    events = {}
    # Runtime calls measure host submission. A wait on a stream can finish
    # on the host while the GPU dependency is still outstanding.
    if conn is not None:
        for g in decodes:
            bounds = (g[0][0], max(s + d for s, d, _ in g))
            for name, calls, total in conn.execute("""
                SELECT s.value, COUNT(*), SUM(r.end - r.start)
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
                WHERE r.start BETWEEN ? AND ? AND
                    (s.value LIKE 'cudaEventRecord%' OR s.value LIKE 'cudaStreamWaitEvent%')
                GROUP BY s.value
            """, bounds):
                v = events.setdefault(name, [0, 0])
                v[0] += calls
                v[1] += total
    for g in decodes:
        spans.append((max(s + d for s, d, _ in g) - g[0][0]) / 1e6)
        busy, e = 0, None
        for s, d, _ in sorted(g):
            if e is None or s >= e:
                busy += d
                e = s + d
            elif s + d > e:
                busy += s + d - e
                e = s + d
        busys.append(busy / 1e6)
        for _, d, n in g:
            f = family(n)
            fams[f] = fams.get(f, 0) + d
            counts[f] = counts.get(f, 0) + 1
            short = n[:110]
            c = names.setdefault(short, [0, 0])
            c[0] += d
            c[1] += 1
    per = lambda v: round(v / 1e6 / max(1, k), 3)
    return {
        "decodes": k,
        "stream_api_per_decode": {
            n: {"calls": c / k, "host_ms": per(t)} for n, (c, t) in events.items()
        },
        "span_ms": round(sum(spans) / max(1, k), 3),
        "busy_ms": round(sum(busys) / max(1, k), 3),
        "families_ms": {f: per(v) for f, v in sorted(fams.items(), key=lambda x: -x[1])},
        "families_n": {f: round(c / max(1, k), 1) for f, c in counts.items()},
        "top": [[n, per(v[0]), round(v[1] / max(1, k), 1)] for n, v in sorted(names.items(), key=lambda x: -x[1][0])[:25]],
    }


def gguf(files):
    from gguf import GGUFReader
    exps = shexp = blk = other = 0
    n_expert = n_used = layers = None
    moe_layers = set()
    for f in files:
        r = GGUFReader(f)
        for k, v in r.fields.items():
            if k.endswith(".expert_count") and n_expert is None:
                n_expert = int(v.parts[v.data[0]][0])
            elif k.endswith(".expert_used_count") and n_used is None:
                n_used = int(v.parts[v.data[0]][0])
            elif k.endswith(".block_count") and layers is None:
                layers = int(v.parts[v.data[0]][0])
        for t in r.tensors:
            b = int(t.n_bytes)
            m = re.match(r"blk\.(\d+)\.", t.name)
            if m and re.search(r"_exps\.", t.name):
                exps += b
                moe_layers.add(int(m.group(1)))
            elif m and "shexp" in t.name:
                shexp += b
            elif m:
                blk += b
            else:
                other += b
    n_moe = len(moe_layers)
    return {
        "n_expert": n_expert, "n_used": n_used, "layers": layers, "moe_layers": n_moe,
        "expert_bytes_per_layer": exps / max(1, n_moe * (n_expert or 1)),
        "exps_bytes": exps, "shexp_bytes": shexp, "other_blk_bytes": blk, "non_blk_bytes": other,
    }


if __name__ == "__main__":
    if sys.argv[1] == "trace":
        print(json.dumps(trace(sys.argv[2])))
    else:
        print(json.dumps(gguf(sys.argv[2:])))
