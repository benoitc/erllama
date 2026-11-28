# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
# See the LICENSE file at the project root.
"""Paired quality comparison of two GGUFs scored on the frozen set.

    compare.py BASELINE.quality.json CANDIDATE.quality.json [TOL_WORKLOAD TOL_OVERALL]

For each document: the candidate's mean NLL (nats a scored token) minus
the baseline's, on the same tokens (the token hashes must match). For
each workload: the mean of those per-document differences and a 95%
t-interval across documents; overall: the workloads weighted equally.
With tolerances: PASS when every workload's upper bound is at most
TOL_WORKLOAD and the overall mean at most TOL_OVERALL.
"""
import json
import math
import sys

# Two-sided 95% Student t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 20: 2.086, 30: 2.042}


def t95(df):
    return T95.get(df) or T95[max(k for k in T95 if k <= df)]


def load(path):
    return {d["id"]: d for d in json.load(open(path))["docs"]}


def main():
    base, cand = load(sys.argv[1]), load(sys.argv[2])
    assert base.keys() == cand.keys(), "different documents"
    for k in base:
        assert base[k]["sha"] == cand[k]["sha"] and base[k]["n"] == cand[k]["n"], "different tokens: " + k
    by = {}
    for k, b in base.items():
        c = cand[k]
        by.setdefault(b["workload"], []).append((c["nll"] / c["n"] - b["nll"] / b["n"], b, c))
    rows = {}
    print("%-13s %5s %8s %10s %10s %10s %20s %9s %9s" % (
        "workload", "docs", "tokens", "base NLL", "cand NLL", "mean diff", "95% CI", "base top1", "cand top1"))
    for w in sorted(by):
        ds = [d for d, _, _ in by[w]]
        n = len(ds)
        mean = sum(ds) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in ds) / (n - 1)) if n > 1 else 0.0
        half = t95(n - 1) * sd / math.sqrt(n) if n > 1 else float("inf")
        toks = sum(b["n"] for _, b, _ in by[w])
        bn = sum(b["nll"] for _, b, _ in by[w]) / toks
        cn = sum(c["nll"] for _, _, c in by[w]) / toks
        bh = 100 * sum(b["hits"] for _, b, _ in by[w]) / toks
        ch = 100 * sum(c["hits"] for _, _, c in by[w]) / toks
        rows[w] = (mean, mean - half, mean + half)
        print("%-13s %5d %8d %10.4f %10.4f %+10.4f  [%+8.4f, %+8.4f] %8.2f%% %8.2f%%" % (
            w, n, toks, bn, cn, mean, mean - half, mean + half, bh, ch))
    overall = sum(r[0] for r in rows.values()) / len(rows)
    print("overall (workloads weighted equally): mean diff %+.4f nats" % overall)
    if len(sys.argv) == 5:
        tw, to = float(sys.argv[3]), float(sys.argv[4])
        ok = all(r[2] <= tw for r in rows.values()) and overall <= to
        print("tolerance: every workload's upper bound <= %+.4f and overall <= %+.4f: %s" % (
            tw, to, "PASS" if ok else "FAIL"))


if __name__ == "__main__":
    main()
