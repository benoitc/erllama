"""Evaluate each candidate independently on both rank logs."""

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read_rank(path):
    checks, timings, hashes, mapping = {}, defaultdict(dict), {}, {}
    for r in csv.reader(path.open()):
        if r[0] == "map":
            mapping[r[1]] = (int(r[2]), int(r[3]), r[4], r[5], r[6])
        elif r[0] == "hash":
            assert len(r) == 7 and all(len(v) == 64 for v in r[3:])
            key = tuple(map(int, r[1:3]))
            assert key not in hashes
            hashes[key] = r[3:]
        elif r[0] == "check":
            key = tuple(map(int, r[1:4]))
            assert key not in checks
            checks[key] = int(r[4]) == 1
        elif r[0] == "time":
            layer, sample, pair, arm = map(int, r[1:5])
            t = timings[layer, sample, arm]
            assert pair not in t
            t[pair] = float(r[5])
    # Read actual KDA layer indices from the graph; GLM interleaves 11 MLA layers.
    expected = {int(n.split(".")[1]) for n in mapping if n.endswith(".attn_q.weight")}
    cases = {(i, j) for i in expected for j in (0, 1)}
    shape = {
        n
        for n, (_, rows, *_) in mapping.items()
        if rows == 4096
        and n.startswith("blk.")
        and n.split(".")[1].isdecimal()
        and int(n.split(".")[1]) < 45
    }
    counts = Counter(n.split(".", 2)[-1] for n in shape)
    result = {
        "layers": len(expected),
        "samples": len(hashes),
        "grid256_weights": len(shape),
        "grid256_families": dict(sorted(counts.items())),
        "arms": {},
    }
    for arm in (1, 2, 3, 4):
        eligible = (
            len(expected) == 34
            and len(shape) == 150
            and set(hashes) == cases
            and all(
                checks.get((i, j, a)) and set(timings[i, j, a]) == set(range(10))
                for i, j in cases
                for a in (0, arm)
            )
        )
        entry = {"complete_and_exact": eligible}
        if eligible:
            gain = [
                sum(
                    statistics.median(timings[i, j, 0].values())
                    - statistics.median(timings[i, j, arm].values())
                    for i in sorted(expected)
                )
                for j in (0, 1)
            ]
            entry.update(gain_ms=gain, mean_gain_ms=statistics.mean(gain))
        result["arms"][str(arm)] = entry
    return result


def decide(root):
    ranks = [read_rank(root / f"rank{r}.csv") for r in range(2)]
    choices = {}
    for arm, width in [(1, 2), (2, 3)]:
        results = [r["arms"][str(arm)] for r in ranks]
        if all(v["complete_and_exact"] and min(v["gain_ms"]) >= 3 for v in results):
            choices[width] = min(v["mean_gain_ms"] for v in results)
    return dict(
        ranks=ranks, serving_width=max(choices, key=choices.get) if choices else 0
    )


if __name__ == "__main__":
    print(json.dumps(decide(Path(sys.argv[1])), indent=2))
