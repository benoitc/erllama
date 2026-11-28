# Copyright (c) 2026 Benoit Chesneau. Licensed under the MIT License.
"""Compare the expert_dispatch and expert_dispatch_tokens CT results from two builds."""
import argparse
import json
from pathlib import Path


def read(directory, name):
    return json.loads((directory / (name + ".json")).read_text())


def compare(stock, candidate):
    reference = read(stock, "expert_dispatch_tokens")
    replies = read(candidate, "expert_dispatch_tokens")
    if len(reference) != 4 or len(replies) != 4:
        raise ValueError("expected four greedy replies per build")
    for i, (a, b) in enumerate(zip(reference, replies), 1):
        if a["prompt_ids"] != b["prompt_ids"]:
            raise ValueError(f"prompt {i} has different input tokens")
        ids = a["generated_ids"]
        if len(ids) != 250 or len(b["generated_ids"]) != 250:
            raise ValueError(f"prompt {i} needs 250 generated tokens per build")
        for pos, (x, y) in enumerate(zip(ids, b["generated_ids"]), 1):
            if x != y:
                raise ValueError(f"prompt {i}, token {pos}: stock {x}, candidate {y}")

    a_rows = read(stock, "expert_dispatch")
    b_rows = read(candidate, "expert_dispatch")
    for rows in (a_rows, b_rows):
        if [r["rows"] for r in rows] != list(range(1, 13)):
            raise ValueError("expected exactly one measurement for each width from 1 to 12")
    lines = ["rows  stock ms  candidate ms  saved ms"]
    for a, b in zip(a_rows, b_rows):
        n = a["rows"]
        if len(a["token_ids"]) != n or a["token_ids"] != b["token_ids"]:
            raise ValueError(f"different verify inputs at {n} rows")
        lines.append(f"{n:4}  {a['wall_ms']:8.1f}  {b['wall_ms']:12.1f}  {a['wall_ms']-b['wall_ms']:8.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        print(compare(args.stock, args.candidate))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
