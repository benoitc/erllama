"""Compare four simultaneous chat streams with admitting them in pairs.

Run from a checkout with python3 scripts/glm_serving/bench_admission.py URL MODEL OUTPUT.
Each line in OUTPUT records one leg, including the warm-up pair (repeat 0).
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from bench_client import PROMPTS, one


def leg(url, model, mode, repeat):
    order = [(i + repeat) % 4 for i in range(4)]
    release = threading.Barrier(5, timeout=45)
    first = [threading.Event() for _ in order]
    records = [None] * 4
    timing = [{} for _ in order]

    def request(slot):
        i = order[slot]
        release.wait()
        if mode == "pairs" and slot >= 2:
            for leading in first[:2]:
                if not leading.wait(timeout=45):
                    raise TimeoutError("first pair did not deliver visible content")
        timing[i]["send"] = time.monotonic()

        def visible():
            timing[i]["first"] = time.monotonic()
            first[slot].set()

        one(url, model, PROMPTS[i], "reasoning_effort",
            {"speculative": {"type": "mtp", "n_max": 1}}, records, i, visible)
        timing[i]["end"] = time.monotonic()

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(request, slot) for slot in range(4)]
        start = time.monotonic()
        release.wait()
        for job in jobs:
            job.result()
    for i, record in enumerate(records):
        if (record["status"] != 200 or record.get("error") or record["completion_tokens"] != 250
                or record["reasoning_bytes"] or not record["text_bytes"]
                or record["cached_tokens"] not in (None, 0)
                or (record["speculative"] or {}).get("rounds", 0) <= 0):
            raise ValueError(f"invalid reply to prompt {i}: {record}")
        for key, timestamp in timing[i].items():
            record[key + "_from_arrival_s"] = timestamp - start
    if max(t["send"] for t in timing) >= min(t["end"] for t in timing):
        raise ValueError("four streams did not overlap")
    wall = max(t["end"] for t in timing) - start
    return {"mode": mode, "repeat": repeat, "prompt_order": order, "wall_s": wall,
            "aggregate_tps": 1000 / wall, "requests": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("url", "model", "output"):
        parser.add_argument(arg)
    args = parser.parse_args()
    with open(args.output, "x", encoding="utf-8") as output:
        for repeat in range(5):
            modes = ["all", "pairs"] if repeat % 2 else ["pairs", "all"]
            for mode in modes:
                print(json.dumps(leg(args.url, args.model, mode, repeat)), file=output, flush=True)


if __name__ == "__main__":
    main()
