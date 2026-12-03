"""Summarize a verified resident replay archive for the report."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def summarize(archive, output):
    result = {"ranks": [], "decision": json.loads((archive / "receipts/decision.json").read_text())}
    output.mkdir(exist_ok=True, parents=True)
    for rank in (0, 1):
        folder = archive / f"result-r{rank}"
        times = json.loads((folder / "times.json").read_text())
        checks = json.loads((folder / "exactness.json").read_text())
        captures = json.loads((archive / f"rank{rank}.json").read_text())
        by_call = {str(r["call"]): r["layer"] for r in captures}
        stock = times["stock"]
        if len(by_call) != 16 or set(by_call) != set(stock):
            raise ValueError("incomplete stock control")
        per_rank = {"rank": rank, "stock_mean_median_us": statistics.mean(stock.values()), "widths": {}}
        with (output / f"gate-up-rank{rank}.csv").open("w") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["layer", "capture", "width", "q4_k_median_us", "exlr8_median_us", "saved_us",
                             "same_format_reference_sha256"])
            for width in result["decision"]["exact_on_both"]:
                key = str(width)
                digests = {str(s["call"]): s["native"] for s in checks[key]["outputs"]}
                if set(times[key]) != set(stock) or set(digests) != set(stock):
                    raise ValueError("capture, time or digest missing")
                savings = []
                for call in sorted(stock, key=int):
                    if hashlib.sha256((folder / f"k{width}/call-{call}.reference.f32le").read_bytes()).hexdigest() != digests[call]:
                        raise ValueError("reference mismatch")
                    saved = stock[call] - times[key][call]
                    savings.append(saved)
                    writer.writerow([by_call[call], call, width, stock[call], times[key][call], round(saved, 5), digests[call]])
                layout = [r for f in (folder / f"k{width}").glob("*.layout.json") for r in json.loads(f.read_text())]
                projected = 42 * statistics.mean(savings) / 1000
                if abs(projected - result["decision"]["projection_ms_saved"][key][rank]) > 1e-8:
                    raise ValueError("projection disagrees with controller")
                per_rank["widths"][key] = dict(mean_median_us=statistics.mean(times[key].values()),
                                                captures_faster=sum(x > 0 for x in savings),
                                                projection_ms_saved=projected,
                                                maximum_cpu_relative_l2=max(r["relative_l2"] for r in layout))
        events = [json.loads(s) for s in (folder / "resident-samples.jsonl").read_text().splitlines()]
        per_rank["attempts_discarded"] = sum(e["event"] == "discarded" for e in events)
        result["ranks"].append(per_rank)
    (output / "native-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.archive, args.output), indent=2))
