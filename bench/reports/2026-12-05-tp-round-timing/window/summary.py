"""Medians per stream count and logits mode from tp_timing's legs.

    summary.py GLM_RESULT_DIR [--json]

Times are in microseconds, over the forwards of the measured legs (the
warm-up leg s4-staged-0 is left out) with the usual row count (2 for one
user, 8 for four). Rank 1's command lag is measured two ways:

- clock-free: both ranks end a forward on the same final reduction, so
  rank 0's command-to-done span minus rank 1's is the time rank 1 got
  the command after rank 0 sent it;
- on the realtime clocks: rank 1's readings moved to rank 0's clock with
  each host's realtime offset and the offset between the hosts, measured
  over Erlang distribution before and after the legs (first.json,
  clock-after.json) and interpolated, since it drifts.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
c0 = json.loads((root / "first.json").read_text())["clock"]
c1 = json.loads((root / "clock-after.json").read_text())
legs = [json.loads(p.read_text()) for p in sorted(root.glob("s*-*-*.json")) if p.stem != "s4-staged-0"]
starts = [r["cmd"] for leg in legs for r in leg["timings"][0]["records"] if r["cmd"]]
ends = [r["done"] for leg in legs for r in leg["timings"][0]["records"] if r["done"]]
t0, t1 = min(starts), max(ends)


def offset(t):
    return c0["offset_ns"] + (c1["offset_ns"] - c0["offset_ns"]) * (t - t0) / (t1 - t0)


def spans(a, b, off0, off1):
    out = {
        "rank 1 command lag, clock-free": a["done"] - a["cmd"] - (b["done"] - b["cmd"]),
        "rank 1 command lag, realtime clocks": b["cmd"] + off1 - offset(a["cmd"]) - (a["cmd"] + off0),
        "forward end skew, realtime clocks": b["done"] + off1 - offset(a["done"]) - (a["done"] + off0),
    }
    for r, x in ((0, a), (1, b)):
        out[f"rank {r} command to decode start"] = x["decode"] - x["cmd"]
        out[f"rank {r} decode start to first reduction issued"] = x["first_reduce"] - x["decode"]
        out[f"rank {r} graph queued (decode start to end)"] = x["decoded"] - x["decode"]
        out[f"rank {r} GPU wait (decode end to logits sum start)"] = x["logits"] - x["decoded"]
        out[f"rank {r} logits copied to the device"] = x["logits_copy_ns"]
        out[f"rank {r} logits summed"] = x["logits_sum_ns"]
        out[f"rank {r} logits copied back"] = x["logits_back_ns"]
        out[f"rank {r} logits sum, all"] = x["done"] - x["logits"]
        out[f"rank {r} forward, command to done"] = x["done"] - x["cmd"]
    return {k: v / 1000.0 for k, v in out.items()}


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


groups = defaultdict(lambda: {"tps": [], "acc": defaultdict(list), "forwards": 0})
for leg in legs:
    key = f"{leg['streams']} users, {leg['mode']}"
    g = groups[key]
    g["tps"].append(leg["http"]["aggregate_tps"])
    rows = 2 if leg["streams"] == 1 else 8
    t_0, t_1 = leg["timings"]
    for a, b in zip(t_0["records"], t_1["records"]):
        assert a["index"] == b["index"] and a["rows"] == b["rows"]
        if a["rows"] != rows:
            continue
        assert a["logits_mode"] == leg["mode"] and b["logits_mode"] == leg["mode"]
        g["forwards"] += 1
        for k, v in spans(a, b, t_0["realtime_offset"], t_1["realtime_offset"]).items():
            g["acc"][k].append(v)

report = {
    "clock_offset_us": {"before": c0["offset_ns"] / 1000, "after": c1["offset_ns"] / 1000,
                        "round_trip_us": [c0["rtt_ns"] / 1000, c1["rtt_ns"] / 1000]},
    "groups": {},
}
for key, g in sorted(groups.items()):
    report["groups"][key] = {
        "legs": len(g["tps"]),
        "tokens_per_s": round(statistics.median(g["tps"]), 2),
        "tokens_per_s_range": [round(min(g["tps"]), 2), round(max(g["tps"]), 2)],
        "forwards": g["forwards"],
        "median_us": {k: round(statistics.median(v), 1) for k, v in g["acc"].items()},
        "p10_p90_us": {k: [round(pct(v, 0.1), 1), round(pct(v, 0.9), 1)] for k, v in g["acc"].items()
                       if k.startswith("rank 1 command lag")},
    }

if "--json" in sys.argv:
    print(json.dumps(report, indent=1))
else:
    c = report["clock_offset_us"]
    print(f"rank 1 clock minus rank 0: {c['before']:.0f} us before the legs, {c['after']:.0f} us after")
    for name, e in report["groups"].items():
        print(f"\n{name}: {e['tokens_per_s']} tok/s median over {e['legs']} legs "
              f"({e['tokens_per_s_range'][0]} to {e['tokens_per_s_range'][1]}), {e['forwards']} forwards")
        for k, v in e["median_us"].items():
            extra = e["p10_p90_us"].get(k)
            print(f"  {k}: {v}" + (f" (p10 {extra[0]}, p90 {extra[1]})" if extra else ""))
