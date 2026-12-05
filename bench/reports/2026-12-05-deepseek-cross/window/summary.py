"""Summarise the matched legs of one window: summary.py RESULT_DIR."""
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
result = {}
for arm in sorted(p for p in root.iterdir() if (p / "first.json").exists()):
    first = json.loads((arm / "first.json").read_bytes())
    entry = dict(load_ms=first["load_ms"], first_request_s=first["http"]["seconds"], pin=first.get("pin"))
    for streams in (1, 4):
        legs = sorted(arm.glob(f"s{streams}-*.json"), key=lambda p: int(p.stem.split("-")[1]))
        rows = []
        for leg in legs:
            d = json.loads(leg.read_bytes())
            h = d["http"]
            reqs = h["requests"]
            spec = [r["speculative"] for r in reqs if r.get("speculative")]
            rows.append(
                dict(
                    leg=leg.stem,
                    tps=h["aggregate_tps"],
                    tokens=h["tokens"],
                    wall=h["wall"],
                    completion_tokens=[r["completion_tokens"] for r in reqs],
                    ttft_ms=[r["ttft"] and r["ttft"] * 1000 for r in reqs],
                    reasoning_bytes=sum(r["reasoning_bytes"] for r in reqs),
                    drafted=sum(s.get("drafted", 0) for s in spec),
                    accepted=sum(s.get("accepted", 0) for s in spec),
                    reductions=d["rank_reductions"],
                )
            )
        # Leg 0 is the warm-up when there is more than one.
        timed = rows[1:] if len(rows) > 1 else rows
        if timed:
            tps = [r["tps"] for r in timed]
            ttft = [t for r in timed for t in r["ttft_ms"] if t is not None]
            entry[f"streams_{streams}"] = dict(
                median_tps=st.median(tps),
                range_tps=[min(tps), max(tps)],
                median_ttft_ms=st.median(ttft) if ttft else None,
                legs=rows,
            )
    result[arm.name] = entry
print(json.dumps(result, indent=1))
