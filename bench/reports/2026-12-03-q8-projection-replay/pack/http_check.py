import json
import statistics
import sys
from pathlib import Path

p = Path(sys.argv[1])
for rank in range(2):
    used = (p / f"used-r{rank}.csv").read_text().splitlines()
    assert len({l for l in used if l.startswith("used,")}) == 34
result = {}
for arm in ["stock", "serve"]:
    runs = [json.loads((p / arm / f"{i}.json").read_text()) for i in (1, 2, 3)]
    result[arm] = dict(
        mean_tps=statistics.mean(r["http"]["aggregate_tps"] for r in runs),
        all_tps=[r["http"]["aggregate_tps"] for r in runs],
    )
(p / "http-summary.json").write_text(json.dumps(result, indent=2) + "\n")
