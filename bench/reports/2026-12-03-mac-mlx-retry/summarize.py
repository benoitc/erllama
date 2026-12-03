"""Summarize non-overlapping synchronous probes taken before first visible text."""

import json
import statistics
import sys
from pathlib import Path


def summarize(requests):
    assert [(r["pass_number"], r["prompt"], r["phase"]) for r in requests] == [
        (p, prompt, phase)
        for p, order in [(1, [1, 2, 3]), (2, [3, 2, 1])]
        for prompt in order
        for phase in ["cold", "retry"]
    ]
    retry = []
    for r in requests:
        assert r["visible_tokens"] == 128
        if r["phase"] == "cold":
            assert r["cached_tokens"] == 0 and not r["timings"]
            continue
        assert r["cached_tokens"] == {1: 55, 2: 54, 3: 53}[r["prompt"]]
        read, stage, restore, prefill, decode = [x.split() for x in r["timings"]]
        assert [x[0] for x in [read, stage, restore, prefill, decode]] == [
            "RETRY_READ",
            "RETRY_STAGE",
            "RETRY_RESTORE",
            "RETRY_PREFILL",
            "RETRY_FIRST_DECODE",
        ]
        assert read[1] == "ram" and prefill[1] == "1"
        spans = dict(
            ram_read=int(read[2]) / 1000,
            stage_file=int(stage[2]) / 1000,
            mlx_restore=int(restore[1]) / 1_000_000,
            suffix_prefill=int(prefill[2]) / 1_000_000,
            first_decode=int(decode[1]) / 1_000_000,
        )
        spans["unattributed"] = r["ttft_ms"] - sum(spans.values())
        assert spans["unattributed"] >= 0
        retry.append(
            dict(
                pass_number=r["pass_number"],
                prompt=r["prompt"],
                checkpoint_bytes=int(stage[1]),
                ttft_ms=r["ttft_ms"],
                **spans,
            )
        )
    metrics = ["ttft_ms"] + list(spans)
    return dict(
        cold_ttft_median_ms=statistics.median(
            r["ttft_ms"] for r in requests if r["phase"] == "cold"
        ),
        retry_ms={
            k: dict(
                median=statistics.median(r[k] for r in retry),
                low=min(r[k] for r in retry),
                high=max(r[k] for r in retry),
            )
            for k in metrics
        },
        retry=retry,
    )


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2))
