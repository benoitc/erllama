"""Summarize the raw matched HTTP records and the pre-agreed quality screens."""

import json
from pathlib import Path
import statistics as st
import sys


def load(p):
    return json.loads(p.read_bytes())


def http(d):
    repeats = []
    legs = sorted(int(p.stem) for p in d.glob("[0-9]*.json"))
    if legs != list(range(len(legs))) or len(legs) < 2:
        raise ValueError(f"expected a warm-up and at least one timed leg: {d} {legs}")
    first = load(d / "first.json") if (d / "first.json").exists() else None
    for i in legs:
        row = load(d / f"{i}.json")
        h = row["http"]
        n = row["native"]
        qs = h["requests"]
        a, b = row["rank_reductions"]
        if (
            a != b
            or a <= 0
            or a % 90
            or not n["accepted"]
            or not n["drafted"]
            or not n["rounds"]
        ):
            raise ValueError(f"bad reductions or missing drafting: {d} repeat {i}")
        if i:
            repeats.append(
                dict(
                    tps=h["aggregate_tps"],
                    ttft_ms=[q["ttft"] * 1000 for q in qs],
                    wall=h["wall"],
                    verify_ms=n["verify_us"] / 1000 / n["rounds"],
                    rounds=n["rounds"],
                    accepted=n["accepted"],
                    drafted=n["drafted"],
                    tokens_per_round=h["tokens"] / n["rounds"],
                    reductions=[a, b],
                )
            )
    return dict(
        repeats=repeats,
        load_ms=first and first.get("load_ms"),
        first_request_ms=first and first["wall_ms"],
        mean_tps=st.mean(r["tps"] for r in repeats),
        median_tps=st.median(r["tps"] for r in repeats),
        range_tps=[min(r["tps"] for r in repeats), max(r["tps"] for r in repeats)],
        median_ttft_ms=st.median(v for r in repeats for v in r["ttft_ms"]),
        mean_verify_ms=st.mean(r["verify_ms"] for r in repeats),
    )


def quality(src, out):
    # The archived comparison function hardcodes the old arm name in its keys.
    import importlib.util

    name = Path(__file__).with_name("compare_rows.py")
    spec = importlib.util.spec_from_file_location("compare_rows", name)
    comp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comp)
    alias = out / "aliases"
    alias.mkdir()
    (alias / "q4k-quality").symlink_to((src / "stock/quality").resolve())
    (alias / "nvfp4-quality").symlink_to((src / "full/quality").resolve())
    comp.compare(alias, out)
    for name in ("scores.json", "documents.json", "disagreements.csv"):
        f = out / name
        f.write_text(f.read_text().replace("nvfp4_", "k3_"))
    scores = load(out / "scores.json")
    work = scores["workloads"]
    votes = sum(w["agreed"] for w in work.values())
    count = sum(w["positions"] for w in work.values())
    agreement = votes / count
    passed = (
        scores["overall_nll"] <= 0.01
        and agreement >= 0.95
        and all(
            w["interval"][1] <= 0.02
            and w["agreed"] / w["positions"] >= 0.90
            and (w["q4k_correct"] - w["k3_correct"]) / w["positions"] <= 0.02
            for w in work.values()
        )
    )
    result = dict(
        screen_passed=passed,
        agreement=agreement,
        manual_review_required=scores["manual_review"],
        downstream_scores=None,
        serving_qualified=False,
    )
    (out / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1] == "http":
        print(
            json.dumps(
                {
                    leg: http(Path(sys.argv[2]) / leg)
                    for leg in (sys.argv[3:] or ["stock/timed", "full/timed"])
                },
                indent=2,
            )
        )
    else:
        quality(*map(Path, sys.argv[2:]))
