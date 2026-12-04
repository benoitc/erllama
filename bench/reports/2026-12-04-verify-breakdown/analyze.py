"""Reproduce the two-rank GLM eight-row profiles from the archived Nsight exports."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


MS = 1_000_000  # ns
SESSION_START = [1796054621184811124, 1796054621778158986]
HASHES = {
    "erllama": [
        "7c2dd63c3ad75bbaa2549e627886b02f714ee38a4795f8938c088fdf095b5211",
        "95a57753397ec4717d43a87ba42bc0d32400aaa7e94182f8900a75d05d006aa7",
    ],
    "tf": [
        "04eaa14284f36d5eb93d0e304ba576d05cbcdc72192edc8104d0f4691f51d5fa",
        "a0904c5bb03488fb42afadf8d21457648c07174f5eec472b72d0c70a0fd13aa3",
    ],
}


class Event(NamedTuple):
    start: int
    end: int
    name: str
    grid: list
    size: int

    @property
    def duration(self):
        return self.end - self.start


def read(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unrecognized trace {path}")
    trace = json.loads(gzip.decompress(data))
    return [
        Event(a, b, trace["names"][idx], grid, size)
        for a, b, idx, _, grid, size in trace["events"]
    ]


def group(e, engine):
    name, grid = e.name, e.grid
    if engine == "tf":
        if name.startswith("tf_exl3_"):
            return "experts"
        if name.startswith("glm_mm"):
            return "output" if grid == [1210, 1, 1] else "quantized projections"
        if name == "roce_gather" or "nccl" in name.lower():
            return "collectives"
    else:
        if "mul_mat_q<(ggml_type)12" in name or (
            "mul_mat_q_few<(ggml_type)12" in name and grid == [64, 64, 1]
        ):
            return "experts"
        if "mul_mat_q_few" in name and grid == [4840, 1, 1]:
            return "output"
        if any(
            s in name for s in ("mul_mat_q_few", "mul_mat_vec_q<", "quantize_mmq_few")
        ):
            return "quantized projections"
        if "nccl" in name.lower():
            return "collectives"
    return "other GPU work"


def marker(e, engine):
    if engine == "tf":
        return e.name == "tf_glm_embed_b16" and e.grid == [8, 16, 1]
    return "op_repeat" in e.name and e.grid == [16, 4, 8]


class Round(NamedTuple):
    index: int
    events: list
    reductions: list
    last: Event
    closed: bool


def rounds(events, engine):
    starts = [i for i, e in enumerate(events) if marker(e, engine)]
    result = []
    for index, (a, b) in enumerate(zip(starts, starts[1:] + [len(events)])):
        es = events[a:b]
        closed = b < len(events)
        heads = [i for i, e in enumerate(es) if group(e, engine) == "output"]
        if not closed and not heads:
            continue
        (head,) = heads
        forward = es[: head + 1]
        tail = es[head + 1 :]
        coll = [e for e in forward if group(e, engine) == "collectives"]
        assert len(coll) == 90
        if engine == "tf":
            assert sum(e.name == "tf_exl3_grouped_1_k8r8p" for e in forward) == 84
            assert tail[0].name == "tf_glm_top1_rows" and tail[1].name == "roce_gather"
            last = (
                tail[2]
                if tail[2].name == "memcpy-2" and tail[2].size == 256
                else tail[1]
            )
        else:
            assert sum(group(e, engine) == "experts" for e in forward) == 84
            end = next(
                i
                for i, e in enumerate(tail)
                if e.name == "memcpy-2" and e.size == 761856
            )
            assert all("AllReduce_bf16" in e.name for e in coll)
            assert sum("AllReduce_f32" in e.name for e in tail[:end]) == 2
            last = tail[end]
        result.append(Round(index, forward, coll, last, closed))
    return result


def operation(name):
    prefix = name.removeprefix("void ").split("(")[0].split("<")[0]
    if prefix in ("k_bin_bcast", "unary_op_kernel", "unary_gated_op_kernel"):
        return prefix + "/" + name.split("<&")[1].split(",")[0]
    return prefix


def breakdown(engine, rank, records):
    complete = [r for r in records if r.closed]
    ops = defaultdict(Counter)
    shapes = defaultdict(Counter)
    for r in complete:
        for e in r.events:
            if group(e, engine) == "other GPU work":
                for counts, key in (
                    (ops, (operation(e.name),)),
                    (shapes, (operation(e.name), "x".join(map(str, e.grid)), e.name)),
                ):
                    counts[key]["calls"] += 1
                    counts[key]["ns"] += e.duration

    def rows(counts):
        n = len(complete)
        return [
            [engine, rank, n, *key, values["calls"] / n, values["ns"] / (MS * n)]
            for key, values in sorted(counts.items(), key=lambda item: -item[1]["ns"])
        ]

    return rows(ops), rows(shapes)


def pair_ranks(rank0, rank1):
    origin_delta = SESSION_START[1] - SESSION_START[0]
    pairs = []
    details = []
    for r0 in rank0:
        possibilities = [
            r1
            for r1 in rank1
            if abs(r1.events[0].start + origin_delta - r0.events[0].start) < 5 * MS
        ]
        if not possibilities:
            continue
        (r1,) = possibilities
        pairs.append((r0, r1))
        for i, (a, b) in enumerate(zip(r0.reductions, r1.reductions, strict=True)):
            details.append(
                [
                    r0.index,
                    r1.index,
                    i + 1,
                    a.start,
                    a.end,
                    b.start,
                    b.end,
                    (b.start + origin_delta - a.start) / MS,
                    (b.end + origin_delta - a.end) / MS,
                    (a.duration - b.duration) / MS,
                ]
            )
    assert [(a.index, b.index) for a, b in pairs] == list(zip(range(4, 15), range(11)))
    # Necessary overlap of corresponding nonempty ring kernels bounds one constant
    # adjustment applied to rank 1's nominal time. It does not measure host waiting.
    lower = max(row[3] - origin_delta - row[6] for row in details)
    upper = min(row[4] - origin_delta - row[5] for row in details)
    assert lower <= upper
    timing = []
    for x, y in pairs:
        diffs = [
            (a.duration - b.duration) / MS
            for a, b in zip(x.reductions, y.reductions, strict=True)
        ]
        start = (y.events[0].start + origin_delta - x.events[0].start) / MS
        first = (y.reductions[0].start + origin_delta - x.reductions[0].start) / MS
        last = (y.last.end + origin_delta - x.last.end) / MS
        timing.append(
            [
                x.index,
                y.index,
                x.events[0].start,
                y.events[0].start,
                start,
                start + lower / MS,
                start + upper / MS,
                first,
                last,
                (x.last.end - x.events[0].start) / MS,
                (y.last.end - y.events[0].start) / MS,
                sum(e.duration for e in x.reductions) / MS,
                sum(e.duration for e in y.reductions) / MS,
                diffs[0],
                sum(diffs[1:]),
                sum(diffs),
            ]
        )
    return timing, details, (lower, upper)


def save(path, columns, rows):
    with path.open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(columns.split())
        for row in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "erllama", type=Path, help="directory with erllama-r{0,1}.json.gz"
    )
    parser.add_argument("tf", type=Path, help="directory with tf-r{0,1}.json.gz")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ops, shapes, erllama = [], [], []
    summaries = {}
    for engine in ("erllama", "tf"):
        for rank, digest in enumerate(HASHES[engine]):
            src = getattr(args, engine) / f"{engine}-r{rank}.json.gz"
            ranks = rounds(read(src, digest), engine)
            a, b = breakdown(engine, rank, ranks)
            ops.extend(a)
            shapes.extend(b)
            ms = sum(row[-1] for row in a)
            reference = {
                "erllama": [18.808591, 19.353089],
                "tf": [10.564614, 10.522456],
            }
            assert abs(ms - reference[engine][rank]) < 0.000001, (engine, rank, ms)
            summary = summaries[f"{engine}-r{rank}"] = {
                "complete_marker_intervals": a[0][2],
                "other_gpu_ms": ms,
                "other_gpu_activities_per_round": sum(row[-2] for row in a),
            }
            if engine == "erllama":
                erllama.append(ranks)
                adjacent = [
                    [
                        x.duration + y.duration
                        for x, y in zip(r.events, r.events[1:])
                        if "mul_mat_f<__nv_bfloat162" in x.name
                        and "mul_mat_f<__nv_bfloat162" in y.name
                        and x.grid == [4, 1, 1]
                        and y.grid == [128, 1, 1]
                    ]
                    for r in ranks
                    if r.closed
                ]
                assert all(len(pairs) == 68 for pairs in adjacent)
                summary["adjacent_bf16_pairs_per_round"] = 68
                summary["adjacent_bf16_gpu_ms"] = mean(map(sum, adjacent)) / MS
    timing, details, bounds = pair_ranks(*erllama)
    save(
        args.out / "operations.csv",
        "engine rank rounds operation calls_per_round ms_per_round",
        ops,
    )
    save(
        args.out / "shapes.csv",
        "engine rank rounds operation grid kernel calls_per_round ms_per_round",
        shapes,
    )
    save(
        args.out / "rounds.csv",
        "r0_idx r1_idx r0_start_ns r1_start_ns nominal_r1_lag_ms "
        "lag_lower_ms lag_upper_ms first_reduce_nominal_lag_ms logits_end_nominal_lag_ms "
        "r0_verify_ms r1_verify_ms r0_bf16_ms r1_bf16_ms first_delta_ms rest_delta_ms total_delta_ms",
        timing,
    )
    save(
        args.out / "collectives.csv",
        "r0_idx r1_idx ordinal r0_start_ns r0_end_ns r1_start_ns "
        "r1_end_ns nominal_start_lag_ms nominal_end_lag_ms duration_r0_minus_r1_ms",
        details,
    )
    summary = {
        "session_start_utc_ns": SESSION_START,
        "sha256": HASHES,
        "ranks": summaries,
        "paired_rounds": len(timing),
        "paired_bf16_kernels": len(details),
        "conditional_rank1_clock_adjustment_ns": bounds,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{len(timing)} paired verifies, {len(details)} paired collectives, "
        f"constant rank-1 time adjustment bounds (ns) {bounds}"
    )
    for idx, label in [
        (4, "nominal start lag"),
        (5, "adjusted start lag lower"),
        (6, "upper"),
        (9, "r0 verify"),
        (10, "r1 verify"),
        (11, "r0 BF16"),
        (12, "r1 BF16"),
        (13, "first BF16 delta"),
        (14, "other 89 delta"),
        (15, "total BF16 delta"),
    ]:
        values = [r[idx] for r in timing]
        print(f"{label}: mean {mean(values):.4f}, median {median(values):.4f} ms")


if __name__ == "__main__":
    main()
