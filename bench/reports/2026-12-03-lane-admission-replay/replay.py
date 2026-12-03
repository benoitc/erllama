"""Replay the archived E1 long-arrival trace without running a model."""
import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

ARCHIVE = '2431618808ecc7b06a3ffdba55b0091afac109795ccc2299bc4e8f953a5f2571'


def read_run(archive, arm, name):
    member = 'evidence/runs/' + arm + '-r2/' + name + '.json'
    return json.load(archive.extractfile(member))


def stock_trace(archive):
    trace = read_run(archive, 'stock', 'mixed-trace')
    mixed = [tick['ops'] for tick in trace
             if {op[1] for op in tick['ops']} == {'decode', 'prefill'}]
    rows = [sum(n for _, tag, n in ops if tag == 'prefill') for ops in mixed]
    by_request = Counter()
    for ops in mixed:
        for seq, tag, n in ops:
            if tag == 'prefill':
                by_request[seq] += n
    assert rows == [512, 512, 512, 80]
    assert sorted(by_request.values()) == [779, 837]
    return rows, min(by_request.values())


def elapsed(rows, spans, limit, issue_only_at_tick_end):
    time_ms = 0.
    for count, ms in zip(rows, spans, strict=True):
        if limit <= count:
            return time_ms + (ms if issue_only_at_tick_end else ms * limit / count)
        time_ms += ms
        limit -= count
    raise ValueError('requested more rows than the batch contains')


def replay(raw, rows, shortest):
    leaders, newcomers = raw['requests'][:2], raw['requests'][2:]
    first_submission = min(r['start'] for r in newcomers)
    last_first_text = max(r['first_visible_s'] for r in newcomers)
    # Client-side intervals; the archived scheduler trace did not retain tick timestamps.
    streams = []
    for leader in leaders:
        times = [leader['start'] + t for t in leader['arrivals_s']]
        spans = [1000 * (b-a) for a,b in zip(times,times[1:])
                 if b >= first_submission and a <= last_first_text and b-a > 0.5]
        assert len(spans) == len(rows)
        streams.append(spans)
    spans = list(map(median, zip(*streams, strict=True)))
    stock = 1000 * median(r['ttft'] for r in newcomers)
    return {
        'stock_ms': stock, 'required_ms': 0.60 * stock,
        'mixed_tick_gap_proxy_ms': spans,
        'outside_four_spans_ms': stock - sum(spans),
        'same_chunks_zero_wait_ms': sum(spans),
        'shortest_first_tick_end_ms': (elapsed(rows, spans, shortest, True) + sum(spans)) / 2,
        'shortest_first_fractional_ms': (elapsed(rows, spans, shortest, False) + sum(spans)) / 2,
    }


def main(filename):
    path = Path(filename)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE:
        raise ValueError('unexpected E1 archive hash')
    with tarfile.open(path) as archive:
        rows, shortest = stock_trace(archive)
        cases = [replay(read_run(archive, 'stock', f'long-{i}'), rows, shortest)
                 for i in [1, 2, 3]]
        lane_trace = read_run(archive, 'lane', 'mixed-trace')
        decode_reserved = sum(tick['weight'] < 0 for tick in lane_trace)
        lane = [1000 * median(r['ttft'] for r in
                              read_run(archive, 'lane', f'long-{i}')['requests'][2:])
                for i in [1, 2, 3]]
        report = json.load(archive.extractfile('evidence/report/measurements.json'))
        traced_control = replay(read_run(archive, 'stock', 'long-4'), rows, shortest)
    return {
        'source_sha256': digest, 'rows_per_mixed_tick': rows,
        'new_prompt_rows': [shortest, sum(rows) - shortest],
        'stock_repeats': cases, 'traced_stock_control': traced_control,
        'lane_observed_ms_by_repeat': lane, 'lane_reserved_decode_ticks_in_trace': decode_reserved,
        'medians_ms': {k:median(r[k] for r in cases) for k in cases[0]
                       if k != 'mixed_tick_gap_proxy_ms'},
        'measured_25pct_budget_fixed_history': report['correctness']['gate']['long-fixed'],
        'standing_post_first_round_ms': {arm: report['medians'][arm]['standing']['post_first_round_ms']
                                        for arm in ['stock','lane']},
    }


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1]), indent=2))
