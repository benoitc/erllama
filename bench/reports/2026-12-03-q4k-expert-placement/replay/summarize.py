"""Summarize paired CUDA-event replay samples and verify the live pointer evidence."""
import csv
import json
import re
import statistics
import sys
from pathlib import Path


def summarize(directory):
    arms = ('device_stock', 'mapped_host_stock')
    results = []
    calls = {42*w+l for w in (3, 9, 19, 32) for l in (1, 15, 28, 40)}
    for rank in (0, 1):
        with (directory/f'rank{rank}.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 16*12*2 and {int(r['call']) for r in rows} == calls
        timings = {name: [] for name in arms}
        for call in sorted(calls):
            group = [r for r in rows if int(r['call']) == call]
            assert len({(r['layer'], r['half'], r['experts']) for r in group}) == 1
            for i, name in zip((0, 2), arms):
                records = [r for r in group if int(r['arm']) == i]
                assert sorted(int(r['pair']) for r in records) == list(range(12))
                timings[name].append(statistics.median(float(r['ms']) for r in records))
        avg = {name: statistics.mean(ms) for name,ms in timings.items()}
        ptrs = list(csv.reader((directory/f'placement-r{rank}.csv').read_text().splitlines()))
        assert len(ptrs) == 84 and len({r[0] for r in ptrs}) == 84
        assert all(r[2]=='0' for r in ptrs)
        bad = re.findall(r'four_warps sample (\d+) mismatches (\d+) of 65536', (directory/f'rank{rank}.log').read_text())
        assert len(bad)==16 and {int(call) for call,_ in bad}==calls
        assert {r[0] for r in ptrs} == {f'blk.{layer}.ffn_{part}_exps.weight' for layer in range(3,45) for part in ('up','gate')}
        assert all(r[4:] == ['0','4096','1024','288'] for r in ptrs)
        results.append(dict(rank=rank, weight_buffers=sorted({r[1] for r in ptrs}),
            cuda_memory_types=sorted({int(r[3]) for r in ptrs}), weight_count=len(ptrs),
            four_warp_changed_values=sum(int(v) for _,v in bad), four_warp_failed_captures=sum(int(v)>0 for _,v in bad),
            verified_output_values_per_arm=len(calls)*65536, mean_ms=avg,
            projected_ms_saved_per_round={name:42*(avg[arms[0]]-avg[name]) for name in arms[1:]},
            wins={name:sum(v<base for v,base in zip(timings[name],timings[arms[0]])) for name in arms[1:]}))
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
