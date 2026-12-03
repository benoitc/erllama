"""Summarize same-window serving and exported Nsight GPU events (RAW_DIR REPORT_DIR)."""
import csv
import gzip
import json
import statistics as stats
import sys
from pathlib import Path


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace_rounds(path, arm, rank):
    with gzip.open(path) as f:
        trace = json.load(f)
    events = [(s, e, trace['names'][i], g) for s, e, i, _, g, _ in trace['events']]
    markers = [i for i, (_, _, name, grid) in enumerate(events)
               if 'op_repeat' in name and grid == [16, 4, 8]]
    rows = []
    for a, b in zip(markers, markers[1:]):
        segment = events[a:b]
        bf16 = [i for i, e in enumerate(segment) if 'AllReduce_bf16' in e[2]]
        f32 = [i for i, e in enumerate(segment) if 'AllReduce_f32' in e[2]]
        assert len(bf16) == 90 and len(f32) == 2 and f32[0] > bf16[-1]
        target = segment[:f32[0]]
        experts = [e for e in target if ('mul_mat' in e[2] and
                   ('(ggml_type)40' if arm == 'nvfp4' else '(ggml_type)12') in e[2])]
        assert len(experts) == 84
        rows.append(dict(arm=arm, rank=rank, round=len(rows)+1, layer_reductions=len(bf16),
            logits_reductions=len(f32), expert_launches=len(experts),
            expert_kernel_ms=sum(end-start for start,end,_,_ in experts)/1e6))
    assert rows
    return rows


def summarize(raw, out):
    counters, traces, summary = [], [], {}
    for arm in ['q4k','nvfp4']:
        rates, latencies, rounds_ms, tokens_per_round, ratios = [], [], [], [], []
        for i in range(4):
            run = json.loads((raw/f'{arm}-timed'/f'{i}.json').read_bytes())
            http, native = run['http'], run['native']
            req = http['requests']
            r = native['rounds']
            assert len(req) == 4 and all(x['completion_tokens'] == 250 and x['status'] == 200 and
                x['text_bytes'] > 0 and x['reasoning_bytes'] == 0 for x in req)
            assert run['rank_reductions'][0] == run['rank_reductions'][1]
            for rank, count in enumerate(run['rank_reductions']):
                assert count % 90 == 0
                counters.append(dict(arm=arm, repeat=i, rank=rank, layer_reductions=count, forwards=count//90))
            if i:
                rates.append(http['aggregate_tps'])
                latencies.extend(1000*x['ttft'] for x in req)
                rounds_ms.append(native['verify_us']/1000/r)
                tokens_per_round.append(http['tokens']/r)
                ratios.append(native['accepted']/native['drafted'])
        summary[arm] = dict(tps_repeats=rates, mean_tps=stats.mean(rates),
            median_ttft_ms=stats.median(latencies), mean_verify_ms=stats.mean(rounds_ms),
            mean_output_per_native_round=stats.mean(tokens_per_round), mean_acceptance=stats.mean(ratios))
        for rank in [0,1]:
            traces.extend(trace_rounds(raw/f'{arm}-trace'/f'erllama-r{rank}.json.gz',arm,rank))
    save_csv(out/'rank-reductions.csv', counters)
    save_csv(out/'traces'/'verify.csv', traces)
    path = out/'measurements.json'
    measured = json.loads(path.read_bytes())
    measured.update(stage='matched trial complete', matched_window=summary,
                    quality_scores=json.loads((out/'quality'/'scores.json').read_bytes()))
    path.write_text(json.dumps(measured,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    for arm in summary:
        print(arm, [stats.mean(x['expert_kernel_ms'] for x in traces if x['arm']==arm and x['rank']==i) for i in [0,1]])


if __name__ == '__main__':
    summarize(*map(Path,sys.argv[1:]))
