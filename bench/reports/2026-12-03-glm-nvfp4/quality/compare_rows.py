"""Compare two archives of fixed-history rows. Run with RAW_DIR OUTPUT_DIR."""
import csv
import json
import math
import statistics as stats
import struct
import sys
from collections import defaultdict
from pathlib import Path


def read_rows(directory, metadata):
    rows = list(struct.iter_unpack('<4i2d', (directory / metadata['rows']).read_bytes()))
    assert len(rows) == metadata['n']
    return rows


def compare(raw, out):
    groups = defaultdict(list)
    mismatches = []
    directories = [raw / (arm + '-quality') for arm in ('q4k', 'nvfp4')]
    lists = [sorted(p.name for p in d.glob('*.json') if 'rows' in json.loads(p.read_bytes()))
             for d in directories]
    assert lists[0] == lists[1] and len(lists[0]) == 56
    for name in lists[0]:
        meta, candidate = [json.loads((d / name).read_bytes()) for d in directories]
        assert meta == candidate
        original, trial = [read_rows(d, meta) for d in directories]
        correct = [0, 0]
        diffs = []
        agreed = flagged = 0
        for a, b in zip(original, trial):
            assert a[:2] == b[:2] and all(math.isfinite(x) for x in (*a[4:], *b[4:]))
            correct[0] += a[1] == a[2]
            correct[1] += b[1] == b[2]
            diffs.append(b[4] - a[4])
            if a[2] == b[2]:
                agreed += 1
            else:
                review = max(a[5], b[5]) > 0.5
                flagged += review
                mismatches.append([meta['id'], a[0], a[1], a[2], a[3], a[5], b[2], b[3], b[5], int(review)])
        groups[meta['workload']].append(dict(id=meta['id'], positions=len(diffs),
            doc_delta=stats.mean(diffs), agreed=agreed, flagged=flagged,
            q4k_correct=correct[0], nvfp4_correct=correct[1]))
    with (out / 'disagreements.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(['id','position','target','q4k_best','q4k_second','q4k_margin',
                         'nvfp4_best','nvfp4_second','nvfp4_margin','review'])
        writer.writerows(mismatches)
    metrics = {}
    for w, docs in groups.items():
        n = sum(d['positions'] for d in docs)
        deltas = [d['doc_delta'] for d in docs]
        avg = stats.mean(deltas)
        half = {7: 2.364624252, 15: 2.131449546}[len(docs)-1] * stats.stdev(deltas) / math.sqrt(len(docs))
        metrics[w] = dict(documents=len(docs), positions=n, nll_delta=avg, interval=[avg-half,avg+half],
                          **{k:sum(d[k] for d in docs) for k in ('agreed','flagged','q4k_correct','nvfp4_correct')})
    result = dict(workloads=metrics, overall_nll=stats.mean(m['nll_delta'] for m in metrics.values()),
                  positions=sum(m['positions'] for m in metrics.values()), disagreements=len(mismatches),
                  manual_review=sum(m['flagged'] for m in metrics.values()), downstream_task_evals=None)
    (out / 'documents.json').write_text(json.dumps(groups, indent=2)+'\n')
    (out / 'scores.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    compare(*map(Path, sys.argv[1:]))
