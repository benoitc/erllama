"""List target GPU kernel time before the first FP32 logits exchange in eight-row forwards."""
import csv
import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

def per_rank(path):
    with gzip.open(path) as f:
        trace = json.load(f)
    events = [(s, e, trace['names'][i], g) for s,e,i,_,g,_ in trace['events']]
    markers = [i for i, (_, _, name, grid) in enumerate(events) if 'op_repeat' in name and grid==[16,4,8]]
    rounds = []
    for a,b in zip(markers,markers[1:]):
        segment=events[a:b]
        head=next(i for i,e in enumerate(segment) if 'AllReduce_f32' in e[2])
        assert sum('AllReduce_bf16' in e[2] for e in segment[:head])==90
        times, counts = Counter(), Counter()
        for start,end,name,grid in segment[:head]:
            if "mul_mat_q_few<(ggml_type)8," in name and grid==[256,1,1]:
                name="Q8_0 few-row grid 256x1x1"
            if '(' in name:
                name=name.split('(')[0] if '<' not in name.split('(')[0] else name.split('<')[0]
            key=name.removeprefix('void ').split('<')[0]
            times[key]+=(end-start)/1e6
            counts[key]+=1
        rounds.append((times,counts))
    assert rounds
    return sorted([(name,statistics.mean(t[name] for t,c in rounds),
                    statistics.mean(c[name] for t,c in rounds)) for name in set().union(*(t for t,c in rounds))],
                  key=lambda r:-r[1])

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['rank','family','summed_kernel_ms_per_verify','calls_per_verify'])
    for rank in [0,1]:
        for name,ms,calls in per_rank(Path(sys.argv[1])/f'erllama-r{rank}.json.gz'):
            out.writerow([rank,name,round(ms,4),round(calls,3)])
