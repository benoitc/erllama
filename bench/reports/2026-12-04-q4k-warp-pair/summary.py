import csv,json,hashlib,statistics,sys
from pathlib import Path
w=Path(__file__).parent
all_ranks=[]
for rank in (0,1):
    p=w/f'rank{rank}'
    check=[r for r in csv.reader((p/'check.csv').open()) if r and r[0]=='check']
    assert len(check) in (0,16) and len({r[1] for r in check})==len(check) and all(int(r[3])==65536 for r in check)
    entry={'rank':rank,'check':{'captures':len(check),'floats':len(check)*65536,'differences':sum(int(r[4]) for r in check)}}
    if (p/'time.csv').exists() and (p/'time.csv').stat().st_size:
        data=[r for r in csv.reader((p/'time.csv').open()) if r and r[0]=='timing']
        assert len(data)==16*2*12 and not entry['check']['differences']
        pairs={}
        for _,capture,layer,it,arm,ms in data:
            pairs[(int(capture),int(it),int(arm))]=float(ms)
        deltas=[]
        for c in sorted({k[0] for k in pairs}):
            arm=lambda a:statistics.median(pairs[c,i,a] for i in range(12))
            deltas.append({'call':c,'stock_ms':arm(0),'pair_ms':arm(1),'difference_ms':arm(0)-arm(1)})
        for key in ('stock_ms','pair_ms','difference_ms'):
            entry[key]=statistics.mean(d[key] for d in deltas)
        entry['projected_42_layers_ms']=entry['difference_ms']*42
        entry['faster_captures']=sum(d['difference_ms']>0 for d in deltas)
        entry['captures']=deltas
    logs=[json.loads(line) for line in (p/'resident-samples.jsonl').read_text().splitlines()]
    entry['service']={'observations':len(logs),'discarded_attempts':sum(d['event']=='discarded' for d in logs),'last_health':logs[-1]}
    for phase in ("check","time"):
        probes=[x for x in logs if x.get("job")==phase and x["event"]=="cuda_precheck"]
        if probes:
            entry[phase+"_prechecks"]={"count":len(probes),"max_free_cuda_bytes":max(x["driver_free"] for x in probes),
                                      "required_cuda_bytes":max(x["required"] for x in probes)}
    all_ranks.append(entry)
(w/'summary.json').write_text(json.dumps(all_ranks,indent=2)+'\n')
print([(r['rank'],r['check'],r.get('projected_42_layers_ms')) for r in all_ranks])
