from devrows import *
from statistics import mean
from datetime import datetime
old=E/'e396_dev_history'
a=E/'e548b_public_context'
log=collections.defaultdict(list)
for x in map(json.loads,(old/'stream_requests.jsonl').open()):
    if x['state']=='complete' and ':independent:' in x['key']:log[x['key']].append(x)
costs=[]
for ds in ['sparc','cosql']:
    times=collections.defaultdict(list)
    for i in [1,2,3]:
        for v in read(a/f'calls{i}_{ds}.json').values():
            for w in v.values():times[w['request']].append(w['seconds'])
    calls=read(a/f'calls3_{ds}.json')
    runs=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs'][:6]
    traces=[{(str(t['dialog_id']),t['turn_id']):t for t in map(json.loads,(root/'src/runs'/r['run']/'traces.jsonl').open())} for r in runs]
    rr=[];miss=[];count=collections.Counter()
    for x,y,z in data(ds):
        d,t=z['did'],z['tid'];key=f'{d}.{t}'
        if not t:dia=read(old/ds/(d+'.json'))
        slots=dia['turns'][t]['arms']['independent']['chains'][:6]
        durations=[];ends=[];inputs=outputs=0
        for k,c in enumerate(slots):
            logs=log[f'{ds}:{d}:{t}:independent:{k}']
            matched=[l for l in logs if l['usage']['prompt_tokens']==c['requests'][0]['prompt_tokens']]
            count['duplicate']+=len(logs)-1
            if not matched:miss.append((key,k,c['requests'][0]['prompt_tokens'],[l['usage']['prompt_tokens'] for l in logs]))
            l=(matched or logs)[-1];durations.append(l['elapsed']);ends.append(datetime.fromisoformat(l['at'][:-2]+':'+l['at'][-2:]).timestamp())
            inputs+=l['usage']['prompt_tokens'];outputs+=l['usage']['completion_tokens']
            count['same']+=(c['pred_sql']==traces[k][d,t]['pred_sql'])
        sec=pi=po=0
        if key in calls:
            w=calls[key]['witness'];req=w['request']
            r=read(a/'requests'/ds/(req+'.json'))
            sec=max(times[req]);pi=r['usage']['prompt_tokens'];po=r['usage']['completion_tokens']
            assert sec>1
        rr.append(dict(ds=ds,key=key,private_in=inputs,private_out=outputs,private_max_s=max(durations),span=max(ends)-min(u-v for u,v in zip(ends,durations)),archive_max_s=max(a[d,t]['latency_s'] for a in traces),pac_in=pi,pac_out=po,pac_s=sec))
    print(ds,count,len(miss),miss[:3],{k:round(mean(r[k] for r in rr),3) for k in list(rr[0])[2:]},mean(r['pac_s'] for r in rr if r['pac_s']))
    costs.extend(rr)
save('cost',costs)
