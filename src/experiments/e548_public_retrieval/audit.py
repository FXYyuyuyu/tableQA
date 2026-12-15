from retrieve import *
from collections import Counter
for ds in ('sparc','cosql'):
    refs=g.read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs'][6]['run']
    trace={(str(t['dialog_id']),t['turn_id']):t for t in map(json.loads,(g.ROOT/'src/runs'/refs/'traces.jsonl').open())}
    calls=g.read(BASE/f'short2_{ds}.json')
    audit={}
    for k in calls:
        did,t=k.split('.');t=int(t)
        last=trace[did,t-1]
        m=re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$',last.get('response') or '')
        sc=m.group(1).strip() if m else last['question']
        old=lexical(sc+' '+trace[did,t]['question'])[:4]
        new=lexical(' '.join(trace[did,i]['question'] for i in range(t+1)))[:4]
        audit[k]=dict(old=old,new=new,old_sc=sc)
    g.write(H/f'audit_{ds}.json',audit)
    print(ds,len(calls),sum(r['old']!=r['new'] for r in audit.values()),sum(r['old'][0]!=r['new'][0] for r in audit.values()),Counter(len(set(r['old'])&set(r['new'])) for r in audit.values()))
