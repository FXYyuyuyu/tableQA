"""Measure when a donor rewrite resolves a reference using a user-grounded value."""
import json
from pathlib import Path
import re
from collections import Counter
from cards import route, mention, request_text, execute

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'e531_reconstructed'
REWRITE=re.compile(r'^\s*SELF[- ]CONTAINED\s*:\s*(.+)$',re.I|re.M)
QUOTE=re.compile(r"""['"“]([^'"”]+)['"”]""")

def witness(ds,db,question,prior,rewrite,sqls):
    from evidence import observations
    from cards import REFERENCE
    if not rewrite or not prior or not REFERENCE.search(request_text(question)):
        return []
    if any(not mention(prior+' '+question,v) for v in QUOTE.findall(rewrite)):
        return []
    found=[]
    for k,s in enumerate(sqls):
        for op,field,value in sorted(observations(ds,db,s,execute(ds,db,s))):
            if op=='eq' and len(value)>=3 and mention(prior,value) and mention(rewrite,value) and not mention(question,value):
                found.append(dict(field=field,value=value,source=k))
    return found

def run(ds):
    read=lambda p:json.loads(p.read_text())
    ids=set(read(BASE/f'plan_{ds}.json'))
    meta={(r['did'],r['tid']):r for r in read(HERE.parent/f'e383_baseline_interface/pool_{ds}_scoped_values.json') if r['did'] in ids}
    stats=Counter(); out=[]
    for did in sorted(ids):
        data=read(BASE/'rollouts'/ds/f'{did}.json')
        for tid,entry in enumerate(data[1:],1):
            r,old=meta[did,tid],meta[did,tid-1]
            sqls=[t['sql'] for t in entry['roles']]
            earlier=[t['sql'] for t in data[tid-1]['roles']]
            message=route(ds,r['db'],did,tid,r['q'],old['q'],sqls,earlier)
            if not message:
                continue
            stats['gate']+=1
            req=entry['roles'][2]['request']
            raw=read(BASE/'requests'/ds/f'{req}.json')['text'].split('</think>')[-1]
            text=REWRITE.search(raw)
            facts=witness(ds,r['db'],r['q'],old['q'],text[1] if text else '',sqls)
            if facts:
                stats['new_scope']+=1
                out.append(dict(did=did,tid=tid,rewrite=text[1],facts=facts))
    (HERE/f'rewrite_{ds}.json').write_text(json.dumps(dict(stats=stats,observations=out),indent=2))
    print(ds,stats,flush=True)

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        run(ds)
