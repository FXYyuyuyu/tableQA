"""Give P3 voting rights only when no executable pair of core candidates agrees."""
from pathlib import Path
import json
import sys
import pickle
from collections import defaultdict,Counter

HERE=Path(__file__).resolve().parent
ds=sys.argv[1];base=HERE.parent
folder=HERE/ds/'symmetric'
sys.path.insert(0,str(base/'e526_specialized_trio'))
import score526 as score
sys.path.insert(0,str(base/'e476_evolutionary_chains'))
from policy import execute
score.HERE=folder
read=score.read
rows=read(folder/'rows.json')
plan=read(folder/'transfer_plan.json')['selected']
gen={d:read((HERE/ds if p['kind']=='P3_support' else folder)/'generation'/f'{d}.json') for d,p in plan.items()}
hist={d['did']:d['turns'] for d in map(json.loads,(score.ARCHIVE/f'dialogs_{ds}.jsonl').open())}
ref=read(base/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
cache.update(pickle.loads((folder/'score_cache'/f'prepare_{ds}.pkl').read_bytes()))
inputs=[];jobs=set();exposed=Counter()
arms=('native4','control4','pulse4')
from sqlparse import split
for i,(r,meta) in enumerate(zip(rows,ref)):
    did,tid=r['did'],r['tid']; db=r['db']; raw=[s['pred_sql'] or '' for s in hist[did][tid]['arms']['independent']['chains']]
    assert (did,tid,db)==(meta['did'],meta['tid'],meta['db'])
    choices={}
    for arm in arms:
        sql=[raw[k] for k in (0,2,5,6)]
        if arm!='native4' and did in gen and tid>=plan[did]['first']:
            s=gen[did][tid-plan[did]['first']][arm[:-1]]['sql']
            sql[-1]=s if len(split(s))==1 else ''
        core=[r['arms'][arm]['slots'][j] for j in (0,2,3)]
        results=[execute(ds,db,s)[:2] for s in core]
        valid=[sig for status,sig in results if status in ('ok','empty')]
        if len(set(valid))==len(valid):
            exposed[arm]+=1
        else:
            sql.pop(1)
        choices[arm]=sql
    inputs.append((i,meta,choices))
    jobs.update((ds,s,r['gold'],db) for v in choices.values() for s in v)
empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
for job in jobs:
    if not job[1]:cache[job]=empty
system=score.frozen_system()
assert not jobs-cache.keys()
new=score.select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':system}})
grades={}
def key(r,s):return ('train',ds,r['db'],s,r['gold'])
for r in rows:
    for a in r['arms'].values():
        grades[key(r,a['chosen'])]=a['ts']
        grades.update({key(r,s):f for s,f in zip(a['slots'],a['ok'])})
missing={key(r,a['chosen']) for r in new for a in r['arms'].values() if a['chosen']}-grades.keys()
grades.update({k:v['ts'] for k,v in score.label(ds,missing).items()})
checks=defaultdict(list)
for r,old in zip(new,rows):
    def label(a):return bool(a['chosen']) and grades[key(r,a['chosen'])]
    checks[r['did']].append(dict(**{a:label(r['arms'][a]) for a in arms},native3=old['arms']['native3']['ts']))
def compare(a,b):
    c=Counter()
    for rs in checks.values():
        c['qm_win']+=sum(r[a] and not r[b] for r in rs)
        c['qm_loss']+=sum(r[b] and not r[a] for r in rs)
        im=[all(r[k] for r in rs) for k in (a,b)]
        c['im_win']+=im==[True,False];c['im_loss']+=im==[False,True]
    return c
out=dict(exposed=exposed,vs_trio=compare('native4','native3'),sharing=compare('pulse4','control4'),
         scores={k:[sum(r[k] for rs in checks.values() for r in rs),sum(all(r[k] for r in rs) for rs in checks.values())] for k in (*arms,'native3')})
score.write(folder/'reserve.json',out)
print(ds,out,flush=True)
