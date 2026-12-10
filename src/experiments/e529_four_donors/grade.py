"""Replay the frozen selector on the full training mirror using the actual P7 branches."""
import json
import pickle
import time
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import sqlparse

HERE=Path(__file__).resolve().parent
ds=sys.argv[1]
symmetric=sys.argv[2:]==["symmetric"]
if symmetric:sys.argv=sys.argv[:2]
BASE=HERE.parent
sys.path.insert(0,str(BASE/'e526_specialized_trio'))
import score526 as score
score.HERE=(HERE/ds/"symmetric") if symmetric else HERE
read=score.read
base_folder=HERE/ds
folder=score.HERE if symmetric else base_folder
plan=read(folder/'transfer_plan.json')['selected']
generated={}
for did,entry in plan.items():
    branch=base_folder if symmetric and entry['kind']=='P3_support' else folder
    path=branch/'generation'/f'{did}.json'
    until=time.monotonic()+1800
    while not path.exists():
        if time.monotonic()>until:raise TimeoutError(path)
        time.sleep(2)
    generated[did]=read(path)
wdir=folder/'witness'
deadline=time.monotonic()+1200
while not symmetric and not (wdir/'facts.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('witness gate manifest')
    time.sleep(2)
facts={} if symmetric else read(wdir/'facts.json')
witness={}
for did in facts:
    file=wdir/'generation'/f'{did}.json'
    while not file.exists():
        if time.monotonic()>deadline:raise TimeoutError(file)
        time.sleep(2)
    witness[did]=read(file)
    assert [r['tid'] for r in witness[did]]==[r['tid'] for r in generated[did]]
history={d['did']:d['turns'] for d in map(json.loads,(score.ARCHIVE/f'dialogs_{ds}.jsonl').open())}
meta=read(BASE/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
reference=read(BASE/f'e523_compact_roster/rows_full_{ds}.json')
cal=read(BASE/f'e448_cluster_scores/calibration_{ds}.json')
arms=('native3','native4','control3','pulse3','control4','pulse4','witness4','cards_on_witness4')
inputs=[]; jobs=set()
for did,rows in generated.items():
    assert [t['tid'] for t in rows]==list(range(plan[did]['first'],len(history[did])))
for i,row in enumerate(meta):
    did,tid=row['did'],row['tid']
    raw=[s['pred_sql'] or '' for s in history[did][tid]['arms']['independent']['chains']]
    candidates={}
    for k,ids in [(3,(0,5,6)),(4,(0,2,5,6))]:
        native=[raw[s] for s in ids]
        candidates['native'+str(k)]=native
        for a in ('control','pulse'):
            seq=native.copy()
            if did in plan and tid>=plan[did]['first']:
                q=generated[did][tid-plan[did]['first']][a]['sql']
                seq[-1]=q if len(sqlparse.split(q))==1 else ''
            candidates[a+str(k)]=seq
    candidates['witness4']=candidates['control4'].copy()
    candidates['cards_on_witness4']=candidates['control4']
    if did in witness and tid>=plan[did]['first']:
        q=witness[did][tid-plan[did]['first']]['pulse']['sql']
        candidates['witness4'][-1]=q if len(sqlparse.split(q))==1 else ''
        candidates['cards_on_witness4']=candidates['pulse4']
    inputs.append((i,row,candidates))
    jobs.update((ds,s,row['gold'],row['db']) for seq in candidates.values() for s in seq)
cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
for job in jobs:
    if not job[1]:cache[job]=empty
system=score.frozen_system()
score.prepare(ds,jobs,cache)
results=score.select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':system}})
grades={}; pending=set()
def key(r,s):
    return ('train',ds,r['db'],s,r['gold'])
for i,r in enumerate(results):
    base=reference[i]['arms']['P167']
    assert (r['did'],r['tid'])==(cal[i]['did'],cal[i]['tid'])
    assert r['arms']['native3']['chosen']==base['chosen'] and r['arms']['native3']['slots']==base['slots']
    for s,f in zip(cal[i]['sqls'],cal[i]['flags']):
        if s:grades[key(r,s)]=f
    if base['chosen']:grades[key(r,base['chosen'])]=base['label']['ts']
    for a in r['arms'].values():
        pending.update(key(r,s) for s in a['slots']+[a['chosen']] if s)
grades.update({key:v['ts'] for key,v in score.label(ds,pending-grades.keys()).items()})
dialogs=defaultdict(list)
for r in results:
    for a in r['arms'].values():
        a['ts']=bool(a['chosen']) and grades[key(r,a['chosen'])]
        a['ok']=[bool(s) and grades[key(r,s)] for s in a['slots']]
    dialogs[r['did']].append(r)
def counts(a):
    return dict(qm=sum(r['arms'][a]['ts'] for r in results),im=sum(all(r['arms'][a]['ts'] for r in g) for g in dialogs.values()),
                coverage=sum(any(r['arms'][a]['ok']) for r in results))
def compare(a,b):
    diff=Counter(); flips=[]; diffs=[]
    for did,g in dialogs.items():
        ims=[all(r['arms'][k]['ts'] for r in g) for k in (a,b)]
        diff['im_win']+=ims==[True,False];diff['im_loss']+=ims==[False,True]
        net=0
        for r in g:
            x,y=(r['arms'][k] for k in (a,b))
            diff['coverage_gain']+=any(x['ok']) and not any(y['ok'])
            diff['coverage_loss']+=any(y['ok']) and not any(x['ok'])
            if x['ts']!=y['ts']:
                net+=int(x['ts'])-int(y['ts'])
                diff['qm_win' if x['ts'] else 'qm_loss']+=1
                flips.append(dict(did=did,tid=r['tid'],win=x['ts'],first=plan.get(did,{}).get('first')==r['tid']))
        diffs.append((net,int(ims[0])-int(ims[1]),len(g)))
    v=np.array(diffs)
    draw=np.random.default_rng(529).integers(len(v),size=(10000,len(v)))
    sums=v[draw].sum(axis=1)
    ci=np.percentile(100*sums[:,:2]/np.column_stack((sums[:,2],np.full(len(draw),len(v)))),[2.5,97.5],axis=0).T.tolist()
    return dict(counts=diff,flips=flips,ci_pp=ci)
report=dict(turns=len(results),dialogs=len(dialogs),triggered=len(plan),scores={a:counts(a) for a in arms},
            comparisons={a+'-'+b:compare(a,b) for a,b in [('native4','native3'),('control4','control3'),('pulse4','control4'),('pulse3','control3'),('pulse4','native3'),('control4','native4'),('witness4','control4'),('cards_on_witness4','control4'),('witness4','cards_on_witness4')]})
if symmetric:
    for a in ('witness4','cards_on_witness4'):
        report['scores'].pop(a)
    report['comparisons']={k:v for k,v in report['comparisons'].items() if 'witness' not in k}
score.write(folder/'rows.json',results)
score.write(folder/'results.json',report)
print(ds,report['scores'],flush=True)
