"""Four-instance scoring, test-only oracle anchor and matched seven-slot replays."""
import json,math,re,sqlite3
from collections import Counter,defaultdict
import run515 as e
from views513 import bind
from feedback514 import solve

def validate_new(d,r,domain,folder):
    _,parent,_,key,child,_,val,*_=domain
    j=int(r['family'][-1])
    for world in range(4):
        db=r['db'];gold_anchor=d['turns'][e.chk.anchor_position(d)]['gold']
        ids={x[0] for x in e.run.execute(db,world,gold_anchor)[1]}
        with sqlite3.connect((folder/'worlds'/f'{db}-{world}.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as conn:
            members={i:name for i,name in conn.execute(f'SELECT {key},name FROM {parent}') if i in ids}
            events=defaultdict(list)
            for i,value in conn.execute(f'SELECT {key},{val} FROM {child} WHERE year=2023'):
                events[i].append(value)
        if r['tier']=='new_combo':
            expected=[[(i,) for i in members if not events[i]],[(n,len(events[i])) for i,n in members.items()],
                      [(sum(bool(events[i]) for i in members),)],[(i,sum(events[i])) for i in members if events[i]]][j]
        else:
            expected=[[(i,) for i in members if len(events[i])>=3],[(i,) for i in sorted(members,key=lambda i:(-len(events[i]),i))[:1]],
                      [(sum(len(events[i])==2 for i in members),)],[(i,) for i in sorted(members,key=lambda i:(sum(events[i]),i))[:2]]][j]
        assert sorted(expected,key=repr)==list(e.run.execute(db,world,r['gold'])[1]),(r['family'],r['tier'],world)

def main():
    allout=[]
    for label,folder,domains in e.COHORTS:
        e.run.HERE=folder;e.run.execute.cache_clear()
        ds={x[0]:x for x in domains}
        docs={d['family']:d for d in e.chk.read(folder/'dialogues.json') if d['condition']=='far'}
        cons=e.chk.read(e.HERE/f'schema_{label}.json')
        groups=defaultdict(list);output=[]
        for r in e.chk.read(e.HERE/f'{label}.json'):
            f=r['family'];db=r['db'];tier=r['tier'];d=docs[f];domain=ds[db]
            if tier!='previous':validate_new(d,r,domain,folder)
            anchor_gold=d['turns'][e.chk.anchor_position(d)]['gold']
            table=re.search(r'Back to the ([^:]+):',r['question'],re.I)[1].replace(' ','_')
            assert all(e.run.execute(db,t,r['gold']) is not None for t in range(4))
            v=r['variants'];v['schema']=cons[f+'|'+tier]
            orig=[v['bare'][str(k)]['sql'] for k in range(7)]
            for arm in [*e.ARMS,'schema','all_operator','all_schema']:
                mode=arm.removeprefix('all_')
                slots=[v[mode][str(k)] if k==0 or arm.startswith('all_') else v['bare'][str(k)] for k in range(7)]
                sql=[z['sql'] for z in slots];body=[z['body'] for z in slots]
                flags=[e.run.grade(db,s,r['gold']) for s in sql]
                w=e.run.select(db,sql)
                y=w is not None and flags[w];groupsigs=[e.run.execute(db,0,s) for s in sql]
                h=-sum((n/7)*math.log(n/7) for n in Counter(groupsigs).values())
                wrong=Counter(g for g,ok in zip(groupsigs,flags) if not ok and g is not None)
                a=dict(panel=label,family=f,tier=tier,arm=arm,slot=flags[0],y=y,cov=any(flags),im=y and r['prefix_correct'],
                       oracle_op=e.run.grade(db,bind(body[0],table,domain[3],anchor_gold),r['gold']),
                       modes=[z.get('mode') for z in slots],entropy=h,same_wrong=sum(n*(n-1)//2 for n in wrong.values()),
                       unique_lost=len(set(orig)-set(sql)),winslots=sum(flags),tokens=slots[0].get('tokens'))
                output.append(a)
                if tier=='previous' and arm in ('bare','values','stage','operator','schema','all_schema'):
                    groups[arm].append(dict(family=f,condition='far',body=body,private=dict(y=y,flags=flags,sqls=sql,chosen=w)))
        for arm,views in groups.items():
            checked={z['family']:z for z in solve(views,folder,domains,allow_feedback=False)}
            for rec in output:
                if rec['tier']!='previous' or rec['arm']!=arm:continue
                z=checked[rec['family']]
                rec.update(checked=z['checked'],cross=z['cross']['y'],cross_cov=z['cross']['cov'],accepted=z['cross']['accepted'])
        if label=='original':assert sum(x['cross'] for x in output if x['arm']=='bare')==16
        allout.extend(output)
    (e.HERE/'paired_scores.json').write_text(json.dumps(allout,indent=1))
if __name__=='__main__':main()
