from collections import Counter
import json,sqlite3,statistics
from pathlib import Path
from build513 import HERE,DOMAINS
ROOT=HERE.parents[2]
docs=json.loads((HERE/'dialogues.json').read_text())
assert len(docs)==80 and len({d['family'] for d in docs})==20
empties=Counter(); constant=[]
for d in DOMAINS:
    db,p,n,k,c,s,v,region,*_=d
    for j,area in enumerate(['East','West','North','South']):
        matched=[r for r in docs if r['family']==f'{db}-{j}']
        targets=set()
        for w in range(4):
            with sqlite3.connect(HERE/'worlds'/f'{db}-{w}.sqlite') as con:
                parents=con.execute(f'SELECT {k},name,{region} FROM {p}').fetchall();children=con.execute(f'SELECT {k},year,{v} FROM {c}').fetchall()
                year=[2021,2022,2023,2021][j]
                cohort={}
                for pk,name,loc in parents:
                    vals=[x for t,y,x in children if t==pk and y==year]
                    if loc==area and (len(vals)>=2 if j%2==0 else all(x<=8 for x in vals)):
                        cohort[pk]=name
                assert cohort
                gold=[];missing=0
                for pk,name in cohort.items():
                    vals=[x for t,y,x in children if t==pk and y==2024]
                    if j==0:gold.append((name,sum(vals)))
                    if j==1 and vals:gold.append((name,))
                    if j==2:missing+=not vals
                    if j==3:gold.append((pk,len(vals)))
                if j==2:gold=[(missing,)]
                key=tuple(sorted(gold));targets.add(key);empties[db]+=not gold
                for r in matched:
                    for turn in r['turns']:con.execute(turn['gold']).fetchall()
                    assert sorted(con.execute(r['turns'][-1]['gold']).fetchall())==list(key)
                    assert {x[0] for x in con.execute(r['turns'][r['anchor']]['gold'])}==set(cohort)
        if len(targets)==1:constant.append(f'{db}-{j}')
natural={};slices={}
for ds in ('sparc','cosql'):
    for split in ('train','dev'):
        data=json.loads((ROOT/'data'/ds/f'{split}.json').read_text());lengths=[len(r['interaction']) for r in data]
        natural[f'{ds}_{split}']=dict(n=len(data),mean=statistics.mean(lengths),median=statistics.median(lengths),max=max(lengths),ge7=sum(n>=7 for n in lengths))
    rows=sum((json.loads(next(HERE.parent.glob(f'e{e}*/paired_{ds}.json')).read_text()) for e in (511,512)),[])
    assert len({(r['did'],r['tid']) for r in rows})==len(rows)
    slices[ds]={}
    for label,group in [('2',[r for r in rows if r['tid']==1]),('3–4',[r for r in rows if 2<=r['tid']<=3]),('5+',[r for r in rows if r['tid']>=4])]:
        v=[(r['labels']['reverse']['ts'],r['labels']['control']['ts']) for r in group]
        slices[ds][label]=[len(v),sum(a and not b for a,b in v),sum(b and not a for a,b in v)]
(HERE/'audit.json').write_text(json.dumps(dict(natural=natural,slices=slices,constant_world_targets=constant,empty_targets=empties),indent=2))
print(natural,slices,constant)
