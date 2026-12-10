"""Use only the extra generator's projected fields to resolve an existing pair."""
import sys
from collections import Counter
from audit import BASE,HERE,base_slots,comp,json,read,sources,summarize
from correspondence import equivalent


def replay(ds,split):
    _,base,pool,_=sources(ds,split)
    features=read(BASE/f'features_{split}_{ds}.json')
    cases={e['i']:e for e in read(HERE/f'audit_{split}_{ds}.json')['cases']}
    generated=read(HERE/f'generation_{split}_{ds}_all.json')['rows']
    arms=('control','witness','agree')
    records=[];events=[];opportunities=Counter()
    for i,(r,slot) in enumerate(zip(features,base_slots(ds,split,features))):
        y=bool(r['base'] if slot is None else r['flags'][slot])
        row=dict(did=r['did'],tid=r['tid'],db=r['db'],base=y,**dict.fromkeys(arms,y))
        records.append(row)
        if str(i) not in generated:continue
        e=cases[i];new=generated[str(i)]
        assert bool(new['base'])==y and e['incumbent']==(base[i]['sql'] if slot is None else pool[i]['sqls'][slot])
        sqls=pool[i]['sqls'];db=r['db'];own=comp(ds,db,e['incumbent'])[0]
        nominees={}
        for name in arms[:2]:
            evidence=comp(ds,db,new[name]['sql'])
            if evidence is None or evidence[0]==own:continue
            compatible=[w['k'] for w in e['witnesses'] if comp(ds,db,sqls[w['k']])[0]==evidence[0]]
            choice=equivalent(ds,db,compatible,sqls)
            if choice is not None:
                nominees[name]=choice
        if 'control' in nominees and nominees['control']==nominees.get('witness'):
            nominees['agree']=nominees['control']
        for name,k in nominees.items():
            row[name]=bool(r['flags'][k]);opportunities[name]+=1
        if nominees:
            events.append(dict(i=i,db=db,did=r['did'],tid=r['tid'],question=e['question'],picks=nominees,scores=row))
    paired=summarize(records)
    side=summarize([dict(did=r['did'],tid=r['tid'],db=r['db'],base=r['control'],witness=r['witness']) for r in records])
    out=dict(switched=opportunities,vs_e498=paired,matched=side,events=events)
    (HERE/f'vote_{split}_{ds}.json').write_text(json.dumps(out,indent=1))
    print(ds,split,paired,side)

if __name__=='__main__':
    replay(*sys.argv[1:])
