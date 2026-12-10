from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3,re
from forks import H,E,g,prepare,simple,prompter,infer,witness

def make(ds):
    released=g.read(g.ROOT/'data'/ds/'train.json')
    ids=[i for i,d in enumerate(released) if d['interaction']]
    skip={ids[n] for n in g.read(E/g.MIRRORS[ds])}
    cases=g.read(H/f'panel_{ds}.json') if (H/f'panel_{ds}.json').exists() else prepare(ds)
    source=defaultdict(list)
    for did,row in enumerate(released):
        if did in skip or not row['interaction']:continue
        t=row['interaction'][0];ast=simple(t)
        if ast is None or re.search(r'\b(those|these|them|their|previous|that one|what about|how about)\b',t['utterance'],re.I):continue
        conditions=t['sql']['where']
        if len(conditions)!=1:continue
        neg,op,col,val,_=conditions[0]
        if neg or op!=2 or not isinstance(val,(str,int,float)):continue
        literal=str(val).strip('"\'').lower()
        if literal.endswith('.0') and isinstance(val,float):literal=literal[:-2]
        if not re.search(r'(?<!\w)'+re.escape(literal)+r'(?!\w)',t['utterance'].lower()):continue
        source[row['database_id'],col[1][1]].append((did,t,ast,val))
    out=[];seen=set()
    for r in cases:
        if r['target']!='KEEP' or r['section']=='controlled':continue
        a=released[r['did']]['interaction'][0]
        condition=a['sql']['where'][0];db=r['db'];q=r['qs'][-1];terms=set(q.lower().split())
        options=sorted(source[db,condition[2][1][1]],key=lambda x:(-len(terms & set(x[1]['utterance'].lower().split())),g.digest([r['did'],x[0]])))
        path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            for did,t,ast,val in options:
                if did==r['did'] or did in seen or str(val).strip('"\'').casefold()==str(condition[3]).strip('"\'').casefold() or t['utterance'].casefold()==q.casefold():continue
                try:
                    if not witness(con,ast):continue
                except sqlite3.Error:continue
                pair=len(out)//2;out.append(dict(r,pair=pair,section='recombined'))
                out.append(dict(r,qs=[r['qs'][0],t['utterance']],gold=t['query'],target='RESET',pair=pair,second_source=did,section='recombined'))
                seen.add(did);break
    return out
if __name__=='__main__':
    for ds in ('sparc','cosql'):
        panel=make(ds);p=prompter(ds);ddls={db:p._pm.get_db_prompt(p._args,db) for db in {r['db'] for r in panel}}
        def run(r):return dict(r,arms={a:infer(ds,r['db'],r['qs'],ddls[r['db']],a,r['did'],H) for a in ('scope','direct')})
        with ThreadPoolExecutor(16) as ex:rows=list(ex.map(run,panel))
        g.write(H/f'recombined_{ds}.json',rows)
