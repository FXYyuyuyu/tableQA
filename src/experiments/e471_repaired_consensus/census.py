from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
from contextlib import closing
import sqlite3,time,hashlib,pickle,json
H=Path(__file__).resolve().parent;E=H.parent;ROOT=H.parents[2]
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False))
@lru_cache(16000)
def signature(ds,db,sql):
    if not sql:return None
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as c:
            deadline=time.monotonic()+4
            c.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
            cur=c.execute(sql);rows=cur.fetchmany(20001)
            if len(rows)>20000:return None
            cols=tuple(x[0].lower() for x in cur.description)
            return (len(cols),tuple(sorted(tuple(map(repr,r)) for r in rows)),() if rows else cols)
    except sqlite3.Error:return None
def proposals(ds,db,sqls):
    groups=defaultdict(list)
    for k,s in enumerate(sqls):
        sig=signature(ds,db,s)
        if sig is not None:groups[sig].append(k)
    w=max(groups.values(),key=lambda g:(len(g),-g[0]),default=[])
    gate=[sqls[w[0]] if len(w)>=4 and i not in w else s for i,s in enumerate(sqls)]
    dissent=[sqls[w[0]] if w and i not in w else s for i,s in enumerate(sqls)]
    allslots=[sqls[w[0]]]*7 if w else sqls.copy()
    return w,gate,dissent,allslots
def main():
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    repaired={}
    for (ds,raw,gold,db),v in cache.items():
        if not v['error']:assert repaired.setdefault((ds,raw,db),v['value']['sql'])==v['value']['sql']
    for ds in ('sparc','cosql'):
        rows=[];stat=Counter()
        for d in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            for j,t in enumerate(d['turns'][:-1]):
                db=d['db'];a=[s['pred_sql'] for s in t['arms']['independent']['chains']]
                b=[repaired[ds,s,db] for s in a]
                raw,e,_,_=proposals(ds,db,a);fixed,c,f,force=proposals(ds,db,b)
                arms=dict(native=a,own=b,gated=c,force=force,rawgate=e,dissent=f)
                stat.update(transitions=1,changed_own=a!=b,changed_group=raw!=fixed,changed_gate=e!=c,
                    changed_donor=bool(raw and fixed and a[raw[0]]!=b[fixed[0]]),
                    corrected_gate_donor=bool(len(fixed)>=4 and len(fixed)<7 and a[fixed[0]]!=b[fixed[0]]),
                    any_votes=len(fixed)>0,gated_with_receiver=4<=len(fixed)<7)
                layer='repair' if c!=e else 'other' if any(v!=a for v in arms.values()) else 'none'
                if len(d['turns'])==2:rows.append(dict(did=d['did'],db=db,layer=layer,raw=raw,fixed=fixed,arms=arms))
        panel=[];used=set()
        for layer,limit in [('repair',6),('other',6),('none',2)]:
            pool=[x for x in rows if x['layer']==layer]
            stat['eligible_'+layer]=len(pool)
            for r in sorted(pool,key=lambda x:hashlib.sha256((ds+':e471:'+x['did']).encode()).digest()):
                if r['db'] in used:continue
                used.add(r['db']);panel.append(r)
                if sum(x['layer']==layer for x in panel)==limit:break
        write(H/f'panel_{ds}.json',panel);write(H/f'census_{ds}.json',stat)
        print(ds,stat,Counter(r['layer'] for r in panel),flush=True)
if __name__=='__main__':main()
