import json,concurrent.futures
from collections import Counter
from pathlib import Path
import httpx
from run513 import HERE,MODES,execute,grade,select,query

def run():
    docs=json.loads((HERE/'dialogues.json').read_text())
    base={(r['family'],r['condition'],r['turn']-1):r for r in json.loads((HERE/'predictions.json').read_text()) if r['arm']=='base'}
    assert len(base)==sum(len(d['turns']) for d in docs)
    def one(d):
        family,c,db=d['family'],d['condition'],d['db'];ts=d['turns'];pos=d['anchor']
        at=lambda t:base[family,c,t]
        p=at(pos)['sqls'];g=[execute(db,0,s) for s in p];counts=Counter(x for x in g if x is not None)
        groups=sorted(counts,key=lambda x:(-counts[x],g.index(x)))
        rivals=[v for v in groups[1:] if v[1]]
        active=bool(rivals and groups[0][1] and counts[groups[0]]>=2 and counts[groups[0]]>counts[groups[1]])
        out=dict(family=family,condition=c,active=active)
        if active:
            h=[k for k,x in enumerate(g) if x==groups[0]][1];l=g.index(rivals[0]);out.update(recipient=h,donor=l)
            hist=[at(t)['sqls'][h] for t in range(pos)]+[p[l]]
        trajectory=[]
        for t in range(len(ts)):
            s=at(t)['sqls'].copy()
            if active and t>pos:
                ctx=dict(schema=d['ddl'],history=[dict(user=ts[j]['q'],your_query=sql) for j,sql in enumerate(hist)],current_user=ts[t]['q'])
                body=dict(model='Qwen3-8B',messages=[dict(role='system',content=MODES[h]+' Answer the current request in SQLite. Previous queries are provisional. Return one complete fenced sql query.'),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
                s[h]=query(body,8017+h%2,HERE/'cache',client)[1]['sql'];hist.append(s[h])
            k=select(db,s);flags=[grade(db,sql,ts[t]['gold']) for sql in s]
            trajectory.append(dict(y=k is not None and flags[k],chosen=k,flags=flags,sql=s[h] if active else None))
        out['trajectory']=trajectory
        return out
    with httpx.Client(trust_env=False,timeout=150) as client,concurrent.futures.ThreadPoolExecutor(16) as ex:out=list(ex.map(one,docs))
    (HERE/'swap.json').write_text(json.dumps(out))
if __name__=='__main__':run()
