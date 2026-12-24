"""Plain execution vote on unrepaired SQL. Empty results use output column names."""
from sampling import *
import sqlite3
from functools import lru_cache
from collections import defaultdict
@lru_cache(maxsize=128)
def signature(dataset,db,s):
    if not s:return None
    from contextlib import closing
    p=ROOT/'data'/dataset/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as conn:
        conn.text_factory=lambda b:b.decode(errors='ignore')
        try:
            q=conn.execute(s)
            if not q.description:return None
            columns=tuple(v[0].lower() for v in q.description)
            rows=tuple(sorted(tuple('' if v is None else str(v) for v in r) for r in q.fetchmany(20000)))
            return rows,len(columns) if rows else columns
        except sqlite3.Error:return None
def run(ds):
    rows=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    cfg=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs']
    samples=pools(rows,[r['run'] for r in cfg[7:13]])
    output=[];todo={}
    for r,sc in zip(rows,samples):
        d,t,db,q=(r[k] for k in ('did','tid','db','q'))
        if not t:states={}
        rec=dict(did=d,tid=t,db=db)
        for name,seq in [('sc_exec',sc),('diverse_exec',[c['raw'] for c in r['cands'][:6]])]:
            counts=defaultdict(list)
            for s in seq:
                k=signature(ds,db,s)
                if k is not None:counts[k].append(s)
            sql=max(counts.values(),key=len,default=[seq[0] or 'SELECT *'])[0]
            sql=normalize(sql,q,db) if q.strip()!='* I have left the chat *' else 'SELECT *'
            sql,states[name],_=apply_exclusion(q,sql,ROOT/'data'/ds/'database'/db/(db+'.sqlite'),states.get(name))
            k=(ds,sql,' '.join(r['gold'].strip('\t ;').split()),db)
            rec[name]=k;todo[k]=None
        output.append(rec)
    with ProcessPoolExecutor(4) as p:todo.update(zip(list(todo),p.map(score,list(todo))))
    for r in output:
        for k in ('sc_exec','diverse_exec'):
            r[k]={'sql':r[k][1],'ts':todo[r[k]]}
    write(H/f'exec_{ds}.json',output)
    print(ds,len(output))
for ds in ['sparc','cosql']:run(ds)
