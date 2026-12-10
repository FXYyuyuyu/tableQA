"""Replay exact duplicate protection and observable scalar-count contracts on natural tasks."""
import itertools,json,re,sqlite3,sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e507_*'))))
from experiment507 import BASE,base_slots,read,sig,sources,winner,summarize
from build import dbpath

def contract(q):
    q=q.split('|')[-1].lower().strip(' ?.')
    return bool(re.match(r'^(?:how many\b|(?:what is|what.s|give me|show me) the (?:number|count) of\b)',q) and not re.search(r'\b(each|per|grouped|by|breakdown|respectively|along with|and (?:what|how|the|their)|average|on average)\b|[?;]',q))

@lru_cache(None)
def empty(ds,db):
    con=sqlite3.connect(':memory:')
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as src:
        for row in src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            con.execute(row[0])
    con.execute('pragma query_only=on')
    return con

@lru_cache(8192)
def passes(ds,db,sql):
    if not sql or not re.match(r'^\s*(select|with)\b',sql,re.I):return False
    try:
        return empty(ds,db).execute(sql).fetchmany(2)==[(0,)] and sig(ds,db,sql) is not None
    except sqlite3.Error:return False

def assess(ds,split):
    _,base,pool,meta=sources(ds,split);fs=read(BASE/f'features_{split}_{ds}.json')
    rows=[];details=[];count=Counter()
    for i,(f,k) in enumerate(zip(fs,base_slots(ds,split,fs))):
        sqls=pool[i]['sqls'];bs=base[i]['sql'] if k is None else sqls[k];by=bool(f['base'] if k is None else f['flags'][k])
        y=by;db=f['db']
        if f['tid'] and contract(meta[i]['q']):
            count['trigger']+=1
            opts=[j for j,s in enumerate(sqls) if passes(ds,db,s)]
            if opts and not passes(ds,db,bs):
                count['changed']+=1
                j=opts[winner([sig(ds,db,sqls[j]) for j in opts])]
                y=bool(f['flags'][j])
                details.append(dict(i=i,db=db,did=f['did'],tid=f['tid'],q=meta[i]['q'],old=bs,new=sqls[j],was=by,y=y))
            if not passes(ds,db,meta[i]['gold']):count['gold_fails']+=1
        rows.append(dict(did=f['did'],db=db,tid=f['tid'],base=by,checked=y))
    return dict(counts=count,scores=summarize(rows),changes=details)

def paired(ds):
    rows=[];detail=[];counts={a:Counter() for a in ('replace','unique','append')};eligible=0
    for e in ('511','512'):
        folder=next(HERE.parent.glob('e'+e+'_*'));plan={r['did']:r['pair'][0] for r in read(folder/f'plan_{ds}.json')}
        for r in read(folder/f'paired_{ds}.json'):
            ss=r['arms']['control']['slots'];flags=r['coverage']['control']
            db=r['db'];h=plan[r['did']];alt=r['arms']['reverse']['slots'][h];ay=r['coverage']['reverse'][h]
            groups=[sig(ds,db,s) for s in ss];k=winner(groups)
            base=bool(k is not None and flags[k])
            row=dict(db=db,did=r['did'],tid=r['tid'],base=base)
            if r['tid'] and alt!=ss[h] and ss.count(ss[h])>=2:eligible+=1
            for a,n in counts.items():
                pool=ss.copy();ys=list(flags);v=list(range(7))
                if r['tid'] and alt!=ss[h] and (a!='unique' or ss.count(ss[h])>=2):
                    n['changed_slot']+=1;n['receiver_win']+=ay and not flags[h];n['receiver_loss']+=flags[h] and not ay
                    if a=='append':
                        pool.append(alt);ys.append(ay);v[h]=7
                    else:pool[h]=alt;ys[h]=ay
                n['coverage_win']+=any(ys) and not any(flags);n['coverage_loss']+=any(flags) and not any(ys)
                n['lost_sql_turns']+=bool(set(ss)-set(pool))
                n['lost_active_sql_turns']+=bool(set(ss)-{pool[j] for j in v})
                n['active_cov_loss']+=any(flags) and not any(ys[j] for j in v)
                if a in ('unique','append'):assert set(ss)<=set(pool)
                w=winner([sig(ds,db,pool[j]) for j in v]);row[a]=bool(w is not None and ys[v[w]])
                if a=='unique' and w is not None and row[a]!=base:detail.append(dict(did=r['did'],tid=r['tid'],base=base,y=row[a],db=db))
            rows.append(row)
    assert len(rows)==len({(r['did'],r['tid']) for r in rows})
    return dict(counts=counts,outcome=summarize(rows),duplicates=eligible,events=detail)
if __name__=='__main__':
    ds=sys.argv[1];out={sp:assess(ds,sp) for sp in ('train','dev')};out['paired']=paired(ds)
    (HERE/f'natural_{ds}.json').write_text(json.dumps(out,indent=1))
