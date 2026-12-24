"""Frozen single-prompt trajectories. Vote before scoring, same submission checks as e555."""
import json,pickle,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e475_five_row_ablation'))
from replay_ablation import read,write,ROOT,normalize,text_vote,pools,apply_exclusion,official_evaluator
def score(t):
    ds,s,g,db=t
    return official_evaluator()('dev',ds,db,s,g)['ts']
def run(ds,cache):
    a=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]
    assert [(s['seed'], s['temperature'], s['top_p'], s['top_k'], s['sync']) for s in a['sampling_sidecars'][:6]]==[(1000+i,.6,.95,20,False) for i in range(6)]
    rows=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    original=read(E/'e555_ablation'/f'paired_{ds}.json')
    samples=pools(rows,[r['run'] for r in a['runs'][7:13]])
    assert len(rows)==len(original)==len(samples)==dict(sparc=1203,cosql=1007)[ds]
    todo={};records=[]
    for r,b,s in zip(rows,original,samples):
        d,t,db,q=(r[k] for k in ('did','tid','db','q'))
        assert (d,t,db)==(b['did'],b['tid'],b['db'])
        g=' '.join(r['gold'].strip('\t ;').split())
        def key(v):
            u=(ds,v or 'SELECT *',g,db)
            if u not in cache:todo[u]=None
            return u
        if not t:states={}
        raw=[c['raw'] for c in r['cands'][:6]]
        record=dict(did=d,tid=t,db=db,sc=[key(v) for v in s],private=[key(v) for v in raw],vote={})
        for k in range(1,8):
            arm=f'sc{k}' if k<7 else 'diverse'
            sql=normalize(text_vote(s[:k] if k<7 else raw),q,db)
            if q.strip()=='* I have left the chat *':sql='SELECT *'
            sql,states[arm],_=apply_exclusion(q,sql,ROOT/'data'/ds/'database'/db/(db+'.sqlite'),states.get(arm))
            if k in (1,7):assert b['arms']['base' if k==1 else 'raw6']['sql']==sql
            record['vote'][arm]=key(sql)
        records.append(record)
    print(ds,'new TS queries',len(todo),flush=True)
    with ProcessPoolExecutor(4) as p:cache.update(zip(todo,p.map(score,todo)))
    for r,b in zip(records,original):
        r['sql']={k:v[1] for k,v in r['vote'].items()}
        r['vote']={k:cache[v] for k,v in r['vote'].items()}
        for pool in ('sc','private'):r[pool]=[cache[v] for v in r[pool]]
        assert [r['vote'][k] for k in ('sc1','diverse')]==[b['arms'][k]['final']['ts'] for k in ('base','raw6')]
    write(H/f'sampling_{ds}.json',records)
    print(ds,{k:sum(r['vote'][k] for r in records) for k in records[0]['vote']})
if __name__=='__main__':
    cache={}
    for folder in ('e393_repair_contribution','e396_dev_history/sampling'):
        cache.update({k[1]:v['value']['ts'] for k,v in pickle.loads((E/folder/'work_cache.pkl').read_bytes()).items() if k[0]=='label' and not v['error']})
    for ds in ('sparc','cosql'):run(ds,cache)
