"""PRESS-SQL Qwen3-8B cumulative ablation on the two development splits."""
import sys
from pathlib import Path
from collections import defaultdict
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e475_five_row_ablation'))
from replay_ablation import (read,write,normalize,text_vote,pools,apply_exclusion,
                             official_evaluator,summarize,ROOT)
arms=('base','raw6','repair6','select6','press')
def replay(ds):
    audit=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]
    inputs=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    old=read(E/'e475_five_row_ablation'/f'paired_{ds}.json')
    final=read(E/'e548b_public_context/eval3'/f'paired_dev_{ds}.json')
    changes={(c['did'],c['tid'],c['slot']):c for c in read(E/'e393_repair_contribution'/f'candidate_changes_{ds}.json')}
    names=[v['run'] for v in audit['runs']]
    pool=pools(inputs,names[:8])
    assert len(old)==len(inputs)==len(final)==dict(sparc=1203,cosql=1007)[ds]
    records=[]
    for r,c,orig,end in zip(inputs,pool,old,final):
        did,tid,db,q=(r[k] for k in ('did','tid','db','q'))
        assert all((did,tid,db)==(x['did'],x['tid'],x['db']) for x in (orig,end))
        if tid==0:states={}
        raw=c[:7]
        fixed=raw.copy()
        for j in range(7):
            x=changes.get((did,tid,j))
            if x:
                assert raw[j]==x['before']
                fixed[j]=x['after']
        assert raw[:6]==[v['raw'] for v in r['cands'][:6]]
        submitted={}
        for name,candidates in [('base',c[7:]),('raw6',raw[:6]),('repair6',fixed[:6]),('raw_text',raw),('fixed_text',fixed)]:
            s=normalize(text_vote(candidates),q,db)
            if q.strip()=='* I have left the chat *':s='SELECT *'
            sql,states[name],_=apply_exclusion(q,s,ROOT/'data'/ds/'database'/db/(db+'.sqlite'),states.get(name))
            if name in ('base','raw_text','fixed_text'):
                assert sql==orig['arms']['p1_once' if name=='base' else name]['sql']
            submitted[name]={'sql':sql}
        for name,src in [('select6','six'),('press','witness')]:
            submitted[name]={'sql':end['sql'][src]}
        records.append(dict(did=did,tid=tid,db=db,arms={k:submitted[k] for k in arms}))
    scored=0
    for r,rec,orig,end in zip(inputs,records,old,final):
        known={v['sql']:v['final'] for v in orig['arms'].values()}
        known.update({sql:end['labels'][k] for k,sql in end['sql'].items()})
        for v in rec['arms'].values():
            sql=v['sql']
            if sql not in known:
                known[sql]=official_evaluator()('dev',ds,r['db'],sql,r['gold'])
                scored+=1
            v['final']=known[sql]
    write(H/f'paired_{ds}.json',records)
    result={}
    for arm in arms:
        d=defaultdict(list)
        for r in records:d[r['did']].append(r['arms'][arm]['final']['ts'])
        assert len(d)==dict(sparc=422,cosql=293)[ds]
        result[arm]=dict(scores=summarize(records,arm),qm=sum(map(sum,d.values())),im=sum(map(all,d.values())))
    print(ds,scored,result,flush=True)
    return result
if __name__=='__main__':
    write(H/'results.json',{ds:replay(ds) for ds in ('sparc','cosql')})
