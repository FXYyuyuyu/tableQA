#!/usr/bin/env python3
"""One preregistered consensus execution policy; no candidate/label rewriting."""
import json
import os
import resource
import signal
import sqlite3
import sys
import time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')


def init_worker():
    vms=int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmSize:')))*1024
    resource.setrlimit(resource.RLIMIT_AS,(vms+512*1024**2,vms+512*1024**2))


def execute(job):
    sql,db=job
    con=None
    def expired(*_):raise TimeoutError('60-second hard timeout')
    signal.signal(signal.SIGALRM,expired);signal.alarm(60)
    try:
        con=sqlite3.connect(f'file:{ROOT}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
        con.text_factory=lambda b:b.decode(errors='ignore')
        start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>5),10000)
        cur=con.execute(sql);cols=[x[0] for x in cur.description]
        rows=[tuple('' if v is None else str(v) for v in row) for row in cur.fetchmany(20000)]
        return job,dict(sig=(tuple(sorted(rows)),len(cols)) if rows else ((),tuple(c.lower() for c in cols)),
                        cols=tuple(c.lower() for c in cols),n=len(rows),ncol=len(cols),error=None)
    except Exception as exc:return job,dict(error=str(exc))
    finally:
        if con:con.close()
        signal.alarm(0)


def freeze(ds):
    sys.argv=['x',ds,'train'];ns={'__name__':'frozen_selector'}
    src=(ROOT/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
    exec(compile(src,'frozen_div_eval','exec'),ns)
    return ns


def main():
    status={'state':'preparing'}
    def save(): (HERE/'status.json').write_text(json.dumps(status,indent=2))
    save()
    ns_by_ds={ds:freeze(ds) for ds in ('sparc','cosql')}
    from eval.exec_eval import postprocess,remove_distinct
    @lru_cache(None)
    def normalized(sql):
        return remove_distinct(postprocess(sql)) if sql else sql
    selector=ns_by_ds['sparc']['S'];old_exq=selector.exq
    jobs={(normalized(c['sql']),t['db']) for ns in ns_by_ds.values() for t in ns['BASE'] for c in t['cands']
          if c['sql'] and old_exq(c['sql'],t['db']) is not None and normalized(c['sql'])!=c['sql']}
    results={}
    status.update(state='executing',jobs=len(jobs));save()
    with ProcessPoolExecutor(8,initializer=init_worker) as pool:
        for n,(j,r) in enumerate(pool.map(execute,sorted(jobs),chunksize=1),1):
            results[j]=r
            if n%100==0:status['completed']=n;save()
    bad=[dict(sql=j[0],db=j[1],error=r['error']) for j,r in results.items() if r['error']]
    if bad:
        (HERE/'errors.json').write_text(json.dumps(bad,ensure_ascii=False,indent=2))
        status.update(state='failed',errors=len(bad));save();raise RuntimeError('new execution errors; refusing to score')
    def aligned(sql,db):
        # Existing execution rejection is unchanged; this is a consensus policy,
        # not a mechanism for reviving already-invalid candidates.
        old=old_exq(sql,db)
        if old is None:return None
        q=normalized(sql)
        if q==sql:return old
        r=results[(q,db)]
        return {k:r[k] for k in ('sig','cols','n','ncol')}
    report=dict(metric='frozen train selector, original+existing synthetic labels',datasets={})
    cases=[]
    for ds,ns in ns_by_ds.items():
        base=ns['BASE'];selector.exq=old_exq
        before,bq,bi,_=ns['score'](selector.set_ctx(base))
        oldsig=[[old_exq(c['sql'],t['db']) for c in t['cands']] for t in base]
        selector.exq=aligned
        after,aq,ai,_=ns['score'](selector.set_ctx(base))
        def dialogs(flags):
            d=defaultdict(list)
            for t,f in zip(base,flags):d[t['did']].append(bool(f))
            return {k:all(v) for k,v in d.items()}
        bd=dialogs([w['ok'] for w in before]);ad=dialogs([w['ok'] for w in after])
        count=Counter();bydb=defaultdict(lambda:Counter(wins=0,losses=0,dialogue_wins=0,dialogue_losses=0))
        for i,(t,b,a) in enumerate(zip(base,before,after)):
            for k,c in enumerate(t['cands']):
                if normalized(c['sql'])!=c['sql']:
                    count['candidate_forms_changed']+=1
                    count['candidate_signatures_changed']+=(oldsig[i][k] or {}).get('sig')!=(aligned(c['sql'],t['db']) or {}).get('sig')
            count['selected_sql_changed']+=a['sql']!=b['sql']
            count['turn_wins']+=a['ok'] and not b['ok'];count['turn_losses']+=b['ok'] and not a['ok']
            bydb[t['db']]['wins']+=a['ok'] and not b['ok'];bydb[t['db']]['losses']+=b['ok'] and not a['ok']
            if a['sql']!=b['sql']:cases.append(dict(dataset=ds,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],before=b['sql'],after=a['sql'],before_ok=b['ok'],after_ok=a['ok']))
        db_by_did={t['did']:t['db'] for t in base}
        for d in bd:
            bydb[db_by_did[d]]['dialogue_wins']+=ad[d] and not bd[d];bydb[db_by_did[d]]['dialogue_losses']+=bd[d] and not ad[d]
        item=dict(baseline=dict(qm=bq,im=bi),aligned=dict(qm=aq,im=ai),delta_qm=aq-bq,delta_im=ai-bi,counts=count,
                  dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd),by_database=dict(bydb))
        report['datasets'][ds]=item
        print('RESULT',ds,item['delta_qm'],item['delta_im'],dict(count),'dialogues',item['dialogue_wins'],item['dialogue_losses'],flush=True)
    selector.exq=old_exq
    report['train_gate']=all(x['delta_qm']>=-1e-8 and x['delta_im']>=-1e-8 for x in report['datasets'].values()) and any(x['delta_im']>1e-8 for x in report['datasets'].values())
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cases))
    status.update(state='complete',completed=len(jobs),train_gate=report['train_gate']);save()
    print('GATE',report['train_gate'],flush=True)


if __name__=='__main__':main()
