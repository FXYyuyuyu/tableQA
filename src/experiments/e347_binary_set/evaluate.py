#!/usr/bin/env python3
import copy
import importlib.util
import json
import os
import pickle
import signal
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'src/experiments/e345_dev_fullstack')]
import run as bounded


def worker(job):
    kind,arg=job
    if kind=='execute':return bounded.pool_job(job)
    import tsjudge as tj
    ds,sql,gold,db=arg
    def expire(*_):raise TimeoutError('train label hard timeout')
    signal.signal(signal.SIGALRM,expire);signal.alarm(60)
    try:
        tj.SUITE=str(ROOT/'src/experiments/e278_train_testsuite/suite_train')
        normal=bool(tj.judge((sql,gold,db))[1][1]);ext=normal
        if ds=='cosql' and normal and (ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/db).exists():
            tj.SUITE=str(ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1')
            ext=bool(tj.judge((sql,gold,db))[1][1])
        return job,dict(value=dict(normal=normal,extended=ext),error=None)
    except Exception as exc:return job,dict(value=None,error=str(exc))
    finally:signal.alarm(0)


def main():
    state=dict(state='preparing')
    def save():(HERE/'status.json').write_text(json.dumps(state,indent=2))
    save()
    nses={}
    for ds in ['sparc','cosql']:
        sys.argv=['x',ds,'train'];ns={'__name__':'frozen_selector'}
        src=(ROOT/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
        exec(compile(src,'frozen_div_eval','exec'),ns);nses[ds]=ns
    S=nses['sparc']['S'];old_exq=S.exq
    from eval.exec_eval import remove_distinct,postprocess
    @lru_cache(None)
    def normalize(s):return remove_distinct(postprocess(s)) if s else s
    cases=list(map(json.loads,(HERE/'cases.jsonl').read_text().splitlines()))
    changes=defaultdict(dict);jobs=set()
    for c in cases:
        t=nses[c['dataset']]['BASE'][c['index']]
        if (t['did'],t['tid'],t['db'],t['q'],t['cands'][c['slot']]['sql'])!=(c['did'],c['tid'],c['db'],c['q'],c['sql']):raise RuntimeError('case identity mismatch')
        changes[c['dataset']][(c['index'],c['slot'])]=c
        jobs.add(('train_label',(c['dataset'],c['proposal'],c['gold'],c['db'])))
        jobs.add(('execute',(c['proposal'],c['db'])))
        jobs.add(('execute',(normalize(c['proposal']),c['db'])))
    for ds,ns in nses.items():
        for t in ns['BASE']:
            for c in t['cands']:
                if c['sql'] and old_exq(c['sql'],t['db']) is not None and normalize(c['sql'])!=c['sql']:
                    jobs.add(('execute',(normalize(c['sql']),t['db'])))
    path=HERE/'work_cache.pkl';cache=pickle.loads(path.read_bytes()) if path.exists() else {}
    todo=sorted(jobs-cache.keys(),key=repr);state.update(state='labeling',jobs=len(todo));save()
    with ProcessPoolExecutor(8,initializer=bounded.init_worker) as pool:
        for i,(j,res) in enumerate(pool.map(worker,todo,chunksize=1),1):
            cache[j]=res
            if i%100==0:state['done']=i;save()
    path.write_bytes(pickle.dumps(cache))
    if any(v['error'] for v in cache.values()):raise RuntimeError('uncertain execution/label; do not score')
    for c in cases:S._E[(c['db'],c['proposal'])]=cache[('execute',(c['proposal'],c['db']))]['value']
    def aligned(sql,db):
        old=old_exq(sql,db)
        if old is None:return None
        new=normalize(sql)
        return old if new==sql else cache[('execute',(new,db))]['value']
    ext_labels=json.loads((ROOT/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    report=dict(datasets={});events=[]
    for ds,ns in nses.items():
        base=ns['BASE'];result={}
        for ext in ([False,True] if ds=='cosql' else [False]):
            def old_ok(t,c):
                if not ext or not c['ok'] or not (ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():return bool(c['ok'])
                v=ext_labels['\x1f'.join((c['sql'],t['gold'],t['db']))]
                if v['error']:raise RuntimeError('uncertain supplemental original label')
                return v['ok']
            tables={}
            for action in ['baseline','filter','repair']:
                table=copy.deepcopy(base);fallback=0
                for i,t in enumerate(table):
                    active={k for k,c in enumerate(t['cands']) if old_exq(c['sql'],t['db']) is not None}
                    flagged={k for k in range(7) if (i,k) in changes[ds]}
                    keep_all=bool(flagged) and active<=flagged
                    fallback+=keep_all
                    for k,c in enumerate(t['cands']):
                        c['ok']=old_ok(t,c)
                        change=changes[ds].get((i,k))
                        if not change or action=='baseline':continue
                        if action=='filter':
                            if keep_all:continue
                            c['sql']='';c['ok']=False
                        else:
                            c['sql']=change['proposal'];c['raw']=change['proposal']
                            c['ok']=cache[('train_label',(ds,change['proposal'],change['gold'],change['db']))]['value']['extended' if ext else 'normal']
                S.set_ctx(table)
                tables[action]=(table,fallback)
            scores={}
            for policy in ['raw','signature']:
                S.exq=old_exq if policy=='raw' else aligned
                for action,(table,fallback) in tables.items():
                    w,q,im,d=ns['score'](table)
                    scores[f'{policy}_{action}']=dict(qm=q,im=im,fallback=fallback)
                    if policy=='raw' and action=='baseline':baseline=w;bq=q;bi=im;bd=d
                    else:
                        flags=lambda v:all(x[1] if isinstance(x,tuple) else x for x in v)
                        scores[f'{policy}_{action}'].update(delta_qm=q-bq,delta_im=im-bi,
                            turn_wins=sum(a['ok'] and not b['ok'] for b,a in zip(baseline,w)),turn_losses=sum(b['ok'] and not a['ok'] for b,a in zip(baseline,w)),
                            dialogue_wins=sum(flags(d[k]) and not flags(bd[k]) for k in bd),dialogue_losses=sum(flags(bd[k]) and not flags(d[k]) for k in bd))
                        for t,b,a in zip(base,baseline,w):
                            if b['sql']!=a['sql']:events.append(dict(dataset=ds,extended=ext,policy=policy,action=action,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],before=b['sql'],after=a['sql'],before_ok=b['ok'],after_ok=a['ok']))
                    print('RESULT',ds,ext,policy,action,round(q-bq,3),round(im-bi,3),flush=True)
            result['extended' if ext else 'frozen']=scores
        report['datasets'][ds]=result
    S.exq=old_exq
    gates={}
    for action in ['repair','filter']:
        xs=[d['frozen'][f'signature_{action}'] for d in report['datasets'].values()]
        gates[action]=all(x['delta_qm']>=-1e-8 and x['delta_im']>=-1e-8 for x in xs) and any(x['delta_im']>1e-8 for x in xs)
    report['train_gate']=gates
    report['dev_action']='repair' if gates['repair'] else 'filter' if gates['filter'] else None
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events))
    state.update(state='complete',done=len(todo),train_gate=gates,dev_action=report['dev_action']);save()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        (HERE/'status.json').write_text(json.dumps(dict(state='failed',error=str(exc)),indent=2));raise
