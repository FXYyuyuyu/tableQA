#!/usr/bin/env python3
"""Re-evaluate baseline and all four prefill candidates under added train databases."""
import json
import os
import signal
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)


def judge(job):
    import tsjudge as tj
    tj.SUITE=str(HERE/'suite_cosql_extra_v1')
    def timeout(*_):raise TimeoutError('suite evaluation timeout')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(60)
    try:
        _,v=tj.judge(job)
        return job,dict(ok=bool(v[1]),error=None)
    except Exception as exc:return job,dict(ok=None,error=str(exc))
    finally:signal.alarm(0)


def main():
    manifest=json.loads((HERE/'suite_supplement_manifest.json').read_text())
    dbs=set(manifest['databases'])
    sys.argv=['x','cosql','train']
    ns={'__name__':'frozen_selector'}
    source=(ROOT/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
    exec(compile(source,'frozen_div_eval','exec'),ns)
    oldbase=ns['BASE']
    ns['PRE']='e340t_'
    candidates={name:ns['load'](name) for name in ('pf_lit','pf_inh','pf_val2','pf_alt2')}
    jobs=set()
    for i,t in enumerate(oldbase):
        if t['db'] not in dbs:continue
        for c in t['cands']+[v[i] for v in candidates.values()]:
            if c['ok']:jobs.add((c['sql'],t['gold'],t['db']))
    path=HERE/'labels_extra_cosql.json'
    cache=json.loads(path.read_text()) if path.exists() else {}
    todo=sorted(j for j in jobs if '\x1f'.join(j) not in cache)
    with ProcessPoolExecutor(8) as pool:
        for j,v in pool.map(judge,todo,chunksize=1):cache['\x1f'.join(j)]=v
    path.write_text(json.dumps(cache,ensure_ascii=False,indent=2))
    if any(v['error'] for v in cache.values()):raise RuntimeError('uncertain extra labels; do not score')
    def update(c,t):
        return dict(c,ok=bool(c['ok']) and (t['db'] not in dbs or cache['\x1f'.join((c['sql'],t['gold'],t['db']))]['ok']))
    newbase=[dict(t,cands=[update(c,t) for c in t['cands']]) for t in oldbase]
    ns['BASE']=ns['S'].set_ctx(newbase)
    w,q,im,_=ns['score'](ns['BASE'])
    if [r['sql'] for r in w]!=[r['sql'] for r in ns['W0']]:raise RuntimeError('Labels changed selection; evaluation leak')
    report=dict(version=manifest['version'],metric='frozen original+existing synthetic+extra synthetic, diagnostic only',
        n_extra_databases=len(dbs),n_extra_label_jobs=len(jobs),
        baseline_old=dict(qm=ns['q0'],im=ns['i0']),baseline_extended=dict(qm=q,im=im),
        baseline_turns_downgraded=sum(a['ok'] and not b['ok'] for a,b in zip(ns['W0'],w)),candidates={})
    for name,cs in candidates.items():
        revised=[update(c,t) for c,t in zip(cs,oldbase)]
        item=dict(single_labels_downgraded=sum(c['ok'] and not r['ok'] for c,r in zip(cs,revised)),modes={})
        for mode,slot in [('eighth',None),('replace_P3',3)]:
            _,cq,ci,_=ns['score'](ns['build'](revised,slot))
            item['modes'][mode]=dict(qm=cq,im=ci,delta_qm=cq-q,delta_im=ci-im)
        report['candidates'][name]=item
    (HERE/'supplement_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
