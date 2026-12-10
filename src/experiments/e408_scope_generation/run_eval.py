"""Evaluate new candidates through the existing dev evaluator and frozen submission stack."""
import copy
import sys
from pathlib import Path

from run_generate import OUT, SETS, ARMS, read, write

EXPS=OUT.parent
sys.argv=[sys.argv[0],'frozen_ref']
sys.path.insert(0,str(EXPS/'e396_dev_history'))
import evaluate as dev

BASE_MODES=('direct','scope','both','q14p1')
dev.ARMS=list(BASE_MODES)
dev.OUTPUT=OUT/'evaluation'
dev.OUTPUT.mkdir(exist_ok=True)
dev.os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),EXPERIMENT_MODES='baseline,typed_select,direct,scope,both,q14p1')


def raw_pools(ds,rows):
    inputs=read(OUT/f'manifest_{ds}.json')
    assert len(rows)==len(inputs)
    selected={tuple(x) for x in read(OUT/f'panel_{ds}.json')}
    result={}
    for t,r in zip(rows,inputs):
        assert (str(t['did']),t['tid'],t['db'],t['q'])==(r['did'],r['tid'],r['db'],r['qs'][-1])
    larger={}
    for did in {did for did,_ in selected}:
        larger[did]=read(EXPS/'e396_dev_history/q14b'/ds/f'{did}.json')
    for mode in BASE_MODES:
        pools=[]
        for t,r in zip(rows,inputs):
            if mode=='q14p1':
                additions=['']
                if (r['did'],r['tid']) in selected:
                    archive=larger[r['did']]
                    tr=archive['turns'][r['tid']]['arms']['independent']['chains'][0]
                    assert (archive['db'],tr['question'])==(r['db'],t['q'])
                    additions=[tr['pred_sql'] or '']
            else:
                arms=ARMS if mode=='both' else (mode,)
                additions=[read(OUT/'answers'/f"{ds}-{r['did']}-{r['tid']}-{a}.json")['sql'] for a in arms] if (r['did'],r['tid']) in selected else ['']*len(arms)
            pools.append([c['raw'] for c in t['cands']]+additions)
        result[mode]=pools
    return result


dev.frozen_inputs=raw_pools
def build_tables(rows,formal,ds,S,r4):
    from uncast import uncast
    views={'typed_select':(rows,formal)}
    for mode,pools in raw_pools(ds,rows).items():
        proxy,core=copy.deepcopy(rows),copy.deepcopy(formal)
        for old,new,pool in zip(proxy,core,pools):
            for idx,sql in enumerate(pool[7:],7):
                if not sql:
                    continue
                db=old['db']
                _,(value,hit)=S._prep_one((sql,db))
                old['cands'].append(dict(slot=idx,raw=sql,sql=value,r4=hit))
                repaired=S.rep(sql,db)
                new['cands'].append(dict(slot=idx,raw=repaired,sql=uncast(r4.get((repaired,db),repaired)),r4=(repaired,db) in r4))
        views[mode]=proxy,core
    return views
dev.build_tables=build_tables
if __name__=='__main__':
    sys.modules['run_eval']=sys.modules[__name__]
    from summarize_trial import extra, aggregate
    from export_predictions import write_submissions
    record=dev.record_results
    def final_record(report,data,work):
        record(report,data,work)
        for ds in SETS:
            write_submissions(dev.OUTPUT,ds,data[ds]['rows'],data[ds]['final'])
            dev.shutil.copyfile(dev.OUTPUT/f'paired_{ds}.json',OUT/f'paired_{ds}.json')
        extra(report,data,work)
    dev.record_results=final_record
    original_exec=dev.exec if hasattr(dev,'exec') else exec
    def capture(code, namespace):
        original_exec(code,namespace)
        if namespace.get('__name__')=='frozen_dev_eval':
            dev.runtime=namespace
    dev.exec=capture
    dev.run()
    aggregate()
