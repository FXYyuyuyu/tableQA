"""Run the same frozen train selector on paired P3 replacements at its original indices."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
import sys

HERE=Path(os.environ.get('ROWSET_EXPERIMENT_OUT',Path(__file__).resolve().parent)).resolve()
EXPS=HERE.parent
ARCH=EXPS/'e392_history_factorial'
sys.path.insert(0,str(ARCH))
from evaluate_full import E,V
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from guard import submit


def read(path):
    return json.loads(path.read_text())


def prepare(ds):
    panel={r['did']:r for r in read(HERE/f'panel_mirror_{ds}.json')}
    archive={g['did']:g for g in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open()) if g['did'] in panel}
    base=read(ARCH/f'selected_{ds}_independent.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    new={d:read(HERE/'dialogs'/f'mirror-{ds}-{d}.json') for d in panel}
    data=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    items=[]
    for i,r in enumerate(data):
        did,tid,db=r['did'],r['tid'],r['db']
        if did not in panel:
            continue
        slots=archive[did]['turns'][tid]['arms']['independent']['chains']
        row=new[did][tid]
        assert all(c['question']==r['q']==row['q'] for c in slots)
        assert all((did,tid)==(t['did'],t['tid']) for t in (row,canonical[i],base[i]))
        raw=[s['pred_sql'] for s in slots]
        replacements={arm:r['sql'] for arm,r in row['arms'].items()}
        items.append((i,r,raw,replacements,base[i],canonical[i]))
    assert len(items)==sum(len(p['qs']) for p in panel.values())
    return items


def main(slot=2):
    cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    modules=E.load_frozen()
    for ds in ('sparc','cosql'):
        if os.environ.get('ROWSET_DATASET',ds)!=ds:
            continue
        items=prepare(ds)
        extra=HERE/f'prepared_{ds}.pkl'
        if extra.exists():
            cache.update(pickle.loads(extra.read_bytes()))
        pending={(ds,s,r['gold'],r['db']) for _,r,old,new,*_ in items for s in [*old,*new.values()]}-cache.keys()
        with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
            additions=dict(pool.map(E.job_worker,sorted(pending),chunksize=2))
        assert all(not v['error'] for v in additions.values()),[(k,v['error']) for k,v in additions.items() if v['error']][:3]
        if additions:
            additions.update(pickle.loads(extra.read_bytes()) if extra.exists() else {})
            extra.write_bytes(pickle.dumps(additions))
            cache.update(additions)
        output=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],arms={}) for _,r,*_ in items]
        module=modules[ds]['S']
        for arm in ('archive',*items[0][3]):
            table=[]
            for _,r,old,new,*_ in items:
                raw=old.copy()
                if arm!='archive':
                    raw[slot]=new[arm]
                candidates=[]
                for k,sql in enumerate(raw):
                    pkt=cache[ds,sql,r['gold'],r['db']]['value']
                    for sql_key,result in pkt['executions'].items():
                        module._E[r['db'],sql_key]=result
                    candidates.append(dict(slot=k,raw=sql,sql=pkt['sql'],r4=pkt['r4']))
                table.append(dict(r,cands=candidates))
            module.set_ctx(table)
            selector=V.C.Selector(module)
            state=None
            for item,row,event in zip(items,table,output):
                i,r,_,_,baseline,frozen=item
                selector.index=i
                selection=selector.choose(row)
                if not r['tid']:
                    state=None
                db=r['db']
                sql,state,reason=submit(r['q'],selection['sql'],HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if arm=='archive':
                    assert (sql,selection['sql'],selection['slot'])==(frozen['sql'],baseline['sql'],baseline['slot'])
                event['arms'][arm]=dict(sql=sql,slot=selection['slot'],guard=reason,candidates=[c['sql'] for c in row['cands']])
        (HERE/f'pool_{ds}.json').write_text(json.dumps(output,ensure_ascii=False))
        print(ds,len(output),'prepared',len(pending),flush=True)


if __name__=='__main__':
    main()
