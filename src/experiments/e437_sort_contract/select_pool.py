"""Replay the frozen train selector and e422 after changing the two affected slot inputs."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ARCH=EXPS/'e392_history_factorial'
sys.path.insert(0,str(ARCH))
from evaluate_full import E,V
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from guard import submit


def read(path):
    return json.loads(path.read_text())


def main(folder=HERE):
    cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    systems=E.load_frozen()
    for ds in ('sparc','cosql'):
        source=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        records={d['did']:d for d in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open())}
        ref=read(ARCH/f'selected_{ds}_independent.json')
        canon=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        edits={(e['did'],e['tid'],e['slot']):e for e in read(folder/f'candidates_{ds}.json')['changes']}
        module=systems[ds]['S']
        pending=set()
        for r in source:
            for k in range(7):
                e=edits.get((r['did'],r['tid'],k))
                if e:
                    pending.add((ds,e['after'],r['gold'],r['db']))
        with ProcessPoolExecutor(3,initializer=E.B.init_worker) as pool:
            cache.update(dict(pool.map(E.job_worker,sorted(pending-cache.keys()))))
        output=[dict(did=r['did'],tid=r['tid'],db=r['db'],arms={}) for r in source]
        for arm in ('base','pool'):
            table=[]
            for r,row in zip(source,output):
                did,tid,db=r['did'],r['tid'],r['db']
                slots=records[did]['turns'][tid]['arms']['independent']['chains']
                candidates=[]
                for k,tr in enumerate(slots):
                    raw=tr['pred_sql']
                    assert tr['question']==r['q']
                    change=edits.get((did,tid,k))
                    if change:
                        assert raw==change['before']
                        if arm=='pool':
                            raw=change['after']
                    pkt=cache[ds,raw,r['gold'],db]
                    assert not pkt['error']
                    p=pkt['value']
                    for sql,execution in p['executions'].items():
                        module._E[db,sql]=execution
                    candidates.append(dict(slot=k,raw=raw,sql=p['sql'],r4=p['r4']))
                table.append(dict(r,cands=candidates))
                if any((did,tid,k) in edits for k in range(7)):
                    row.setdefault('candidate_sql',{})[arm]=[c['sql'] for c in candidates]
            module.set_ctx(table)
            selector=V.C.Selector(module)
            state=None
            for i,(r,event,old,frozen) in enumerate(zip(table,output,ref,canon)):
                assert all((r['did'],r['tid'])==(t['did'],t['tid']) for t in (old,frozen))
                selector.index=i
                choice=selector.choose(r)
                if arm=='base':
                    assert (choice['sql'],choice['slot'])==(old['sql'],old['slot'])
                if not r['tid']:
                    state=None
                db=r['db']
                selected,state,reason=submit(r['q'],choice['sql'],EXPS.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if arm=='base':
                    assert selected==frozen['sql']
                event['arms'][arm]=dict(sql=selected,slot=choice['slot'],reason=reason)
        assert len(source)==len(output)==len(canon)==len(ref)
        (folder/f'pool_train_{ds}.json').write_text(json.dumps(output,ensure_ascii=False))
        print(ds,len(output),len(edits),flush=True)


if __name__=='__main__':
    main()
