"""Replay the registered representative rule on the actually changed e454 generation pool."""
import os
import pickle
import sys
from pathlib import Path
from group_key import HERE, EXPS, make_signature, supporters, rank

SOURCE=EXPS/'e454_explicit_relation'
os.environ['ROWSET_EXPERIMENT_OUT']=str(SOURCE)
sys.path.insert(0,str(EXPS/'e438_rowset_generation'))
from select_pool import prepare
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import comparison,trial
trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))


def main():
    cache=pickle.loads((rank.ARCH/'candidate_cache.pkl').read_bytes())
    systems=rank.E.load_frozen()
    out={}
    for ds in ('sparc','cosql'):
        S=systems[ds]['S']
        signature=make_signature(rank.read(HERE.parents[2]/'data'/ds/'tables.json'))
        observed=rank.read(SOURCE/f'paired_{ds}.json')
        items=prepare(ds)
        cache.update(pickle.loads((SOURCE/f'prepared_{ds}.pkl').read_bytes()))
        rows=[]
        for item,record in zip(items,observed):
            i,r,raw,new,_,_=item
            assert (r['did'],r['tid'])==(record['did'],record['tid'])
            values=raw.copy();values[1]=new['compiled']
            cs=[];db=r['db']
            for k,s in enumerate(values):
                p=cache[ds,s,r['gold'],db]['value']
                for sql,x in p['executions'].items():S._E[db,sql]=x
                cs.append(dict(slot=k,raw=s,sql=p['sql'],r4=p['r4']))
            assert [c['sql'] for c in cs]==record['arms']['compiled']['candidates']
            rows.append(dict(r,cands=cs))
        assert len(rows)==len(observed)
        events=[]
        for arm in ('control','adjusted'):
            S.set_ctx(rows);selector=rank.V.C.Selector(S)
            for item,row,rec in zip(items,rows,observed):
                i=item[0];selector.index=i;db=row['db']
                if not row['tid']:state=None
                chosen=selector.choose(row)
                def ex(s):
                    x=S.exq(s,db) if s else None
                    return x['sig'] if x else None
                votes=supporters(db,chosen['slot'],row['cands'],ex,signature) if arm=='adjusted' else []
                if votes:
                    events.append(dict(did=row['did'],tid=row['tid'],db=db,votes=[v['slot']+1 for v in votes]))
                    chosen=S.select(dict(row,cands=votes),prune=False,use_route=False)
                    selector.ledger[str(row['did'])]=rank.V.C.T.contract(chosen['sql'],db,row['q'])
                sql,state,_=rank.submit(row['q'],chosen['sql'],HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if arm=='control':
                    assert (sql,chosen['slot'])==(rec['arms']['compiled']['sql'],rec['arms']['compiled']['slot'])
                rec['labels'][arm]=rec['labels']['compiled'] if sql==rec['arms']['compiled']['sql'] else trial.labels(('train',ds,db,sql,rec['gold']))[1]
        out[ds]=dict(events=events,versus_compiled=comparison(observed,'adjusted','control'),
                     versus_native=comparison(observed,'adjusted','native'),outside_versus_native=comparison([r for r in observed if r['db']!='insurance_fnol'],'adjusted','native'),
                     outside_versus_compiled=comparison([r for r in observed if r['db']!='insurance_fnol'],'adjusted','control'))
        rank.write(HERE/f'paired_e454_{ds}.json',[dict(did=r['did'],tid=r['tid'],db=r['db'],labels=r['labels']) for r in observed])
    rank.write(HERE/'e454_replay.json',out)

if __name__=='__main__':main()
