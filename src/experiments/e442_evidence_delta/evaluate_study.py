"""Score frozen generation artifacts, then diagnose their turn-level and dialogue-level effects."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
dataset=sys.argv[1]
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import comparison,trial,score_job
from sqlglot import Dialect,TokenType
read=trial.di.read
write=trial.di.write
PAIRS=[('plain','plain'),('typed','plain'),('masked','plain'),('own','masked'),('shared','own'),
       ('shared','masked'),('shared','plain'),('shared','step'),('shared','typed')]


def panel_rows(ds):
    ids=read(EXPS/('e147_train_mirror/mirror_ids.json' if ds=='sparc' else 'e326_cosql_train_mirror/dialog_ids_600.json'))
    raw=[d for d in read(ROOT/'data'/ds/'train.json') if d['interaction']]
    panel=read(HERE/f'panel_mirror_{ds}.json')
    rows=[]
    for d in panel:
        actual=raw[ids[int(d['did'])]]
        assert d['db']==actual['database_id'] and d['qs']==[t['utterance'] for t in actual['interaction']]
        trace=read(HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json")
        assert len(trace)==len(d['qs'])
        for j,(r,t) in enumerate(zip(trace,actual['interaction'])):
            assert (r['q'],r['tid'],r['did'],r['db'])==(t['utterance'],j,d['did'],d['db'])
            for a,pred in r['arms'].items():
                s='plain' if a=='step' else a
                assert pred['prev']==(trace[j-1]['arms'][s]['sql'] if j else '')
                if j==0:
                    assert pred['request']==r['arms']['plain']['request']
            rows.append(dict(r,gold=t['query'],fold=d['fold']))
    return rows


def scoring(rows,pool,ds):
    folds={r['did']:r['fold'] for r in read(HERE/f'panel_mirror_{ds}.json')}
    trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
    assert all(len(trial.fixtures(r['db']))==40 for r in rows)
    jobs=set()
    for r in rows:
        r['fold']=folds[r['did']]
        for a in r['arms'].values():
            for sql in (a['sql'],*a.get('candidates',[])):
                jobs.add(('train',ds,r['db'],sql,r['gold']))
    cached_path=HERE/f'labels_{ds}.json'
    cache={tuple(k):v for k,v in (read(cached_path) if cached_path.exists() else [])}
    with ProcessPoolExecutor(8) as workers:
        cache.update(dict(workers.map(score_job,sorted(jobs-cache.keys()),chunksize=3)))
    write(cached_path,list(cache.items()))
    for r in rows:
        def lookup(sql):
            return cache['train',ds,r['db'],sql,r['gold']]
        r['labels']={k:lookup(a['sql']) for k,a in r['arms'].items()}
        if pool:
            r['flags']={k:[lookup(s)['ts'] for s in a['candidates']] for k,a in r['arms'].items()}
    return rows


def results(rows,pool):
    pairs=PAIRS+([('shared','archive'),('plain','archive'),('archive','archive')] if pool else [])
    report=dict(dialogues=len({r['did'] for r in rows}),dbs=len({r['db'] for r in rows}),turns=len(rows),
                invalid_reference=sum(r['labels']['plain']['invalid_reference'] for r in rows),pairs={})
    for a,b in pairs:
        p=comparison(rows,a,b)
        p['folds']={f:comparison([r for r in rows if r['fold']==f],a,b)['counts'] for f in 'AB'}
        p['text_changes']=sum(r['arms'][a]['sql']!=r['arms'][b]['sql'] for r in rows)
        p['flips']=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],win=r['labels'][a]['ts'])
                    for r in rows if r['labels'][a]['ts']!=r['labels'][b]['ts']]
        if pool:
            gain=[r for r in rows if any(r['flags'][a]) and not any(r['flags'][b])]
            loss=[r for r in rows if any(r['flags'][b]) and not any(r['flags'][a])]
            p['coverage']=dict(new=len(gain),lost=len(loss),selected=sum(r['labels'][a]['ts'] for r in gain),
                               total=sum(any(r['flags'][a]) for r in rows))
        report['pairs'][a+'-'+b]=p
    return report


def main(ds):
    rows=panel_rows(ds)
    pools=read(HERE/f'pool_{ds}.json')
    keys=lambda r:(r['did'],r['tid'],r['db'])
    by_key={keys(r):r for r in pools}
    assert len(rows)==len(pools)==len(by_key)
    def tokens(sql):
        seq=Dialect.get_or_raise('sqlite').tokenize(sql)
        if seq and seq[-1].token_type==TokenType.SEMICOLON:
            seq=seq[:-1]
        return [(t.token_type,t.text) for t in seq]
    for r in rows:
        origin=by_key[keys(r)]
        assert r['q']==origin['q'] and tokens(r['gold'])==tokens(origin['gold'])
        r['gold']=origin['gold']
    rows=scoring(rows,False,ds)
    write(HERE/f'paired_chain_{ds}.json',rows)
    chain=results(rows,False)
    costs={}
    for a in rows[0]['arms']:
        calls=Counter(r['arms'][a]['request'] for r in rows)
        costs[a]=dict(logical=sum(calls.values()),distinct=len(calls),
                      records_shown=sum(bool(r['arms'][a]['note']) for r in rows),
                      peer_records=sum('extra_bindings_with_source' in r['arms'][a]['note'] for r in rows))
    pool=scoring(pools,True,ds)
    assert {(r['did'],r['tid'],r['db'],r['gold']) for r in rows}=={(r['did'],r['tid'],r['db'],r['gold']) for r in pool}
    write(HERE/f'paired_pool_{ds}.json',pool)
    report=dict(chain=chain,pool=results(pool,True),costs=costs)
    write(HERE/f'report_{ds}.json',report)
    print(ds,{k:v['counts'] for k,v in report['pool']['pairs'].items()},flush=True)

if __name__=='__main__':
    main(dataset)
