"""Score the six-call diagnostic with the same frozen stack and test suites."""
from collections import Counter,defaultdict
import json
from multiprocessing import get_context
import pickle

from score542 import (DS,HERE,EXPS,score,read,write,warm,valid,paired)
from run542 import ROLES

def run(ds):
    out=HERE/'six'
    plan=read(out/f'plan_{ds}.json')
    steps={did:read(out/'rollouts'/ds/f'{did}.json') for did in plan}
    meta=read(EXPS/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    arms=('initial','own','peer')
    inputs=[];jobs=set()
    for index,r in enumerate(meta):
        did,tid=r['did'],r['tid']
        if did not in steps:
            continue
        t=steps[did][tid]
        candidates=dict(initial=t['initial'],**t['revised'])
        pools={k:[valid(node['sql']) for node in (candidates[k][role] for role in ROLES)] for k in arms}
        jobs.update((ds,s,r['gold'],r['db']) for ss in pools.values() for s in ss)
        inputs.append((index,r,pools))
    assert len(inputs)==sum(map(len,steps.values()))
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    directory=out/'score_cache'
    directory.mkdir(exist_ok=True)
    score.HERE=out
    fname=directory/f'prepare_{ds}.pkl'
    for path in (HERE/'score_cache'/fname.name,fname):
        if path.exists():cache.update(pickle.loads(path.read_bytes()))
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    cache.update({j:empty for j in jobs if not j[1]})
    if jobs-cache.keys():
        child=get_context('fork').Process(target=warm,args=(ds,jobs,cache))
        child.start()
        child.join()
        assert child.exitcode==0
        cache.update(pickle.loads(fname.read_bytes()))
    rows=score.select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':score.frozen_system()}})
    token=lambda r,s:('train',ds,r['db'],s,r['gold'])
    required={token(r,s) for r in rows for v in r['arms'].values() for s in [v['chosen'],*v['slots']] if s}
    grades={}
    p=HERE/'score_cache'/f'labels_{ds}.pkl'
    if p.exists():grades.update(pickle.loads(p.read_bytes()))
    grades.update(score.label(ds,required-grades.keys()))
    grouped=defaultdict(list)
    counts=defaultdict(Counter)
    moves=defaultdict(Counter)
    for r in rows:
        did,tid=r['did'],r['tid']
        t=steps[did][tid]
        for arm,res in r['arms'].items():
            res['label']=grades[token(r,res['chosen'])] if res['chosen'] else score.ZERO
            res['ok']=[bool(s) and grades[token(r,s)]['ts'] for s in res['slots']]
            counts[arm]['coverage']+=any(res['ok'])
            nodes=list(t['initial'].values())
            if arm!='initial':
                nodes.extend(t['revised'][arm].values())
            counts[arm]['calls']+=len(nodes)
            for node in nodes:
                for k in ('prompt_tokens','completion_tokens'):
                    counts[arm][k]+=node['usage'][k]
        for j,role in enumerate(ROLES):
            own,peer=(r['arms'][a]['ok'][j] for a in ('own','peer'))
            moves[role]['win']+=peer and not own
            moves[role]['loss']+=own and not peer
            moves[role]['messages']+=bool(t['revised']['peer'][role]['received'])
        grouped[did].append(r)
    for arm in arms:
        counts[arm]['QM']=sum(r['arms'][arm]['label']['ts'] for r in rows)
        counts[arm]['IM']=sum(all(r['arms'][arm]['label']['ts'] for r in g) for g in grouped.values())
    result=dict(turns=len(rows),dialogues=len(grouped),totals=counts,receivers=moves,
                comparisons={f'{a}-{b}':paired(grouped,a,b) for a,b in (
                    ('peer','own'),('peer','initial'),('own','initial'))})
    write(out/f'results_{ds}.json',result)
    write(out/f'rows_{ds}.json',rows)
    print(ds,result,flush=True)

if __name__=='__main__':
    run(DS)
