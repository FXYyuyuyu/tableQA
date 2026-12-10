"""Two reallocated native slots on the terminal follow-up of each archived dialogue."""
import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from sqlglot import exp

from common479 import DATASETS,EXPS,HERE,ROOT,execute,groups,read,snapshots,write
from e477_components import bound, predicates
from waves import packet,tree

sys.path.insert(0,str(EXPS/'e476_evolutionary_chains'))
import generate as native
from mtsql.state.dialogue import TurnCommit

G=native.G
RECEIVERS=(0,6)
CORE=tuple(k for k in range(7) if k not in RECEIVERS)
ARMS=('control','conditions','results')


def select_cases(ds):
    for d in snapshots(ds):
        tid=len(d['turns'])-1
        if tid<1:
            continue
        sqls=[c['pred_sql'] for c in d['turns'][tid]['arms']['independent']['chains']]
        g=groups(ds,d['db'],sqls,CORE)
        if len(g)>=2 and len(g[0])<=3 and all(execute(ds,d['db'],sqls[h[0]])[0]=='ok' for h in g[:2]):
            yield d,g[:2]


def column(col):
    return '.'.join(x for x in (col.table,col.name) if x)


def summary(ds,db,sql):
    node=bound(ds,db,sql)
    original=node if node is not None else tree(sql)
    if not isinstance(original,exp.Select):
        return {}
    result={'tables':sorted({x.name for x in original.find_all(exp.Table)}),
            'grouped':bool(original.args.get('group')),'ordered':bool(original.args.get('order')),
            'limited':bool(original.args.get('limit'))}
    if node is not None:
        known=[]
        for x in predicates(node):
            a,b=x.args.get('this'),x.args.get('expression')
            if isinstance(a,exp.Column) and isinstance(b,exp.Literal):
                known.append(dict(column=column(a),comparison=x.key,literal=str(b.this)[:48]))
        result['comparisons']=known[:8]
        result['other_filter_count']=len(predicates(node))-len(known)
    return result


def hints(ds,did,db,tid,choices,mode):
    if mode=='control':
        return ('','')
    if hashlib.sha256(f'e479/{ds}/{did}/{tid}'.encode()).digest()[0]%2:
        choices=list(reversed(choices))
    out=[]
    import json
    for sql in choices:
        item=packet(ds,db,sql)
        info={k:item[k] for k in ('rows','columns','sample') if k in item}
        if mode=='conditions':
            info['condition_summary']=summary(ds,db,sql)
        out.append('The following values are observed on the source database under one possible interpretation '
                   'of the current request. Use them to check the exact user wording, especially displayed fields '
                   'versus qualifying or sorting fields. Preserve your own interpretation when supported. '
                   'Keep your original response format.\n'+json.dumps(info,ensure_ascii=False))
    return tuple(out)


def cases(ds):
    entries=[]
    for d,g in select_cases(ds):
        entries.append(dict(did=d['did'],db=d['db'],tid=len(d['turns'])-1,groups=g))
    write(HERE/f'terminal_cases_{ds}.json',entries)
    print(ds,len(entries),flush=True)


def run(ds,workers):
    from openai import OpenAI
    selected=read(HERE/f'terminal_cases_{ds}.json')
    by_id={x['did']:x for x in selected}
    (HERE/'terminal_dialogs').mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=HERE
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    configs={k:G.RunConfig.from_yaml(str(ROOT/f'src/runs/{native.gen.RUNS[ds][k]}/config.yaml')) for k in RECEIVERS}
    drop=configs[RECEIVERS[0]].demo_drop
    assert all(c.demo_drop==drop and c.history_mode=='response' for c in configs.values())
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    prompters={k:G.make_prompter(c) for k,c in configs.items()}
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def work(d):
        did,db=d['did'],d['db']
        dst=HERE/'terminal_dialogs'/f'{ds}-{did}.json'
        if dst.is_file():
            return
        row=by_id[did]
        tid=row['tid']
        native_turns=[t['arms']['independent']['chains'] for t in d['turns']]
        dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in native_turns])
        pool=[c['pred_sql'] for c in native_turns[tid]]
        chosen=[pool[g[0]] for g in row['groups']]
        out={}
        for mode in ARMS:
            sqls=pool.copy()
            keys={}
            for k,note in zip(RECEIVERS,hints(ds,did,db,tid,chosen,mode)):
                cfg=configs[k]
                hist=[TurnCommit(t[k]['turn_id'],t[k]['question'],t[k]['pred_sql'],t[k]['response'],t[k]['sql_state'])
                      for t in native_turns[:tid]]
                state=G.DialogueState(dialog_id=did,db_id=db,commits=hist)
                client=native.SingleCall(models[(int(did)+k)%2],tok,cfg,note,ds)
                G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                G.TR._TLS.excl=None
                G._run_turn(cfg,client,prompters[k],state,int(did),dialog,tid)
                assert client.key
                keys[k]=client.key
                sqls[k]=state.commits[-1].pred_sql
            out[mode]=dict(sqls=sqls,keys=keys)
        write(dst,dict(did=did,db=db,tid=tid,arms=out))
        print('DONE',ds,did,flush=True)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work,(d for d in snapshots(ds) if d['did'] in by_id)))
    finally:
        for model in models:model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--workers',type=int,default=16)
    args=p.parse_args()
    if args.plan:
        cases(args.dataset)
    else:
        run(args.dataset,args.workers)
