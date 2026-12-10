import hashlib
import json
import pickle
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import httpx

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ARGS=sys.argv[1:]
sys.path.insert(0,str(EXPS/'e487_causal_pruning'))
from score487 import ARCHIVE, chains, execute, frozen_system, read, select_rows, snapshots, sqls, write
sys.path.insert(0,str(EXPS/'e484_ingredient_crossover'))
from run484 import waves,field
from mtsql.planning.transition import TransitionIndex,pair_key,classify_op


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def material(ds):
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    idx={(r['did'],r['tid']):i for i,r in enumerate(meta)}
    return meta,idx


def empty_packet(cache,ds,m):
    key=(ds,'',m['gold'],m['db'])
    if key not in cache:
        cache[key]=next(v for (_,s,_,_),v in cache.items() if s=='' and not v['error'])


def prepare(ds):
    meta,idx=material(ds)
    dialogs=[d for d in snapshots(ds) if len(d['turns'])>=2]
    selected={}
    for d in sorted(dialogs,key=lambda d:digest('e490/'+ds+'/'+d['did'])):
        selected.setdefault(d['db'],d)
        if len(selected)==32:
            break
    cal=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    train=[r for r in cal if meta[idx[r['did'],r['tid']]]['db'] not in selected]
    def utility(slots):
        cover=wrong=duplicates=0
        for r in train:
            n=sum(not r['flags'][j] for j in slots)
            cover+=n<4
            wrong+=n*(n-1)//2
            duplicates+=sum(r['sqls'][a]==r['sqls'][b] for a,b in combinations(slots,2))
        return cover,-wrong,-duplicates
    core=max(combinations(range(7),4),key=utility)
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    bank=TransitionIndex(ds)
    edb=bank._db_lists()[0]
    rows=[]
    for db,d in selected.items():
        did=d['did']
        turns=[chains(t) for t in d['turns'][:2]]
        q=[t[0]['question'] for t in turns]
        m=meta[idx[did,0]]
        raw=[s if j in core else '' for j,s in enumerate(sqls(turns[0]))]
        empty_packet(cache,ds,m)
        sel=select_rows(ds,[(idx[did,0],m,{'core':raw})],set(),['core'],cache,{ds:{'S':system}})[0]['arms']['core']
        prior=sel['chosen']
        facts=waves.packet(ds,db,prior)
        structs=[waves.structure(sel['slots'][j]) for j in core]
        categories={}
        for key in waves.CLAUSES:
            c=Counter(json.dumps(s[key]) for s in structs if s.get(key))
            categories[key]=dict(consensus=[json.loads(k) for k,v in c.items() if v>=3],
                                 alternatives=[json.loads(k) for k,v in c.items() if v<3])
        tags=Counter()
        for k in core:
            tag=field(turns[0][k],'OPERATION')
            if tag and re.fullmatch(r'[A-Z_]{2,25}',tag.strip()):
                tags[tag.strip()]+=1
        sigs=Counter()
        for j in core:
            status,sig,_=execute(ds,db,sqls(turns[1])[j])
            if status=='ok':sigs[sig]+=1
        op=classify_op(q[1]); emb=bank._load_embeddings(); v=bank._qvec(pair_key(*q))
        examples=[]
        if emb and v is not None and op in emb['train']:
            order=(-(emb['train'][op]@v)).argsort()
            for i in order:
                e=bank.buckets[op][i]
                if edb[op][i] in selected or e['cur_q'].strip().lower()==q[1].strip().lower():continue
                examples.append({k:e[k] for k in ('prev_q','cur_q','cur_sql')})
                if len(examples)==2:break
        rows.append(dict(did=did,db=db,questions=q,gate=max(sigs.values(),default=0)<3,
            public=prior,facts={k:v for k,v in facts.items() if k!='sql'},components=categories,
            tags=dict(tags),examples=examples,all_outputs=[{'plan':turns[0][j]['response'],'sql':sel['slots'][j]} for j in core],
            p1=turns[0][0]['pred_sql']))
    write(HERE/f'plan_{ds}.json',dict(core=core,rows=rows))


def request_arm(client,ds,folder,axis,r,name):
    variant=name
    name='components' if name=='self_component' else name.removeprefix('think_')
    ctx=dict(schema=waves.ddl(ds,r['db']),questions=r['questions'])
    note='Return only one SQLite SELECT for the latest question. Earlier data and suggested interpretations may be wrong.'
    if name=='semantic':ctx['other_database_examples']=r['examples']
    if name=='lite':ctx['previous_sql']=r['p1']
    if name in ('public','facts','components','tags','all','a1','a2','b1','b2'):
        ctx['previous_submitted_sql']=r['public']
    if name in ('facts','components','tags'):ctx['observations']=r['facts']
    if name=='components':ctx['four_chain_clauses']=r['components']
    if name=='tags':ctx['reported_operations']=r['tags']
    if name=='all':ctx['prior_core_outputs']=r['all_outputs']
    if name[:1] in axis and name[-1:] in ('1','2'):
        note+=' '+axis[name[0]]+' '+('Bind the target and fields before writing.' if name[1]=='1' else 'Start from a minimal edit of the previous query.')
    thinking=name in ('think','semantic') or variant.startswith('think_')
    body=dict(model='Qwen3-8B',messages=[dict(role='system',content=note),dict(role='user',content=json.dumps(ctx,ensure_ascii=False))],
              temperature=0,top_p=1,max_tokens=2048 if thinking else 640,chat_template_kwargs=dict(enable_thinking=thinking))
    port=8017+int(r['did'])%2
    target=folder/(digest(json.dumps([body,port],sort_keys=True))+'.json')
    with waves.LOCKS[int(target.stem[:5],16)%len(waves.LOCKS)]:
        if target.exists():return r['did'],variant,target.name
        res=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body)
        res.raise_for_status()
        data=res.json()
        t=data['choices'][0]; response=t['message']['content'] or ''
        text=response.split('</think>')[-1]
        write(target,dict(sql=waves.parse_sql(text),finish=t['finish_reason'],usage=data['usage']))
    return r['did'],variant,target.name


def generate(ds,extended=False):
    plan=read(HERE/f'plan_{ds}.json')
    folder=HERE/'requests'/ds
    folder.mkdir(parents=True,exist_ok=True)
    axis={'a':'Consider inheriting precisely the previous entity rows, and output the fields explicitly asked for.',
          'b':'Consider rebinding the displayed attributes to all matching entities; check whether the user wants complete entities or distinct display values.'}
    names='direct think semantic lite public facts components tags all a1 a2 b1 b2'.split()
    if extended:
        names=['think_public','think_facts','think_components']
    by={}
    with httpx.Client(timeout=600,trust_env=False) as client, ThreadPoolExecutor(16) as workers:
        for did,name,path in workers.map(lambda item:request_arm(client,ds,folder,axis,*item),[(r,n) for r in plan['rows'] for n in names]):
            by.setdefault(did,{})[name]=path
    write(HERE/(('extra_outputs_' if extended else 'outputs_')+ds+'.json'),by)


if __name__=='__main__':
    extended='--extended' in ARGS
    if not extended:prepare(ARGS[0])
    generate(ARGS[0],extended)
