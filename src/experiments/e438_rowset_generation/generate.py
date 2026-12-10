"""Run matched original P3, one-step composition and true closed-loop composition."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

from rowset import PLAN_PROMPT,compile_plan,describe,trigger

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
os.environ.update(MTSQL_PARSER_POLICY='fk', MTSQL_VALUE_SNAP_POLICY='scoped')
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.gen.paradigms import edit
from mtsql.gen.parser import structured_postprocess
from mtsql.schema.value_index import build_value_map,snap_literals
from mtsql.state.dialogue import DialogueState
from transformers import AutoTokenizer

MIRRORS={'sparc':'e147_train_mirror/mirror_ids.json','cosql':'e326_cosql_train_mirror/dialog_ids_600.json'}
RUNS={'sparc':'e147_edit','cosql':'e326t_edit'}
LOCKS=[threading.Lock() for _ in range(127)]


def read(p):
    return json.loads(p.read_text())


def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    tmp.replace(p)


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def sample(ds,split,items,cap,perdb):
    counts=Counter()
    result=[]
    for row in sorted(items,key=lambda r:digest(['e438',ds,split,r['did']])):
        if counts[row['db']]<perdb and any(map(trigger,row['qs'][1:])):
            result.append(row)
            counts[row['db']]+=1
        if len(result)==cap:
            break
    return result


def panels():
    out={}
    excluded={'company_employee','pilot_record'}
    for ds in RUNS:
        rows=[]
        for line in (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open():
            d=json.loads(line)
            rows.append(dict(did=d['did'],db=d['db'],qs=[t['arms']['independent']['chains'][2]['question'] for t in d['turns']]))
        p=sample(ds,'mirror',rows,150,3)
        out['mirror',ds]=p
        excluded.update(r['db'] for r in p)
    for ds in RUNS:
        released=read(ROOT/'data'/ds/'train.json')
        nonempty=[i for i,d in enumerate(released) if d['interaction']]
        skip={nonempty[i] for i in read(EXPS/MIRRORS[ds])}
        for folder in ['e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata','e436_display_history','e437_sort_contract']:
            skip.update(r['did'] for r in read(EXPS/folder/f'panel_{ds}.json'))
        for r in read(EXPS/'e415_paired_scope'/f'pairs_{ds}.json'):
            skip.update(d for d,_ in r['ends'])
        records=[dict(did=i,db=d['database_id'],qs=[t['utterance'] for t in d['interaction']])
                 for i,d in enumerate(released)]
        out['fresh',ds]=sample(ds,'fresh',(r for r in records if r['did'] not in skip and r['db'] not in excluded),90,2)
        if ds=='cosql':
            out['motivation',ds]=[records[1097]]
            assert records[1097]['db']=='company_employee'
    for (split,ds),panel in out.items():
        write(HERE/f'panel_{split}_{ds}.json',panel)
        print(split,ds,len(panel),len({r['db'] for r in panel}),sum(len(r['qs']) for r in panel),flush=True)
    return out


def request(kind,messages,budget,port,folder=HERE):
    body=dict(model='Qwen3-8B',messages=messages,temperature=0,top_p=1,max_tokens=budget,
              chat_template_kwargs=dict(enable_thinking=False))
    key=digest([kind,body])
    path=folder/'requests'/(key+'.json')
    with LOCKS[int(key[:5],16)%len(LOCKS)]:
        if not path.exists():
            for attempt in range(3):
                try:
                    res=requests.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=150)
                    res.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt==2:
                        raise
                    time.sleep(attempt+1)
            reply=res.json()
            assert reply['model']==body['model']
            resp=reply['choices'][0]
            write(path,dict(kind=kind,body=body,port=port,text=resp['message']['content'] or '',finish=resp['finish_reason'],usage=reply['usage']))
        saved=read(path)
        assert saved['body']==body
    return key,saved


class P3Client:
    def __init__(self,tok,port,requester=request):
        self.tokenizer=tok
        self.port=port
        self.requester=requester
        self.ids=[]

    def chat(self,messages,max_tokens,think=False):
        assert not think
        tokens=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))
        budget=min(max_tokens,16384-128-tokens)
        if budget<512:
            raise ValueError('context budget')
        key,record=self.requester('p3',messages,budget,self.port)
        self.ids.append(key)
        if not record['text'].strip():
            raise ValueError('empty ordinary P3 response')
        return record['text']


def generate(job):
    split,ds,d,cfg,prompter,tok,schema=job
    did,db,qs=d['did'],d['db'],d['qs']
    dest=HERE/'dialogs'/f'{split}-{ds}-{did}.json'
    if dest.exists():
        records=read(dest)
        assert [r['q'] for r in records]==qs
        return
    database=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    plain_state=DialogueState(str(did),db)
    closed_state=DialogueState(str(did),db)
    port=8017+int(did)%2
    records=[]
    for j,q in enumerate(qs):
        cache,plans={},{}
        def direct(state):
            prev=state.commits[-1].pred_sql if j else ''
            if prev not in cache:
                client=P3Client(tok,port)
                reply=edit(cfg,client,prompter,state,db,q,None)
                sql=structured_postprocess(reply,str(database))
                sql=snap_literals(sql,build_value_map(str(database)))
                cache[prev]=(sql,client.ids)
            return cache[prev]

        def compose(state):
            prev=state.commits[-1].pred_sql if j else ''
            key=None
            origin=None
            reason='ineligible'
            sql=None
            if j and trigger(q):
                rel=describe(prev,schema)
                if rel:
                    origin=rel.kind
                    if prev not in plans:
                        context=dict(previous_questions=qs[:j],current_question=q,previous_sql=prev,
                                     relation_kind=origin,available_fields=list(rel.fields))
                        msgs=[dict(role='system',content=PLAN_PROMPT),dict(role='user',content=json.dumps(context,ensure_ascii=False))]
                        key,resp=request('plan',msgs,320,port)
                        try:
                            packet=json.loads(resp['text']) if resp['finish']=='stop' else None
                        except ValueError:
                            packet=None
                        plans[prev]=(key,*compile_plan(rel,packet,q,database))
                    key,sql,reason=plans[prev]
                else:
                    reason='unbound'
            direct_keys=[]
            if sql is None:
                sql,direct_keys=direct(state)
            return dict(sql=sql,prev=prev,plan=key,direct=direct_keys,reason=reason,origin=origin)

        plain_sql,direct_keys=direct(plain_state)
        base=dict(sql=plain_sql,prev=plain_state.commits[-1].pred_sql if j else '',direct=direct_keys,plan=None)
        local=compose(plain_state)
        closed=compose(closed_state)
        plain_state.commit(j,q,plain_sql,plain_sql)
        closed_state.commit(j,q,closed['sql'],closed['sql'])
        records.append(dict(did=did,tid=j,db=db,q=q,arms=dict(plain=base,local=local,closed=closed)))
    write(dest,records)


def main():
    for part in ('requests','dialogs'):
        (HERE/part).mkdir(exist_ok=True)
    plans=panels()
    tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds,run in RUNS.items():
        cfg=RunConfig.from_yaml(str(ROOT/'src/runs'/run/'config.yaml'))
        assert cfg.model=='Qwen3-8B' and cfg.gen_mode=='edit' and cfg.value_snap and not cfg.think and not cfg.exec_feedback and not cfg.component_edit and not cfg.online_repair
        prompter=make_prompter(cfg)
        schemas={}
        for meta in read(ROOT/'data'/ds/'tables.json'):
            cols=defaultdict(list)
            for i,c in meta['column_names_original']:
                if i>=0:
                    cols[meta['table_names_original'][i].lower()].append(c)
            schemas[meta['db_id']]=cols
        jobs=[(split,ds,r,cfg,prompter,tok,schemas[r['db']]) for (split,name),panel in plans.items() if name==ds for r in panel]
        with ThreadPoolExecutor(26) as pool:
            list(pool.map(generate,jobs))
        print('completed',ds,len(jobs),flush=True)


if __name__=='__main__':
    main()
