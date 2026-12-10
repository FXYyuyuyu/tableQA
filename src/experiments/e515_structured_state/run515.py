"""Equal-call paired evaluation of history representations and typed operator generation."""
import concurrent.futures
import hashlib
import json
import re
import sys
from pathlib import Path

import httpx
from plan515 import GRAMMAR, INSTRUCTIONS, compile_plan
HERE=Path(__file__).resolve().parent
PREV=next(HERE.parent.glob('e514_*'))
sys.path.insert(0,str(PREV))
import checked514 as chk
import run513 as run
from fresh514 import DOMAINS as FIRST
from confirm514 import DOMS as SECOND
from prospective514 import DOMAINS as THIRD
from build513 import DOMAINS as ORIGINAL
from views513 import bind

COHORTS=[('original',chk.OLD,ORIGINAL),('first',PREV/'fresh',FIRST),
         ('second',PREV/'confirm',SECOND),('third',PREV/'prospective',THIRD)]
SQL_END='Return one complete fenced sql query.'
BARE=' The available named relation can be queried like a SQLite table. Use it when referring to that list. '
ARMS=('bare','typed','join','state','values','array','stage','operator')
CACHE=HERE/'cache'
CACHE.mkdir(exist_ok=True)

def new_questions(d,domain):
    _,p,_,key,c,_,val,*_=domain
    n=int(d['family'].split('-')[-1])
    anchor=d['turns'][chk.anchor_position(d)]['gold']
    within=f'p.{key} IN ({anchor})'
    join=f'x.{key}=p.{key} AND x.year=2023'
    ev=f'FROM {c} x WHERE {join}'
    q=[
        (f'Which member IDs had no {c} during 2023?',f'SELECT p.{key} FROM {p} p WHERE {within} AND NOT EXISTS (SELECT 1 {ev})'),
        (f'List each member name and its number of {c} in 2023. Include members with none.',f'SELECT p.name,(SELECT COUNT(*) {ev}) FROM {p} p WHERE {within}'),
        (f'How many distinct members had any {c} in 2023?',f'SELECT COUNT(*) FROM {p} p WHERE {within} AND EXISTS (SELECT 1 {ev})'),
        (f'For members with activity in 2023, return each member ID and its total {val} for that year.',f'SELECT p.{key},(SELECT SUM(x.{val}) {ev}) FROM {p} p WHERE {within} AND EXISTS (SELECT 1 {ev})'),
    ]
    other=[
        (f'Which member IDs had at least three {c} during 2023?',f'SELECT p.{key} FROM {p} p WHERE {within} AND (SELECT COUNT(*) {ev})>=3'),
        (f'Which single member had the highest number of {c} in 2023? Return its ID. Include zero counts and break ties by smallest ID.',f'SELECT p.{key} FROM {p} p WHERE {within} ORDER BY (SELECT COUNT(*) {ev}) DESC,p.{key} LIMIT 1'),
        (f'How many members had exactly two {c} in 2023?',f'SELECT COUNT(*) FROM {p} p WHERE {within} AND (SELECT COUNT(*) {ev})=2'),
        (f'Which two member IDs have the smallest total {val} for 2023? Include zero totals and break ties by smallest ID.',f'SELECT p.{key} FROM {p} p WHERE {within} ORDER BY (SELECT COALESCE(SUM(x.{val}),0) {ev}),p.{key} LIMIT 2'),
    ]
    prefix=d['turns'][-1]['q'].split(':')[0]+': '
    return [(tier,dict(q=prefix+question,gold=gold)) for tier,(question,gold) in [('new_combo',q[n]),('outside',other[n])]]

def model(payload,slot,client):
    port=8017+slot%2
    digest=hashlib.sha256(json.dumps([port,payload],sort_keys=True).encode()).hexdigest()
    path=CACHE/(digest+'.json')
    if not path.exists():
        for attempt in range(3):
            try:
                response=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=payload)
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt==2:raise
        reply=response.json()
        rec=dict(text=reply['choices'][0]['message']['content'],usage=reply['usage'])
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(path)
    return chk.read(path)

def sql_text(answer):
    blocks=re.findall(r'```(?:sqlite|sql)?\s*(.*?)```',answer,re.I|re.S)
    if blocks:return blocks[-1].strip()
    return answer.strip() if re.match(r'^\s*(select|with)\b',answer,re.I) else ''

def context(d,slot,arm,root,domain):
    _,p,_,key,c,_,v,*_=domain
    turns=d['turns'];pos=chk.anchor_position(d);q=turns[-1]['q']
    label=re.search(r'Back to the ([^:]+):',q,re.I)[1];table=label.replace(' ','_')
    sysmsg=run.MODES[slot]+BARE
    if arm=='array':
        sysmsg=run.MODES[slot]+' SQLite parameter :member_ids is a bound JSON array. Use json_each(:member_ids) to read it. '
    ctx=dict(schema=d['ddl'],available_relation=f'{table}({key} INTEGER): the member IDs of the {label} defined earlier in this dialogue.',
             earlier_questions=[t['q'] for t in turns[:-1]],current_request=q)
    if arm!='bare':
        ctx['entity_key']=dict(logical_type='entity identifier',sql_type='INTEGER',references=f'{p}.{key}',foreign_references=[f'{c}.{key}'])
    if arm not in ('bare','typed','array'):
        ctx['membership_example']=f'FROM {p} p WHERE p.{key} IN (SELECT {key} FROM {table})'
    if arm in ('state','values','array','stage','operator'):
        del ctx['earlier_questions']
        ctx['dialogue_state']=dict(referenced_list=label,defined_at=pos+1,definition=turns[pos]['q'],
                                  other_turns=[dict(turn=i+1,question=t['q']) for i,t in enumerate(turns[:-1]) if i!=pos])
    if arm in ('values','array','stage','operator'):
        result=run.execute(d['db'],0,root[slot])
        ids=[r[0] for r in result[1]] if result is not None and result[0]==1 and all(type(row[0])==int for row in result[1]) else None
        ctx['current_database_contents']=dict(member_ids=ids,status='available' if ids is not None else 'unavailable',
                                               binding='IDs shown are data from this database instance. Use the relation or parameter for a reusable query.')
    if arm=='array':
        del ctx['available_relation']
        ctx['parameter']={'name':':member_ids','sql_type':'JSON array','membership_example':f'FROM {p} p WHERE p.{key} IN (SELECT value FROM json_each(:member_ids))'}
    if arm=='stage':
        sysmsg+='In this single response first write MODE (membership filter, existence, aggregate, count or other) and your chosen fields, then write the SQL. '
    if arm=='operator':
        ctx['plan_grammar']=GRAMMAR;ctx['schema_roles']=dict(entity=p,event=c,event_measure=v)
        sysmsg=run.MODES[slot]+' '+INSTRUCTIONS
    else:sysmsg+=SQL_END
    return dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False),
                messages=[dict(role='system',content=sysmsg),dict(role='user',content=json.dumps(ctx))]),table

def generate(d,root,domain,slot,arm,client):
    prompt,table=context(d,slot,arm,root,domain);reply=model(prompt,slot,client)
    text=(reply['text'] or '').split('</think>')[-1]
    _,p,_,key,c,_,v,*_=domain
    mode=None;plan=None
    if arm=='operator':
        try:
            obj=json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
        except (ValueError,TypeError):obj={}
        mode=str(obj.get('mode','')).upper() if isinstance(obj,dict) else ''
        plan=obj.get('plan') if isinstance(obj,dict) else None
        s=compile_plan(plan,table,p,key,c,v) if mode=='PLAN' else None
        if s is None:
            mode='RAW' if mode=='RAW' else 'invalid'
            s=obj.get('sql','') if isinstance(obj,dict) else ''
        body=s if isinstance(s,str) else ''
    else:
        body=sql_text(text)
    if arm=='array':
        # Only substitute real, unquoted SQLite bind parameters.
        pattern=r"""'(?:''|[^'])*'|"(?:""|[^"])*"|--[^\n]*|/\*.*?\*/|:member_ids\b"""
        array=f'(SELECT json_group_array({key}) FROM {table})'
        body=re.sub(pattern,lambda m:array if m[0]==':member_ids' else m[0],body,flags=re.S)
    return dict(body=body,mode=mode,plan=plan,sql=bind(body,table,key,root[slot]),tokens=reply['usage']['completion_tokens'])

def main():
    for label,folder,domains in COHORTS:
        dest=HERE/(label+'.json')
        run.HERE=folder;run.execute.cache_clear()
        ds={d[0]:d for d in domains}
        fs=[x for x in chk.read(folder/'dialogues.json') if x['condition']=='far']
        vs={x['family']:x for x in chk.read(folder/'views.json') if x['condition']=='far'}
        history={(r['family'],r['turn']-1):r for r in chk.read(folder/'predictions.json') if r['condition']=='far' and r['arm']=='base'}
        docs=[]
        for d in fs:
            docs.append(('previous',d))
            if label=='third':
                for tier,t in new_questions(d,ds[d['db']]):
                    docs.append((tier,dict(d,turns=d['turns'][:-1]+[t])))
        out=[];jobs={}
        with httpx.Client(timeout=180,trust_env=False) as client,concurrent.futures.ThreadPoolExecutor(28) as workers:
            for tier,d in docs:
                f=d['family'];v=vs[f];pos=chk.anchor_position(d)
                root=history[f,pos]['sqls']
                rec=dict(family=f,tier=tier,db=d['db'],question=d['turns'][-1]['q'],gold=d['turns'][-1]['gold'],anchors=root,
                         prefix_correct=all(history[f,i]['y'] for i in range(len(d['turns'])-1)),variants={a:{} for a in ARMS})
                out.append(rec)
                for arm in ARMS:
                    slots=range(7) if arm in ('operator','bare') else [0]
                    for k in slots:
                        if arm=='bare' and tier=='previous':
                            rec['variants'][arm][k]=dict(sql=v['private']['sqls'][k],body=v['body'][k],mode=None)
                        else:
                            future=workers.submit(generate,d,root,ds[d['db']],k,arm,client);jobs[future]=rec,arm,k
            for fut in concurrent.futures.as_completed(jobs):
                r,a,k=jobs[fut];r['variants'][a][k]=fut.result()
        dest.write_text(json.dumps(out,indent=1))
        print(label,len(docs),len(jobs),flush=True)
if __name__=='__main__':main()
