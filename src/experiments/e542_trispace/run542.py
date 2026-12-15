"""Three-call I/E → L prototype with matched private and peer rollouts."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.request import Request,build_opener,ProxyHandler

from units import HERE,EXPS,execute,intent_units,extensional_units,logical_units,observations,packets
sys.path.insert(0,str(EXPS/'e539_factorial_state'))
from drafts import schema,relation_draft

ARMS=('private','history','current','hybrid')
ROLES={
 'I': 'Resolve the user utterances into the referent, changes to prior intent, and exact requested display. Use your private intent memory and user wording. Never read a prior SQL draft. Produce at most three locally useful claims with exact quoted evidence.',
 'E': 'Ground entities and requested records in physical keys, related tables and instance history. Use the schema and field/value observations to distinguish entity identity from displayed attributes. A query result cannot decide user intent. Do not output claims; the program derives database-verifiable facts from your SQL.',
 'L': 'Edit your own most recent query logically. Identify what to retain, add, replace, or remove. Check the row grain and joins before preserving a previous grouping. For each useful peer claim, record how it changes a specific part of your own plan. Treat peers as hypotheses and independently generate a complete SQL.'
}
SYSTEM="""Solve the latest user request with one executable SQLite SELECT. User utterances, including explicit
corrections, define the requested answer. Do not copy an earlier query when the request changes.
Keep only needed columns in SELECT. A ranking or filter column is not required in SELECT merely for that role.
For counts distinguish entities from their joined records. For a new topic start over.
Return JSON with fields sql (one SELECT string), state (a brief private description), claims (list), consumed (list).
An I claim is {key, value, operation, quote, turn}. Allowed keys: target,reference,scope,relation,projection,grain,order,transition.
Operations: preserve,replace,add,remove,specify. Quote exactly from a user turn. Turns start at 0.
A consumption entry is {id, action, component}. Actions: supplement,reinforce,correct,hypothesize,reject.
Record only given IDs. If no units were used or evaluated, consumed is empty.
"""
# The same complete synthetic examples are visible to all roles and all arms.
EXAMPLES=[
 dict(schema='event(id PK, title, city); attendance(event_id FK, person_id)',
      prior=['Which events happened in Rome?'],latest='Also display the title of those events.',
      solution="SELECT id, title FROM event WHERE city = 'Rome'"),
 dict(schema='employee(id PK, name, dept_id FK); department(id PK, label); project(employee_id FK, title)',
      prior=['For the engineering department show the employees.'],latest='How many of those employees have a project?',
      solution="SELECT COUNT(DISTINCT e.id) FROM employee AS e JOIN department AS d ON d.id = e.dept_id JOIN project AS p ON p.employee_id = e.id WHERE d.label = 'engineering'")
]
OPENER=build_opener(ProxyHandler({}))

def read(path):
    return json.loads(path.read_text())
def write(path,body):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(body,ensure_ascii=False))
    tmp.replace(path)

def panel(ds,size):
    meta=read(EXPS/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    data=defaultdict(list)
    for r in meta:
        data[r['did']].append({k:r[k] for k in ('q','tid','db')})
    recent=read(EXPS/f'e540_history_branch/frozen_{ds}.json')
    avoid={item['db'] for item in recent['pilot'].values()}|{'debate'}
    for path in [EXPS/'e539_factorial_state'/f'plan_{ds}.json',EXPS/'e539_factorial_state/enriched'/f'plan_{ds}.json']:
        avoid.update(data[d][0]['db'] for d in read(path))
    rank=lambda did:hashlib.sha256(f'542/p0/v1/{ds}/{did}'.encode()).digest()
    seen=set()
    ids=[]
    for did in sorted(data,key=rank):
        db=data[did][0]['db']
        if db in avoid or db in seen or len(data[did])<2:
            continue
        ids.append(did)
        seen.add(db)
        if len(ids)==size:break
    return data,ids

def send(ds,did,role,content):
    endpoint=8017+(int(did)+list(ROLES).index(role))%2
    body=dict(model='Qwen3-8B',temperature=0,max_tokens=1900,
              response_format={'type':'json_object'},chat_template_kwargs={'enable_thinking':False},
              messages=[dict(role='system',content=SYSTEM+'\n'+ROLES[role]),
                        dict(role='user',content=json.dumps(content,ensure_ascii=False))])
    token=hashlib.sha256(json.dumps([endpoint,body],sort_keys=True).encode()).hexdigest()
    path=HERE/'requests'/ds/f'{token}.json'
    if not path.exists():
        req=Request(f'http://127.0.0.1:{endpoint}/v1/chat/completions',
                    data=json.dumps(body,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        for attempt in range(2):
            try:
                with OPENER.open(req,timeout=150) as res:
                    reply=json.load(res)
                break
            except (URLError,TimeoutError):
                if attempt==1:raise
        item=reply['choices'][0]
        write(path,dict(text=item['message']['content'] or '',usage=reply['usage'],finish=item['finish_reason']))
    answer=read(path)
    try:
        obj=json.loads(answer['text'])
    except json.JSONDecodeError:
        obj={}
    if not isinstance(obj,dict):
        obj={}
    sql=obj.get('sql')
    if not isinstance(sql,str) or not re.match(r'^\s*(?:SELECT|WITH)\b',sql,re.I):
        sql=''
    state=obj.get('state')
    valid_ids={x['id'] for x in content.get('peer_units',[])}
    events=obj.get('consumed',[])
    events=events if isinstance(events,list) else []
    accepted=[x for x in events if isinstance(x,dict) and isinstance(x.get('id'),str) and x['id'] in valid_ids and
              x.get('action') in ('supplement','reinforce','correct','hypothesize','reject')]
    consumed=accepted if len(accepted)<=8 else accepted[:8]
    return dict(sql=sql,request=token,state=state[:580] if isinstance(state,str) else '',
                claims=obj.get('claims',[]),consumed=consumed,usage=answer['usage'],finish=answer['finish'])

def run(ds):
    data,ids=panel(ds,int(os.getenv('PANEL_SIZE','16')))
    assert ids
    plan=HERE/f'plan_{ds}.json'
    if plan.exists():
        assert read(plan)==ids
    else:
        write(plan,ids)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    out=HERE/'rollouts'/ds
    out.mkdir(parents=True,exist_ok=True)
    def dialogue(did):
        path=out/f'{did}.json'
        if path.exists():
            assert len(read(path))==len(data[did])
            return
        db=data[did][0]['db']
        questions=[r['q'] for r in data[did]]
        relations=schema(ds,db)
        history=[]
        for turn,q in enumerate(questions):
            prior=history[-1] if history else None
            common=dict(schema=relations,examples=EXAMPLES,prior_user_turns=questions[:turn],
                        current_user_turn=q,turn=turn)
            i=send(ds,did,'I',dict(common,private_intent=prior['I']['state'] if prior else ''))
            i['units']=intent_units(i,questions,turn)
            e=send(ds,did,'E',dict(common,private_instance=prior['E']['units'] if prior else [],
                                 current_key_paths=relation_draft(relations,q)))
            e['units']=extensional_units(ds,db,e['sql'],questions,turn)
            neutral_probes=observations(ds,db,[i['sql'],e['sql']])
            # Every compared consumer sees the same database probe results.
            # Linked, quoted semantic claims differ between arms.
            previous=[*prior['I']['units'],*prior['E']['units']] if prior else []
            current=[*i['units'],*e['units']]
            consumer={}
            for arm in ARMS:
                local=prior['L'][arm] if prior else {}
                items=packets(current,previous,q,arm)
                l=send(ds,did,'L',dict(common,private_sql=local.get('sql',''),private_state=local.get('state',''),
                                      database_probes=neutral_probes,peer_units=items))
                l['units']=logical_units(ds,db,l['sql'],questions,turn)
                l['received']=items
                consumer[arm]=l
            history.append(dict(I=i,E=e,L=consumer,probes=neutral_probes))
        write(path,history)
        return did
    with ThreadPoolExecutor(int(os.getenv('WORKERS','18'))) as pool:
        fs=[pool.submit(dialogue,did) for did in ids]
        for k,job in enumerate(as_completed(fs),1):
            print(ds,job.result(),k,len(ids),flush=True)

if __name__=='__main__':
    run(sys.argv[1])
