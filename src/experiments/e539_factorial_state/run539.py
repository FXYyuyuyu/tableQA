"""Run three matched, causal four-chain rollouts with shared first-turn calls."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, build_opener, ProxyHandler

from drafts import answer_draft,relation_draft,schema,training_bank
from state import MODES,snapshot,route

CODE=Path(__file__).resolve().parent
HERE=Path(os.getenv('E539_RESULTS',CODE))
BASE=CODE.parent
REQUESTS=Path(os.getenv('E539_REQUESTS',HERE/'requests'))
SLOT_SYSTEM={
    'C00':'Construct both interfaces directly from the full user dialogue and schema.',
    'C10':'Verify or edit the target relation draft first. Construct the answer operation independently.',
    'C01':'Verify or edit the answer operation draft first. Construct the target relation independently.',
    'C11':'Verify and edit both drafts, checking their shared entity keys and grain before final SQL.',
}
SYSTEM="""Write one executable SQLite SELECT for the latest question. R is the target relation,
including its entities, join keys and Boolean scope. A is the answer operation, including
the exact output expressions, grain, aggregation, ordering and limits. Drafts may be incomplete
or incorrect. User wording takes precedence. Earlier observations describe attempted answers.
When adding output preserve any established expressions and member scope that the user still needs.
An ordering or filtering column is returned only when requested. Check joins for duplication.
Return exactly one line, starting with SQL: followed by the query. 
"""
OPENER=build_opener(ProxyHandler({}))

def load(path):
    return json.loads(path.read_text())

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False))
    tmp.replace(path)

def data(ds,panel_size):
    rows={}
    for r in load(BASE/f'e383_baseline_interface/pool_{ds}_scoped_values.json'):
        rows.setdefault(r['did'],[]).append({k:r[k] for k in ('q','db','tid')})
    if not panel_size:
        return rows,load(HERE/f'plan_{ds}.json')
    key=lambda did:hashlib.sha256(f'539/{ds}/{did}'.encode()).digest()
    used=set()
    for directory in ('e531_reconstructed','e533_receiver_holdout/donors','e536_reciprocal_messages/panel','e536_reciprocal_messages/enriched'):
        for did in load(BASE/directory/f'plan_{ds}.json'):
            used.add(rows[did][0]['db'])
    if HERE!=CODE:
        main=load(CODE/f'plan_{ds}.json')
        heldout={rows[did][0]['db'] for did in main}
        archive=load(BASE/f'e523_compact_roster/rows_full_{ds}.json')
        proxy=defaultdict(list)
        for r in archive:
            proxy[r['did']].append(r['arms']['P167']['slots'])
        prioritized={}
        for did in sorted(rows,key=key):
            dialog=rows[did]
            db=dialog[0]['db']
            if db in heldout or len(dialog)<3:
                continue
            score=0
            for tid in range(1,len(dialog)):
                old=[snapshot(ds,db,s) for s in proxy[did][tid-1]]
                # A fourth copy enters only this prospectivity screen. Every
                # enrolled dialogue is regenerated with four new solver roles.
                signals=route([*old,old[0]],dialog[tid]['q'],dialog[tid-1]['q'],tid)
                score+=any(signals)
            if score:
                previous=prioritized.get(db)
                if previous is None or score>previous[0]:
                    prioritized[db]=(score,did)
        ordered=sorted(prioritized.values(),key=lambda r:(-r[0],key(r[1])))
        return rows,[did for _,did in ordered[:panel_size]]
    picked={}
    # At least three turns, database-disjoint from the recent generation pilots.
    for did in sorted(rows,key=key):
        db=rows[did][0]['db']
        if db not in used and len(rows[did])>=3:
            picked.setdefault(db,did)
    return rows,list(picked.values())[:panel_size]

def send(ds,port,payload,slot):
    body=dict(model='Qwen3-8B',temperature=0,max_tokens=1400,
              chat_template_kwargs={'enable_thinking':False},
              messages=[dict(role='system',content=SYSTEM+SLOT_SYSTEM[slot]),
                        dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
    digest=hashlib.sha256(json.dumps([port,body],sort_keys=True).encode()).hexdigest()
    dst=REQUESTS/ds/f'{digest}.json'
    if not dst.exists():
        req=Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                    data=json.dumps(body,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        with OPENER.open(req,timeout=180) as response:
            result=json.load(response)
        text=result['choices'][0]['message']['content'] or ''
        m=re.search(r'^\s*SQL:\s*',text,re.I|re.M)
        sql=text[m.end():].strip() if m else text.strip()
        sql=re.sub(r'^\s*```(?:sql)?\s*|\s*```\s*$','',sql,flags=re.I).strip()
        if not re.match(r'^(?:SELECT|WITH)\b',sql,re.I):
            sql=''
        save(dst,dict(sql=sql,usage=result['usage'],finish=result['choices'][0]['finish_reason']))
    return dict(load(dst),request=digest)

def run(ds,arm):
    panel_size=int(os.getenv('PANEL_SIZE','24'))
    HERE.mkdir(parents=True,exist_ok=True)
    rows,ids=data(ds,panel_size if arm=='independent' else 0)
    assert ids
    if arm=='independent':
        save(HERE/f'plan_{ds}.json',ids)
    else:
        assert ids==load(HERE/f'plan_{ds}.json')
    out=HERE/'rollouts'/ds/arm
    out.mkdir(parents=True,exist_ok=True)
    (REQUESTS/ds).mkdir(parents=True,exist_ok=True)
    bank=training_bank(ds)
    def work(did):
        dst=out/f'{did}.json'
        if dst.exists():
            assert len(load(dst))==len(rows[did])
            return
        dialog=rows[did]
        db=dialog[0]['db']
        relations=schema(ds,db)
        trace=[]
        independent=load(HERE/'rollouts'/ds/'independent'/f'{did}.json') if arm!='independent' else None
        shared_started=False
        for tid,row in enumerate(dialog):
            current=row['q']
            previous=dialog[tid-1]['q'] if tid else ''
            old=[v['state'] for v in trace[-1]] if tid else [{}]*4
            edges=route(old,current,previous,tid) if tid else [[] for _ in MODES]
            if independent is not None and (not tid or not shared_started and not any(edges)):
                trace.append(independent[tid])
                continue
            shared_started |= any(edges)
            common=dict(schema=relations,prior_user_turns=[r['q'] for r in dialog[:tid]],current=current)
            relation=relation_draft(relations,current)
            operation=answer_draft(bank,db,current)
            turn=[]
            for k,(slot,interfaces) in enumerate(MODES.items()):
                payload=dict(common)
                if 'R' in interfaces:
                    payload['R_draft']=(old[k].get('R') or relation)
                if 'A' in interfaces:
                    local=old[k].get('A')
                    payload['A_draft']=(dict(local,source_tables=old[k]['R']['tables']) if local else operation)
                packets=edges[k] if arm!='independent' else []
                if packets:
                    payload['peer_observations']=[
                        {name:edge[name] for name in ('interface','operation','from_turn','quote','witness','fact')}
                        if arm=='fact' else {name:val for name,val in edge.items() if name!='sender'}
                        for edge in packets
                    ]
                item=send(ds,8017+(int(did)+k)%2,payload,slot)
                item.update(state=snapshot(ds,db,item['sql']),packets=packets,possible=edges[k])
                turn.append(item)
            trace.append(turn)
        save(dst,trace)
        return did
    with ThreadPoolExecutor(int(os.getenv('WORKERS','24'))) as pool:
        futures=[pool.submit(work,did) for did in ids]
        for i,f in enumerate(as_completed(futures),1):
            print(ds,arm,f.result(),i,'/',len(ids),flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
