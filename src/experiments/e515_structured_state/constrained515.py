"""Schema-constrained decoding of the exact same plan and fallback SQL response."""
import concurrent.futures,json,sys
import httpx
import run515 as e
from plan515 import compile_plan,GRAMMAR,FIELDS
from views513 import bind
DSL=dict(type='object',additionalProperties=False,required=list(GRAMMAR),properties={
    'scope':dict(type='string',enum=GRAMMAR['scope']),'grain':dict(type='string',enum=GRAMMAR['grain']),
    'event_filter':dict(type='string',enum=GRAMMAR['event_filter']),
    'year':dict(anyOf=[dict(type='integer'),dict(type='null')]),
    'outputs':dict(type='array',minItems=1,maxItems=5,items=dict(type='string',enum=list(FIELDS)))})
SCHEMA=dict(type='object',additionalProperties=False,required=['mode','plan','sql'],properties={
    'mode':dict(type='string',enum=['PLAN','RAW']),'plan':dict(anyOf=[DSL,dict(type='null')]),'sql':dict(type='string')})

def constrained(d,root,domain,slot,client):
    payload,table=e.context(d,slot,'operator',root,domain)
    payload['response_format']=dict(type='json_schema',json_schema=dict(name='entity_activity',strict=True,schema=SCHEMA))
    reply=e.model(payload,slot,client)
    try:obj=json.loads(reply['text'] or '')
    except ValueError:obj={}
    _,parent,_,key,child,_,value,*_=domain
    plan=obj.get('plan');mode=obj.get('mode')
    body=compile_plan(plan,table,parent,key,child,value) if mode=='PLAN' else None
    if body is None:
        mode='RAW' if mode=='RAW' else 'invalid'
        body=obj.get('sql','')
    return dict(body=body,mode=mode,plan=plan,sql=bind(body,table,key,root[slot]),tokens=reply['usage']['completion_tokens'])

def main():
    for label,folder,domains in e.COHORTS:
        out={}
        e.run.HERE=folder;e.run.execute.cache_clear()
        ds={x[0]:x for x in domains}
        docs=[x for x in e.chk.read(folder/'dialogues.json') if x['condition']=='far']
        history={(x['family'],x['turn']-1):x['sqls'] for x in e.chk.read(folder/'predictions.json') if x['arm']=='base' and x['condition']=='far'}
        jobs={}
        with httpx.Client(timeout=180,trust_env=False) as client,concurrent.futures.ThreadPoolExecutor(22) as pool:
            for d in docs:
                f=d['family'];domain=ds[d['db']];root=history[f,e.chk.anchor_position(d)]
                queries=[('previous',d)]
                if label=='third':queries.extend((tier,dict(d,turns=d['turns'][:-1]+[t])) for tier,t in e.new_questions(d,domain))
                for tier,doc in queries:
                    key=f+'|'+tier;out[key]={}
                    for k in range(7):
                        jobs[pool.submit(constrained,doc,root,domain,k,client)]=key,k
            for fut in concurrent.futures.as_completed(jobs):
                key,k=jobs[fut];out[key][k]=fut.result()
        (e.HERE/('schema_'+label+'.json')).write_text(json.dumps(out,indent=1))
        print(label,len(jobs),flush=True)
if __name__=='__main__':main()
