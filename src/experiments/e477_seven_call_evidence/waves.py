"""Seven-slot comparison using the existing strict-budget independent core."""
import argparse
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from hashlib import sha256

import httpx
from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from e477_common import CORE, DATASETS, HERE, ROOT, WAVE, execute, panel, read, wave_gate, write

ARMS = ('blind', 'b', 'd')
LOCKS = [threading.Lock() for _ in range(97)]
CLAUSES = {'source': ('from', 'from_', 'joins'), 'filters': ('where',),
           'group': ('group','having'), 'order': ('order','limit','offset'),
           'projection': ('expressions','distinct')}


def tree(sql):
    try:
        nodes = parse(sql, read='sqlite')
    except (SqlglotError, ValueError):
        return None
    return nodes[0] if len(nodes) == 1 and isinstance(nodes[0], exp.Query) else None


def structure(sql):
    node = tree(sql)
    if not node:
        return {}
    return {key:[str(node.args[p])[:400] for p in fields if node.args.get(p)] for key,fields in CLAUSES.items()}


def difference(a,b):
    left,right=structure(a),structure(b)
    return {key:[left.get(key),right.get(key)] for key in CLAUSES if left.get(key)!=right.get(key)}


@lru_cache(maxsize=256)
def ddl(ds,db):
    path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as conn:
        return '\n'.join(sql for (sql,) in conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"))


def packet(ds,db,sql,votes=None):
    status,sig,sample=execute(ds,db,sql)
    data=dict(sql=sql,status=status,rows=len(sig[1]) if sig else None,sample=sample)
    if votes is not None:
        data['votes']=votes
    if sig:
        path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as conn:
            import time
            deadline=time.monotonic()+2
            conn.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
            try:
                cur=conn.execute(sql)
                data['columns']=[col[0] for col in cur.description][:12]
                data['sample']=[[None if x is None else str(x)[:64] for x in row[:12]]
                                for row in cur.fetchmany(3)]
            except sqlite3.Error:
                pass
    return data


def request(client, ds, did, slot, context, instruction):
    body=dict(model='Qwen3-8B',messages=[
        {'role':'system','content':'You translate the latest user question into a read-only SQLite query. Past predictions may be mistaken. Preserve only constraints supported by the user. '+instruction},
        {'role':'user','content':json.dumps(context,ensure_ascii=False)}],
        max_tokens=720,temperature=0,top_p=1,chat_template_kwargs={'enable_thinking':False})
    port=8017+(int(did)+slot)%2
    key=sha256(json.dumps([port,body],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    target=HERE/'waves_requests'/ds/(key+'.json')
    with LOCKS[int(key[:5],16)%len(LOCKS)]:
        if not target.exists():
            response=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body)
            response.raise_for_status()
            obj=response.json()
            assert obj['model']=='Qwen3-8B'
            write(target,dict(text=obj['choices'][0]['message']['content'] or '',
                              usage=obj['usage'],finish=obj['choices'][0]['finish_reason']))
    return key,read(target)['text']


def parse_sql(text):
    text=re.sub(r'^\s*```(?:sql)?\s*|\s*```\s*$','',text.strip(),flags=re.I)
    text=re.sub(r'^SQL:\s*','',text,flags=re.I)
    return text if tree(text) else ''


def decision(text, qs, offered, baseline):
    try:
        record=json.loads(text.strip())
        name=record['choice']
        quote=record['quote'].casefold().strip()
        clause=record['clause']
        choice=offered[name]['sql']
        if len(quote)>=4 and any(quote in q.casefold() for q in qs) and clause in difference(baseline,choice):
            return choice,record
    except (ValueError,KeyError,TypeError,AttributeError):
        pass
    return None,None


PLAIN = (
    'Independently resolve reference and membership from the user questions. Output one SQLite SELECT query with no prose.',
    'First determine the requested output fields, row population and grouping. Output only the final SQLite SELECT query.'
)
BOTH = (
    'Consider the competing queries and execution outputs. Compare which population and constraints match the question. Return only one SQLite SELECT query.',
    'Independently check the requested output fields, grouping and member boundaries against both proposals. Use the schema and user wording to resolve conflicts. Return one SQLite SELECT query.'
)
CHALLENGE = ('Inspect the consensus for a concrete mismatch in requested output fields, entity granularity, member boundaries or a carried filter. '
             'If you can identify a mismatch using the user wording and schema, give one revised SQLite SELECT. Otherwise copy proposal A. Return SQL only.')
RECOMBINE = ('Compare the shown SQL proposals, their population and output fields. Use explicit user wording, data and schema to combine valid components or recover a missing interpretation. '
             'Produce one best SQLite SELECT query, which may equal an existing proposal. Return SQL only.')
VERIFY = ('Pick the proposal that best matches all user requests. Execution samples are observations, and consensus votes alone are weak evidence. '
          'Return a JSON object with keys "choice", "quote", "clause". Choice is a displayed proposal key. Quote is one verbatim, decisive substring of a user question '
          'and clause is one of source, filters, group, order, projection. If you cannot justify a specific change, choose A and use an empty quote. Return JSON only.')


VERIFY_PROBE = ('Use the latest question as the deciding request. Earlier questions resolve references, and a new request can change the answer. '
                'Inspect all changed clauses of each option, including unchanged conditions the result must preserve. In each comparison, '
                'give no automatic credit for agreement with either displayed result or the vote count. An artificial instance demonstrates a difference between queries only. '
                'Choose the candidate whose output shape and target population match the latest request or choose A if uncertain. '
                'Return only JSON with keys choice, quote, and checked. quote is one exact substring of the latest question. '
                'checked is a list containing all changed categories for the chosen comparison: source, filters, group, order, projection.')


def probe_decision(text, q, offered, baseline, differences):
    try:
        obj=json.loads(text)
        option=obj['choice']
        query=offered[option]['sql']
        quote=obj['quote'].strip().casefold()
        relevant=differences.get(option)
        if relevant and len(quote)>=5 and quote in q.casefold() and set(obj['checked'])==set(relevant):
            return query,obj
    except (TypeError,ValueError,KeyError,AttributeError):
        pass
    return None,None


FIELD_GUIDANCE=('Resolve the latest user request independently. Derive what rows to include and each output field. '
                'Check the exact meaning of schema fields that match the requested attribute. A similarly named date, name, count, or rank '
                'may belong to another entity or business event. Inspect the available foreign keys when the requested field lives in a related table. '
                'The provided field hits are options to inspect. Return one SQLite SELECT query only.')


def work(ds, did, trace, meta, client, variant='waves'):
    probe=variant in ('probe','guided')
    dest=HERE/(variant+'_dialogs')/f'{ds}-{did}.json'
    if dest.exists():return
    db=trace['db']
    qs=[]
    active=('d',) if probe else ARMS
    history={a:[[],[]] for a in active}
    rows=[]
    for tid,turn in enumerate(trace['turns']):
        qs.append(meta[did,tid]['q'])
        base=[x['sql'] for x in turn['independent']]
        result={'independent':dict(sqls=base,keys=[],override=None)}
        gate,groups=wave_gate(ds,db,base)
        candidates={name:packet(ds,db,base[g[0]],len(g)) for name,g in zip(('A','B'),groups)} if tid else {}
        diff=difference(candidates['A']['sql'],candidates['B']['sql']) if 'B' in candidates else {}
        for arm in active:
            sqls=list(base)
            keys=[]
            override,reason=None,None
            if tid:
                is_d=arm=='d' and bool(candidates)
                show=arm=='b' and gate=='weak' and bool(candidates)
                scope=dict(schema=ddl(ds,db),user_questions=qs,previous_own_sql=history[arm][0][-4:])
                if is_d or show:
                    scope.update(proposals=candidates,structural_difference=diff)
                instruction=(CHALLENGE if gate=='strong' else RECOMBINE) if is_d else BOTH[0] if show else PLAIN[0]
                if variant=='guided' and is_d and gate=='strong':
                    from fields import matches
                    fields=matches(ds,db,qs[-1])
                    if fields:
                        scope.pop('proposals',None)
                        scope.pop('structural_difference',None)
                        scope['schema_field_hits']=fields
                        instruction=FIELD_GUIDANCE
                key,answer=request(client,ds,did,WAVE[0],scope,instruction)
                keys.append(key)
                sqls[WAVE[0]]=parse_sql(answer)
                scope=dict(schema=scope['schema'],user_questions=qs,previous_own_sql=history[arm][1][-4:])
                proposal=sqls[WAVE[0]]
                supported=bool(proposal) and execute(ds,db,proposal)[0] in ('ok','empty')
                if is_d:
                    offered=dict(candidates)
                    a=candidates['A']['sql']
                    if supported:
                        offered['C']=packet(ds,db,proposal)
                    diff_c=difference(a,proposal) if supported else {}
                    observed_difference=bool(diff_c) and execute(ds,db,a)[1]!=execute(ds,db,proposal)[1]
                    differences={k:difference(a,p['sql']) for k,p in offered.items() if k!='A'}
                    witnesses={}
                    if probe:
                        from probes import distinguish
                        for name in differences:
                            if differences[name]:
                                witnesses[name]=distinguish(db,a,offered[name]['sql'])
                    verify=gate!='strong' or observed_difference or bool(witnesses.get('C'))
                    if verify:
                        scope.update(proposals=offered,differences_from_a=differences)
                        if probe:
                            scope['artificial_instances_a_then_option']=witnesses
                        key,answer=request(client,ds,did,WAVE[1],scope,VERIFY_PROBE if probe else VERIFY)
                        chosen,reason=(probe_decision(answer,qs[-1],offered,a,differences) if probe
                                       else decision(answer,qs,offered,a))
                        if probe and chosen and not (witnesses.get(reason['choice']) or
                                execute(ds,db,a)[1]!=execute(ds,db,chosen)[1]):
                            chosen,reason=None,None
                        sqls[WAVE[1]]=chosen or a
                        if chosen and (gate!='strong' or reason['choice']=='C'):
                            override=chosen
                    else:
                        key,answer=request(client,ds,did,WAVE[1],scope,PLAIN[1])
                        sqls[WAVE[1]]=parse_sql(answer)
                else:
                    if show:
                        scope.update(proposals=candidates,structural_difference=diff)
                    key,answer=request(client,ds,did,WAVE[1],scope,BOTH[1] if show else PLAIN[1])
                    sqls[WAVE[1]]=parse_sql(answer)
                keys.append(key)
            for i,k in enumerate(WAVE):
                history[arm][i].append(sqls[k])
            result[arm]=dict(sqls=sqls,keys=keys,override=override,reason=reason)
        rows.append(dict(gate=gate,arms=result))
    write(dest,dict(did=did,db=db,turns=rows))
    print('DONE',ds,did,flush=True)


def main(ds,variant):
    (HERE/(variant+'_dialogs')).mkdir(exist_ok=True)
    (HERE/'waves_requests'/ds).mkdir(parents=True,exist_ok=True)
    meta={(r['did'],r['tid']):r for r in read(HERE.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
    with httpx.Client(timeout=180,trust_env=False) as client, ThreadPoolExecutor(18) as workers:
        list(workers.map(lambda item: work(ds,*item,meta,client,variant),panel(ds).items()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('--variant',choices=('waves','probe','guided'),default='waves')
    args=p.parse_args()
    main(args.dataset,args.variant)
