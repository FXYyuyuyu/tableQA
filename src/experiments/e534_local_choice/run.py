"""Prospective single-component decisions on archived private trajectories."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'e477_seven_call_evidence'))
from e477_components import bound, key, execute

PARTS = {'output': ('expressions', 'distinct'), 'qualification': ('where',),
         'ranking': ('order', 'limit', 'offset'), 'aggregation': ('group', 'having')}
SYSTEM = """Resolve a single disputed component of an answer to the latest dialogue question.
The options come from executable interpretations whose remaining query structure agrees.
Choose A or B only if the user's wording, including a clear reference to an earlier request,
justifies this distinction. Otherwise abstain. Historical observations describe hypotheses,
not ground truth. A database sample is not a user requirement. Preserve the previously requested
entity scope when refining. Return JSON with choice (A/B/abstain) and quote (exact words
from the current question supporting this distinction)."""
def read(p):
    return json.loads(p.read_text())

def shape(ds, db, sql):
    tree = bound(ds, db, sql)
    if tree is None:
        return None
    tree.set('expressions', [e.unalias() for e in tree.expressions])
    other = tree.copy()
    for names in PARTS.values():
        for k in names:
            other.set(k, [] if k == 'expressions' else None)
    return key(other), {axis: tuple(key(tree.args.get(k)) for k in names)
                        for axis,names in PARTS.items()}

def witness(ds,db,sql):
    status, sig, sample = execute(ds, db, sql)
    if sig is None:
        return None
    return dict(columns=sig[0], rows=len(sig[1]), examples=sample)

def prepare(ds, g, past):
    r, a = g
    db = r['db']
    base = a['chosen']
    core = shape(ds, db, base)
    obs = witness(ds, db, base) if core else None
    if not obs or not past:
        return
    options = {}
    for j,sql in enumerate(a['slots']):
        cand = shape(ds, db, sql)
        if cand is None or cand[0] != core[0]:
            continue
        axes = [k for k in PARTS if core[1][k] != cand[1][k]]
        if len(axes) != 1:
            continue
        axis = axes[0]
        value = cand[1][axis]
        alt = witness(ds,db,sql)
        if alt is not None:
            options.setdefault((axis,value),(sql,alt))
    if len(options)!=1:
        return
    (axis,value),(alt_sql,alt_obs)=next(iter(options.items()))
    ordered = [(base,core[1][axis],obs),(alt_sql,value,alt_obs)]
    digest = hashlib.sha256(f"{ds}/{db}/{r['did']}/{r['tid']}".encode()).digest()
    if digest[0]%2:
        ordered.reverse()
    question = r['q']
    blind=dict(dialogue=[v[0]['q'] for v in past], current_question=question,
               disputed_component=axis, options={k:v for k,(_,v,_) in zip('AB',ordered)})
    prior = {}
    for s in past[-1][1]['slots']:
        p = shape(ds,db,s)
        w = witness(ds,db,s) if p else None
        if w:
            item=dict(previous_component=p[1][axis],observation=w)
            prior[json.dumps(item,sort_keys=True)]=item
    rich=dict(blind,current_observations={k:w for k,(_,_,w) in zip('AB',ordered)},
              previous_turn_hypotheses=[prior[k] for k in sorted(prior)])
    return ordered,blind,rich

def decide(payload, port):
    body=dict(model='Qwen3-8B',temperature=0,max_tokens=150,
              chat_template_kwargs={'enable_thinking':False},response_format={'type':'json_object'},
              messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(payload))])
    digest=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    file=HERE/'requests'/f'{digest}.json'
    if not file.exists():
        req=Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                    data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=150) as res:
            raw=json.load(res)['choices'][0]['message']['content']
        file.write_text(json.dumps(raw))
    raw=read(file)
    try:
        out=json.loads(raw)
        quote=out['quote'].strip()
        if quote and quote.casefold() in payload['current_question'].casefold() and out['choice'] in ('A','B'):
            return out['choice']
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return 'abstain'

def run(ds,panel,confirmation=None):
    if panel=='native':
        rows=read(BASE/f'e523_compact_roster/rows_full_{ds}.json')
        arm='P167'
    else:
        folder='e532_conditional_receiver' if panel=='design' else 'e533_receiver_holdout'
        rows=read(BASE/f'{folder}/direct/rows_{ds}.json')
        arm='three'
    past=defaultdict(list)
    tasks=[]
    for r in rows:
        did=r['did']
        a=r['arms'][arm]
        tasks.append((r,a,prepare(ds,(r,a),past[did])))
        past[did].append((r,a))
    def work(item):
        r,a,task=item
        result=dict(did=r['did'],tid=r['tid'],db=r['db'],trigger=bool(task),
                    base=a['label']['ts'])
        if not task:
            return dict(result,menu=result['base'],peer=result['base'])
        opts,blind,rich=task
        result['axis']=blind['disputed_component']
        labels=dict(zip(a['slots'],a['ok']))
        labels[a['chosen']]=result['base']
        for name,payload in [('menu',blind),('peer',rich)]:
            choice=decide(payload,8017+int(r['did'])%2)
            sql=a['chosen'] if choice=='abstain' else opts['AB'.index(choice)][0]
            if confirmation and sql != a['chosen']:
                reverse=dict(payload, options={'A':payload['options']['B'],'B':payload['options']['A']})
                if 'current_observations' in payload:
                    observations=payload['current_observations']
                    reverse['current_observations']={'A':observations['B'],'B':observations['A']}
                reply=decide(reverse,8017+int(r['did'])%2)
                result[name+'_confirmed']=reply=={'A':'B','B':'A'}[choice]
                if not result[name+'_confirmed']:
                    sql=a['chosen']
            result[name]=labels[sql]
            result[name+'_choice']=choice
            result[name+'_changed']=sql!=a['chosen']
        return result
    print(ds,panel,'triggers',sum(bool(t[2]) for t in tasks),flush=True)
    with ThreadPoolExecutor(12) as pool:
        out=list(pool.map(work,tasks))
    folder=HERE/'confirmation' if confirmation else HERE
    folder.mkdir(exist_ok=True)
    (folder/f'{panel}_{ds}.json').write_text(json.dumps(out,indent=1))

if __name__=='__main__':
    (HERE/'requests').mkdir(exist_ok=True)
    run(*sys.argv[1:])
