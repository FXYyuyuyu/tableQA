"""Blind transition classification followed by cross-chain lookup of a retained component."""
import hashlib
import json
import sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e534_local_choice'))
from run import read,shape,witness,PARTS

SYSTEM="""Read the conversation and identify whether the latest request clearly edits the previous answer
while preserving the specified component of its query. Output KEEP only if that component needs the
same actual fields, operators, values, and multiplicity as before. A new question about the same
table is insufficient. A request for new fields changes output. Filtering a previous list while keeping
its columns can preserve output. Changes to the population can change which filters apply.
If the latest request explicitly changes the component or does not clearly depend on the previous
answer, output UNKNOWN. Reply with one word."""
def keep(axis,questions,did):
    body=dict(model='Qwen3-8B',temperature=0,max_tokens=8,chat_template_kwargs={'enable_thinking':False},
              messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(dict(
                  previous_questions=questions[:-1],latest_request=questions[-1],component=axis)))])
    name=hashlib.sha256(json.dumps(body).encode()).hexdigest()
    p=HERE/'requests'/f'{name}.json'
    if not p.exists():
        req=Request(f'http://127.0.0.1:{8017+int(did)%2}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with build_opener(ProxyHandler({})).open(req,timeout=120) as res:
            raw=json.load(res)['choices'][0]['message']['content']
        p.write_text(json.dumps(raw))
    return read(p).strip().upper()=='KEEP'

def plans(ds,rows,arm):
    past=defaultdict(list)
    for r in rows:
        did,db=r['did'],r['db']
        a=r['arms'][arm]
        prev=past[did][-1] if past[did] else None
        past[did].append((r,a))
        result=dict(did=did,tid=r['tid'],db=db,base=a['label']['ts'])
        if prev:
            base=shape(ds,db,a['chosen'])
            options=defaultdict(dict)
            for sql,ts in zip(a['slots'],a['ok']):
                cand=shape(ds,db,sql)
                if base and cand and base[0]==cand[0] and witness(ds,db,sql):
                    axes=[k for k in PARTS if cand[1][k]!=base[1][k]]
                    if len(axes)==1:
                        options[axes[0]].setdefault(cand[1][axes[0]],(sql,ts))
            if len(options)==1:
                axis,other=next(iter(options.items()))
                prev_a=prev[1]
                def prior(s):
                    tree=shape(ds,db,s)
                    if tree and witness(ds,db,s):
                        v=tree[1][axis]
                        if any(v):
                            return v
                anchor=prior(prev_a['chosen'])
                values=[prior(s) for s in prev_a['slots']]
                own=other.get(anchor)
                # Extend memory only when the public answer matches neither side.
                # Conflicting prior hypotheses at a current option cause abstention.
                supported={v for v in values if v in other or v==base[1][axis]}
                peer=own
                if not own and anchor!=base[1][axis] and len(supported)==1:
                    peer=other.get(next(iter(supported)))
                if own or peer:
                    qs=[t[0]['q'] for t in past[did]]
                    yield result,(axis,qs,own,peer)
                    continue
        yield result,None

def run(ds,panel):
    base=HERE.parent
    arm='three'
    if panel=='native':
        rows=read(base/f'e523_compact_roster/rows_full_{ds}.json')
        arm='P167'
    else:
        tag='e532_conditional_receiver' if panel=='design' else 'e533_receiver_holdout'
        rows=read(base/f'{tag}/direct/rows_{ds}.json')
    def work(item):
        result,task=item
        result.update(anchor=result['base'],peer=result['base'],lookup=bool(task))
        if task:
            axis,qs,own,peer=task
            result.update(axis=axis,extra=bool(peer and not own),keep=keep(axis,qs,result['did']))
            if result['keep']:
                if own:result['anchor']=own[1]
                if peer:result['peer']=peer[1]
        return result
    jobs=list(plans(ds,rows,arm))
    with ThreadPoolExecutor(12) as pool:
        output=list(pool.map(work,jobs))
    (HERE/f'{panel}_{ds}.json').write_text(json.dumps(output,indent=1))
    im=defaultdict(list)
    for r in output:im[r['did']].append(r)
    pairs=lambda data,a,b:(sum(r[a] and not r[b] for r in data),sum(r[b] and not r[a] for r in data))
    ims=[{k:all(r[k] for r in group) for k in ('base','anchor','peer')} for group in im.values()]
    print(panel,ds,'lookup/keep/peer-only/peer-only keep',
          [sum(r.get(k,False) for r in output) for k in ('lookup','keep','extra')],
          sum(r.get('extra') and r.get('keep') or 0 for r in output),
          'IM counts',[sum(r[k] for r in ims) for k in ('base','anchor','peer')],
          'QM,IM vs anchor',pairs(output,'peer','anchor'),pairs(ims,'peer','anchor'),
          'QM,IM vs base',pairs(output,'peer','base'),pairs(ims,'peer','base'),flush=True)
if __name__=='__main__':
    (HERE/'requests').mkdir(exist_ok=True)
    run(*sys.argv[1:])
