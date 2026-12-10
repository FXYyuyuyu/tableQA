from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e442_evidence_delta'))
import study as prev
from evidence import Schema,make_delta,render
gen=prev.gen

PLAN="""Resolve the final turn using only the users' questions. Consider a reading that continues a previous population and one that changes entity, scope or restriction. Decide from the text which is licensed, or abstain. Write two short competing readings, not SQL. Respond with one JSON object: {"continue_reading":"...","other_reading":"...","choice":"continue|other|unclear","antecedent":number of a prior turn or 0 for an independent request,"prior_quote":"exact words of that prior turn or empty","current_quote":"exact words of the last user turn"}. Each reading must be a standalone question, retaining the requested attributes and quantifier. Never invent database values."""
MATCH='\nQuestion resolution from user wording (optional and fallible): '


def norm(s):
    return ' '.join(re.findall(r"[\w']+",s.casefold()))


def pairs(ds,raw):
    ids=gen.read(EXPS/gen.MIRRORS[ds])
    nonempty=[i for i,d in enumerate(raw) if d['interaction']]
    skip={nonempty[i] for i in ids}
    for loc,file in [(f,'panel') for f in ('e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata','e436_display_history','e437_sort_contract')]+[
            ('e438_rowset_generation','panel_fresh'),('e440_list_memory/confirmation','panel_confirm'),('e441_typed_list/dialogue_confirmation','panel_confirm')]:
        skip.update(d['did'] for d in gen.read(EXPS/loc/f'{file}_{ds}.json'))
    if ds=='cosql':
        skip.update(d['did'] for d in gen.read(EXPS/'e438_rowset_generation/panel_motivation_cosql.json'))
    for p in gen.read(EXPS/'e415_paired_scope'/f'pairs_{ds}.json'):
        skip.update(i for i,_ in p['ends'])
    groups=defaultdict(list)
    for i,d in enumerate(raw):
        if i in skip:
            continue
        qs=[t['utterance'] for t in d['interaction']]
        for j,q in enumerate(qs[1:],1):
            if norm(q) and 'left the chat' not in norm(q):
                groups[d['database_id'],norm(q)].append((i,j,norm(qs[j-1])))
    occupied=set()
    out=[]
    counts=Counter()
    for (db,q),candidates in sorted(groups.items(),key=lambda p:gen.digest(['e444-group',ds,p[0]])):
        if counts[db]>=3:
            continue
        options=[(a[:2],b[:2]) for a,b in itertools.combinations(candidates,2) if a[0]!=b[0] and a[2]!=b[2] and not {a[0],b[0]}&occupied]
        if options:
            ends=min(options,key=lambda x:gen.digest(['e444-ends',ds,db,q,x]))
            occupied.update(i for i,j in ends)
            out.append(dict(db=db,q=q,ends=ends))
            counts[db]+=1
    return out


def resolved(qs,port):
    msgs=[dict(role='system',content=PLAN),dict(role='user',content='\n'.join(f'{i}. {q}' for i,q in enumerate(qs,1)))]
    key,p=gen.request('resolve',msgs,256,port,HERE)
    try:
        o=json.loads(p['text']) if p['finish']=='stop' else None
    except ValueError:
        o=None
    if not isinstance(o,dict) or o.get('choice') not in ('continue','other'):
        return key,None
    turn=o.get('antecedent')
    quote=o.get('prior_quote')
    curr=o.get('current_quote')
    reading=o.get(o['choice']+'_reading')
    if type(turn)!=int or not 0<=turn<len(qs) or not isinstance(quote,str) or not isinstance(curr,str) or not curr.strip() or curr not in qs[-1]:
        return key,None
    if turn==0 and (quote or o['choice']=='continue') or turn and (not quote.strip() or quote not in qs[turn-1]):
        return key,None
    if not isinstance(reading,str) or not reading.strip():
        return key,None
    return key,dict(reading=reading,source_turn=turn,source_quote=quote,current_quote=curr)


def request(kind,msgs,budget,port):
    body=dict(model='Qwen3-8B',messages=msgs,temperature=0,top_p=1,max_tokens=budget,chat_template_kwargs=dict(enable_thinking=False))
    key=gen.digest([kind,body])
    for folder in [*prev.ORIGINALS,prev.HERE/'requests']:
        path=folder/(key+'.json')
        if path.exists():
            p=gen.read(path)
            assert p['body']==body
            return key,p
    return gen.request(kind,msgs,budget,port,HERE)


def run(job):
    ds,i,j,db,qs,cfg,prompter,tok,schema=job
    dest=HERE/'dialogs'/f'{ds}-{i}-{j}.json'
    if dest.exists():
        return
    state=gen.DialogueState(str(i),db)
    port=8017+i%2
    def generate(s,q,note):
        s._fb_note=note
        llm=gen.P3Client(tok,port,request)
        ans=gen.edit(cfg,llm,prompter,s,db,q,None)
        sql=gen.snap_literals(gen.structured_postprocess(ans,str(schema.database)),gen.build_value_map(str(schema.database)))
        return dict(request=llm.ids[0],sql=sql)
    history=[]
    prefix=[]
    for k,q in enumerate(qs[:-1]):
        a=generate(state,q,'')
        prefix.append(a)
        state.commit(k,q,a['sql'],a['sql'])
        history.append(make_delta(schema,q,a['sql'],[],k+1))
    curr=qs[-1]
    key,meaning=resolved(qs,port)
    note=render(history,curr,'own')
    def add(x):
        return note+MATCH+(json.dumps(x,ensure_ascii=False) if x else 'unresolved')+'\n\n'
    arms=dict(blind=generate(gen.DialogueState(str(i),db),curr,''),plain=generate(state,curr,''),
              own=generate(state,curr,note),matched=generate(state,curr,add(None)),resolved=generate(state,curr,add(meaning)))
    gen.write(dest,dict(did=i,tid=j,db=db,questions=qs,prefix=prefix,plan=key,meaning=meaning,arms=arms))

def main():
    for f in ('dialogs','requests'):
        (HERE/f).mkdir(exist_ok=True)
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        raw=gen.read(gen.ROOT/'data'/ds/'train.json')
        panel=pairs(ds,raw)
        gen.write(HERE/f'pairs_{ds}.json',panel)
        schemas={m['db_id']:Schema(m,gen.ROOT/'data'/ds/'database'/m['db_id']/(m['db_id']+'.sqlite')) for m in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[ds]/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        jobs=[(ds,i,j,p['db'],[t['utterance'] for t in raw[i]['interaction'][:j+1]],cfg,prompter,tok,schemas[p['db']]) for p in panel for i,j in p['ends']]
        with ThreadPoolExecutor(16) as workers:
            list(workers.map(run,jobs))
        print(ds,len(panel),len({p['db'] for p in panel}),flush=True)

if __name__=='__main__':
    main()
