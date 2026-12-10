from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e438_rowset_generation'))
import generate as gen
from sqlglot import exp
MODES={'direct':'Answer the final question with one SQLite query.',
       'order':'Build the relation in logical evaluation order: sources and join keys, row filters, grouping, group filters, requested projection, ordering and limit. Return the resulting SQLite query.',
       'relation':'Identify the required intermediate relation and what one row represents. If the user asks about members of previously displayed values, form that value relation and test membership from the requested outer population. If the user filters or ranks groups, compute the aggregate at its proper grain before the outer filter or rank. Use a subquery or CTE when it is needed. For simple queries use a direct SELECT.'}
TRIGGER=re.compile(r'\b(each|per|those|these|among|average|most|least|more than|fewer than|highest|lowest|without|both)\b',re.I)

def views(meta):
    names=meta['table_names_original']
    cols=meta['column_names_original']
    pk=set(meta['primary_keys'])
    keys={i:[] for i in range(len(names))}
    for i,j in meta['foreign_keys']:
        owner,x=cols[i]; ref,y=cols[j]
        keys[owner].append((x,names[ref],y))
    out={'ddl':[],'compact':[]}
    for i,t in enumerate(names):
        fs=[(c,meta['column_types'][k],k in pk) for k,(idx,c) in enumerate(cols) if idx==i]
        quote=lambda s:'"'+s.replace('"','""')+'"'
        ddl=[quote(c)+' '+typ for c,typ,_ in fs]
        keycols=[c for c,_,b in fs if b]
        if keycols: ddl.append('PRIMARY KEY ('+', '.join(map(quote,keycols))+')')
        ddl += [f'FOREIGN KEY ({quote(c)}) REFERENCES {quote(u)} ({quote(v)})' for c,u,v in keys[i]]
        out['ddl'].append('CREATE TABLE '+quote(t)+' ('+', '.join(ddl)+');')
        out['compact'].append(t+' | '+', '.join(c+' '+typ+(' [PK]' if b else '') for c,typ,b in fs)
                              +' | '+', '.join(f'{x} -> {y}.{z}' for x,y,z in keys[i]))
    return {k:'\n'.join(v) for k,v in out.items()}

def run(ds,d,schemas):
    dest=HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dest.exists():return
    path=gen.ROOT/'data'/ds/'database'/d['db']/(d['db']+'.sqlite')
    out=[]
    for j,q in enumerate(d['qs']):
        arms={}
        for mode,prompt in MODES.items():
            for view,header in schemas.items():
                arm=mode+'_'+view
                prev=out[-1]['arms'][arm]['sql'] if j else ''
                system=prompt+' Use the earlier user questions and your previous prediction to resolve the current question. Output only the complete SQL, on one line, beginning with SELECT or WITH.'
                body=header+'\nEarlier questions: '+str(d['qs'][:j])+'\nPrevious predicted SQL: '+(prev or '(none)')+'\nCurrent: '+q
                key,response=gen.request('slot',[dict(role='system',content=system),dict(role='user',content=body)],640,8017+int(d['did'])%2,HERE)
                raw=response['text'].strip()
                sql=gen.structured_postprocess(raw,str(path)) if response['finish']=='stop' else ''
                sql=gen.snap_literals(sql,gen.build_value_map(str(path)))
                arms[arm]=dict(sql=sql,request=key,prev=prev)
        out.append(dict(did=d['did'],db=d['db'],tid=j,q=q,arms=arms))
    gen.write(dest,out)

def main():
    for f in ('requests','dialogs'): (HERE/f).mkdir(exist_ok=True)
    for ds in gen.RUNS:
        import json
        docs=[dict(did=d['did'],db=d['db'],qs=[t['arms']['independent']['chains'][1]['question'] for t in d['turns']]) for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())]
        ranked=sorted(docs,key=lambda d:gen.digest(['e447',ds,d['did']]))
        selected=[];counts=Counter()
        for priority,cap in ((True,24),(False,48)):
            for d in ranked:
                if len(selected)==cap:break
                if d in selected or counts[d['db']]>=2 or priority and not any(TRIGGER.search(q) for q in d['qs'][1:]):continue
                counts[d['db']]+=1;selected.append(d)
        gen.write(HERE/f'panel_mirror_{ds}.json',selected)
        schemas={m['db_id']:views(m) for m in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        with ThreadPoolExecutor(24) as pool:list(pool.map(lambda d:run(ds,d,schemas[d['db']]),selected))
        print(ds,len(selected),flush=True)
if __name__=='__main__':main()
