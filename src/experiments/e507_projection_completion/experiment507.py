"""Six private Qwen slots plus one blind projection completion, draft revision or direct answer."""
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e504_*'))))
from exchange import BASE, ddl, generated_signature, query, read, sig, summarize
from reverse import base_slots, sources
from build import components, exp, sqlglot

ARMS=('direct','draft','hole')
SLOTS=(0,1,2,4,5,6)

def winner(groups):
    votes=Counter(g for g in groups if g is not None)
    if votes:
        return next(i for i,g in enumerate(groups) if g is not None and votes[g]==max(votes.values()))

def skeleton(ds,db,sql):
    comp=components(ds,db,sql)
    if not comp or len(comp[0])!=1:
        return
    tree=sqlglot.parse_one(sql,read='sqlite')
    if not isinstance(tree,exp.Select) or tree.args.get('into'):
        return
    tree.set('distinct',None)
    tree.set('expressions',[exp.column('__OUTPUT__')])
    return comp,tree.sql(dialect='sqlite')

def run(ds,split,history='sql'):
    _,base,pool,meta=sources(ds,split)
    fs=read(BASE/f'features_{split}_{ds}.json')
    slots=list(base_slots(ds,split,fs))
    ranked=sorted((i for i,f in enumerate(fs) if f['tid']), key=lambda i:hashlib.sha256(f'507 {split} {ds} {i}'.encode()).digest())
    panel={};dialogs=set()
    for i in ranked:
        r=fs[i];db=r['db']
        if r['did'] in dialogs:continue
        sqls=[pool[i]['sqls'][j] for j in SLOTS]
        groups=[sig(ds,db,s) for s in sqls]
        lead=winner(groups)
        if lead is None:continue
        first=skeleton(ds,db,sqls[lead])
        if not first:continue
        for j,s in enumerate(sqls):
            if groups[j] is None or groups[j]==groups[lead]:continue
            other=skeleton(ds,db,s)
            if other and first[0][1:]==other[0][1:] and first[0][0]!=other[0][0]:
                panel[i]=(sqls[lead],first[1],groups)
                dialogs.add(r['did'])
                break
        if len(panel)==32:break
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    req=[(i,a) for i in panel for a in ARMS]
    def generate(item):
        i,a=item;r=fs[i];db=r['db'];t=r['tid'];p=slots[i-1]
        assert fs[i-t]['did']==r['did'] and fs[i-t]['tid']==0
        ctx=dict(schema=ddl(ds,db),earlier_questions=[m['q'] for m in meta[i-t:i]],previous_sql=base[i-1]['sql'] if p is None else pool[i-1]['sqls'][p],current_request=meta[i]['q'])
        if history=='questions':ctx.pop('previous_sql')
        if a!='direct':ctx['provisional_query']=panel[i][0 if a=='draft' else 1]
        sysmsg='Write one complete SQLite query in a fenced sql block. Determine the requested output expressions, their order and whether to remove duplicates from the dialogue. If a provisional query is supplied, review it, filling any __OUTPUT__ placeholder. You may revise any clause when required.'
        body=dict(model='Qwen3-8B',messages=[dict(role='system',content=sysmsg),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
        return query(body,8017+int(r['did'])%2,cache,client)[1]['sql']
    with httpx.Client(trust_env=False,timeout=180) as client, concurrent.futures.ThreadPoolExecutor(12) as ex:
        raw=list(ex.map(generate,req))
    pref=f'{split}_{ds}'+('_questions' if history=='questions' else '')
    path=HERE/f'raw_{pref}.json'
    path.write_text(json.dumps([(s,fs[i]['db']) for (i,a),s in zip(req,raw)]))
    subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(path),ds],check=True)
    fixed=read(path.with_suffix('.fixed'))
    jobs=[(split,ds,fs[i]['db'],s,meta[i]['gold']) for (i,a),s in zip(req,fixed)]
    path=HERE/f'jobs_{pref}.json';path.write_text(json.dumps(sorted(set(j for j in jobs if j[3]))))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    labels={tuple(k):v['ts'] for k,v in read(path.with_suffix('.labels'))}
    details=[]; records=[]
    for i,r in enumerate(fs):
        y=bool(r['base'] if slots[i] is None else r['flags'][slots[i]])
        records.append(dict(db=r['db'],did=r['did'],tid=r['tid'],base=y,seven=y,**dict.fromkeys(ARMS,y)))
    for (i,a),s,j in zip(req,fixed,jobs):
        r=fs[i];db=r['db']; new=generated_signature(ds,db,s);y=bool(labels.get(j));g=panel[i][2]
        groups=list(g);groups.insert(3,new)
        flags=list(r['flags']);flags[3]=y
        k=winner(groups);records[i][a]=bool(k is not None and flags[k])
        groups[3]=sig(ds,db,pool[i]['sqls'][3]);k=winner(groups)
        records[i]['seven']=bool(k is not None and r['flags'][k])
        details.append(dict(i=i,arm=a,y=y,blind=not any(r['flags']),sql=s,draft=panel[i][0],hole=panel[i][1]))
    against={ref:summarize([dict(**{k:v for k,v in r.items() if k not in ('base',ref)},base=r[ref]) for r in records]) for ref in ('base','seven','direct')}
    (HERE/f'result_{pref}.json').write_text(json.dumps(dict(against=against,details=details,rows=records)))
if __name__=='__main__':run(*sys.argv[1:])
