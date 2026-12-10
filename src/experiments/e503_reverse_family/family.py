"""Archived cross-family votes and matched Qwen receiver with one extra prior interpretation."""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import tempfile
from collections import Counter,defaultdict
from functools import lru_cache

import httpx
from reverse import BASE,HERE,base_slots,execution,read,signature,sources
from evaluate import summarize
sys.path.insert(0,str(next(HERE.parent.glob('e502_*'))))
from generate import ddl,generated_signature

ARCH=next(HERE.parent.glob('e474_*'))
FAMILIES=('llama','deepseek')
sig=lru_cache(256)(signature)
generated_signature=lru_cache(256)(generated_signature)

def setup(ds):
    _,base,pool,meta=sources(ds,'dev')
    fs=read(BASE/f'features_dev_{ds}.json')
    archives={a:read(ARCH/f'paired_{a}_{ds}.json') for a in FAMILIES}
    rows=[]
    for i,(b,p,m,r,k) in enumerate(zip(base,pool,meta,fs,base_slots(ds,'dev',fs))):
        ident=(r['did'],r['tid'],r['db'])
        inc=b['sql'] if k is None else p['sqls'][k]
        opts={}
        for a,archive in archives.items():
            item=archive[i]
            assert (item['did'],item['tid'],item['db'])==ident
            single=item['arms'][a+'_p1']
            opts[a]=(single['sql'],bool(single['final']['ts']))
        rows.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],q=m['q'],gold=m['gold'],inc=inc,
            y=bool(r['base'] if k is None else r['flags'][k]),sql=p['sqls'],flags=r['flags'],donors=opts))
    return rows

def vote(ds,r,add,confirm=False):
    sqls=r['sql']; labs=r['flags'];db=r['db']
    sigs=[sig(ds,db,s) for s in sqls]
    voted=[(generated_signature(ds,db,s),y) for s,y in add]
    own=sig(ds,db,r['inc']);counts=Counter(x for x in sigs if x is not None)
    if not counts or own not in counts:return r['y']
    if confirm:
        if (len(voted)<2 or voted[0][0] is None or voted[0][0]!=voted[1][0] or voted[0][0] not in counts
              or counts[own]-counts[voted[0][0]]>1):return r['y']
        target=voted[0][0]
    else:
        if counts[own]!=max(counts.values()):return r['y']
        counts.update(x for x,y in voted if x is not None)
        best=[x for x in counts if counts[x]==max(counts.values())]
        if len(best)!=1:return r['y']
        target=best[0]
    if target==own:return r['y']
    return labs[sigs.index(target)] if target in sigs else dict(voted)[target]

def calls(ds,rows,r1_sql=None):
    manifest=HERE/f'panel_{ds}.json'
    if manifest.exists():
        saved=read(manifest)
        panel=saved['panel'];n_eligible=saved['eligible']
    else:
        eligible=[]
        for i,r in enumerate(rows):
            if not r['tid']:continue
            p=rows[i-1];db=r['db']
            assert p['did']==r['did']
            scores=[sig(ds,db,s) for s in [p['inc'],p['sql'][0],*(p['donors'][a][0] for a in FAMILIES)]]
            if all(x is not None for x in scores) and any(x!=scores[0] for x in scores[2:]):
                eligible.append(i)
        order=sorted(eligible,key=lambda i:hashlib.sha256(f"503-{ds}-{i}".encode()).hexdigest())
        used=set();panel=[]
        for i in order:
            if rows[i]['did'] not in used:
                panel.append(i);used.add(rows[i]['did'])
                if len(panel)==64:break
        n_eligible=len(eligible)
        manifest.write_text(json.dumps(dict(eligible=n_eligible,panel=panel)))
    keys=[];cache=HERE/'receiver_cache';cache.mkdir(exist_ok=True)
    for i in panel:
        r=rows[i];p=rows[i-1]
        arms=[('r1',r1_sql[i-1])] if r1_sql is not None else [('control',None),('qwen',p['sql'][0])]+[(a,p['donors'][a][0]) for a in FAMILIES]
        for arm,s in arms:
            ctx=dict(schema=ddl(ds,r['db']),history=[v['q'] for v in rows[i-r['tid']:i]],previous_submission=p['inc'])
            if s:
                summary=execution(ds,r['db'],s)
                if 'columns' in summary:ctx['other_chain_previous_interpretation']=dict(sql=s,execution=summary)
            prompt='Answer the current request. Use the dialogue to decide which prior restrictions still apply. An additional interpretation, when present, is a hypothesis. Return only a fenced SQLite query.'
            body=dict(model='Qwen3-8B',messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(ctx)+'\nCURRENT REQUEST:\n'+r['q'])],temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
            keys.append((i,arm,8017+int(r['did'])%2,body))
    def call(item):
        i,a,port,body=item
        path=cache/(hashlib.sha256(json.dumps([port,body],sort_keys=True).encode()).hexdigest()+'.json')
        if not path.exists():
            for n in range(3):
                try:
                    res=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body)
                    res.raise_for_status();break
                except httpx.HTTPError:
                    if n==2:raise
                    time.sleep(2**n)
            c=res.json()['choices'][0];txt=(c['message']['content'] or '').split('</think>')[-1]
            blocks=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',txt,re.I|re.S)
            raw=blocks[-1].strip() if blocks else txt.strip() if re.match(r'^\s*(SELECT|WITH)\b',txt,re.I) else ''
            with tempfile.NamedTemporaryFile(mode='w',dir=cache,delete=False) as temp:
                json.dump(dict(raw=raw,finish=c['finish_reason']),temp)
            os.replace(temp.name,path)
        return i,a,read(path)['raw']
    with httpx.Client(trust_env=False,timeout=180) as client,concurrent.futures.ThreadPoolExecutor(10) as ex:
        outputs=list(ex.map(call,keys))
    suffix='_r1recv' if r1_sql is not None else ''
    raw=HERE/f'raw_{ds}{suffix}.json'
    raw_text=json.dumps([(s,rows[i]['db']) for i,a,s in outputs])
    if not raw.exists() or raw.read_text()!=raw_text or not raw.with_suffix('.fixed').exists():
        raw.write_text(raw_text)
        subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(raw),ds],check=True)
    fixed=read(raw.with_suffix('.fixed'))
    jobs=[('dev',ds,rows[i]['db'],s,rows[i]['gold']) for (i,a,_),s in zip(outputs,fixed)]
    path=HERE/f'jobs_{ds}{suffix}.json';path.write_text(json.dumps(sorted({j for j in jobs if j[3]})))
    if not path.with_suffix('.labels').exists() or {tuple(k) for k,v in read(path.with_suffix('.labels'))}!=set(j for j in jobs if j[3]):
        subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    grades={tuple(k):v['ts'] for k,v in read(path.with_suffix('.labels'))}
    data=defaultdict(dict)
    for (i,a,_),j in zip(outputs,jobs):data[i][a]=(j[3],bool(grades.get(j)))
    return n_eligible,data

def run(ds):
    rows=setup(ds);eligible,generation=calls(ds,rows)
    summarize_family(ds,rows,eligible,generation)

def summarize_family(ds,rows,eligible,generation):
    result=[];cover=defaultdict(Counter);single=[];events=[]
    for r in rows:
        i=r['i']; base=r['y']
        rec=dict(did=r['did'],tid=r['tid'],db=r['db'],base=base)
        for a,names in [('llama',['llama']),('deepseek',['deepseek']),('both',FAMILIES),('confirm',FAMILIES)]:
            add=[r['donors'][n] for n in names]
            rec[a]=vote(ds,r,add,a=='confirm') if r['tid'] else base
            if r['tid']:
                c=cover[a];c['turns']+=1;c['blind']+=not any(r['flags']);c['new']+=not any(r['flags']) and any(y for s,y in add)
        for arm in ['control','qwen',*FAMILIES]:
            v=generation.get(i,{}).get(arm)
            rec['recv_'+arm]=vote(ds,r,[v]) if v else base
        if i in generation:
            single.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],blind=not any(r['flags']),options=generation[i]))
        if any(rec[k]!=base for k in rec.keys()-{'did','tid','db','base'}):events.append(dict(i=i,**rec))
        result.append(rec)
    side={}
    for b in ('qwen','control'):
        side[b]=summarize([dict(did=r['did'],tid=r['tid'],db=r['db'],base=r['recv_'+b],**{a:r['recv_'+a] for a in FAMILIES}) for r in result])
    output=dict(eligible=eligible,panel=len(generation),cover=cover,scores=summarize(result),receiver_contrast=side,receiver=single,events=events)
    (HERE/f'family_{ds}.json').write_text(json.dumps(output,indent=1));print(ds,output['scores'],flush=True)

if __name__=='__main__':run(sys.argv[1])
