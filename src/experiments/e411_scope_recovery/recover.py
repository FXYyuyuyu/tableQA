import concurrent.futures
import json
import re
import sys
import time
from pathlib import Path

import requests

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
OLD=EXPS/'e410_scope_full_gate'
BASE=EXPS/'e408_scope_generation'
sys.path.insert(0,str(BASE))
import run_generate as g


def extract(text):
    if '<think>' in text and '</think>' not in text:
        return ''
    final=text.split('</think>')[-1].strip()
    fenced=re.findall(r'```(?:sqlite|sql)?\s*(.*?)```',final,flags=re.I|re.S)
    options=[*reversed(fenced),final]
    for candidate in options:
        candidate=re.sub(r'^SQL\s*:\s*','',candidate.strip(),flags=re.I)
        if re.match(r'^(SELECT|WITH)\b',candidate,re.I) and g.tree(candidate) is not None:
            return candidate
    return ''


def one(job):
    r,a=job
    ds,did,j,db=[r[k] for k in ('ds','did','tid','db')]
    name=f'{ds}-{did}-{j}-{a}.json'
    dest=OUT/'answers'/name
    if dest.exists():
        return
    while not (OLD/'answers'/name).exists():
        time.sleep(2)
    old=g.read(OLD/'answers'/name)
    obj=dict(old,source='original')
    if not obj['sql'] and old['status']=='stop':
        obj['sql']=extract(old['answer'])
        if obj['sql']:obj['source']='parser'
    if not obj['sql']:
        demos='\n\n'.join(g.transcript(qs)+'\nSQL: '+s for qs,s in r['examples'])
        user=f'Examples from other databases:\n{demos}\n\nDatabase schema:\n{g.schema(ds,db)[0]}\n\n{g.transcript(r["qs"])}'
        payload=dict(model='Qwen3-8B',temperature=0,seed=408,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),
                     messages=[dict(role='system',content=g.SYSTEM.format(g.RULE[a])),dict(role='user',content=user)])
        for k in range(3):
            try:
                res=requests.post(f'http://localhost:{8017+(j+int(did)+g.ARMS.index(a))%2}/v1/chat/completions',json=payload,timeout=180)
                res.raise_for_status()
                break
            except requests.RequestException:
                if k==2:raise
        ans=res.json()
        c=ans['choices'][0]
        obj['retry_answer']=c['message']['content'] or ''
        obj['sql']=extract(obj['retry_answer']) if c['finish_reason']=='stop' else ''
        obj['source']='retry' if obj['sql'] else 'failure'
        obj['retry_usage']=ans['usage']
        obj['usage']={k:old['usage'][k]+ans['usage'][k] for k in ('prompt_tokens','completion_tokens','total_tokens')}
    obj['status']='ok' if obj['sql'] else 'failure'
    g.write(dest,obj)


if __name__=='__main__':
    (OUT/'answers').mkdir(exist_ok=True)
    jobs=[]
    for ds in g.SETS:
        for prefix in ('panel','manifest'):
            name=f'{prefix}_{ds}.json'
            if not (OUT/name).exists():(OUT/name).symlink_to(OLD/name)
        keys={tuple(x) for x in g.read(OUT/f'panel_{ds}.json')}
        jobs.extend((r,a) for r in g.read(OUT/f'manifest_{ds}.json') if (r['did'],r['tid']) in keys for a in g.ARMS)
    with concurrent.futures.ThreadPoolExecutor(20) as threads:
        for _ in threads.map(one,jobs):pass
    print('complete',len(jobs))
