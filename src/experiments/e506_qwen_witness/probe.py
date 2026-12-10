"""Score individual Qwen candidates on the entire causal e505 trigger panel."""
import concurrent.futures
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e504_*'))))
from exchange import BASE, ddl, generated_signature, query, read, setup, summarize
from build import perturbed

def witness(ds, db, sql):
    orig = generated_signature(ds,db,sql)
    if orig is None:
        return None
    shadow = perturbed(ds,db,sql)
    return (orig,shadow) if shadow is not None else None

def run(ds):
    rows = setup(ds)
    old = read(next(HERE.parent.glob(f'e505*/result_{ds}.json')))
    panel = {}
    for e in old['events']:
        panel.setdefault(e['i'],{})[e['arm']] = e['sql']
    cache = HERE/'cache'
    cache.mkdir(exist_ok=True)
    def generate(i):
        r = rows[i]
        ctx = dict(schema=ddl(ds,r['db']), earlier_questions=[v['q'] for v in rows[i-r['tid']:i]],current_request=r['q'])
        system = ('Solve the current SQLite request. First identify what one result row represents and which prior entities it refers to. '
                  'Construct the answer starting from that entity table. When a related table only qualifies membership, prefer EXISTS to multiplying rows. '
                  'Use aggregates, joins, and set operations when required. Return one fenced SQL query.')
        body = dict(model='Qwen3-8B',messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
        return query(body,8017+int(r['did'])%2,cache,client)[1]['sql']
    with httpx.Client(trust_env=False,timeout=180) as client, concurrent.futures.ThreadPoolExecutor(12) as ex:
        sqls = list(ex.map(generate,panel))
    path=HERE/f'raw_{ds}.json'
    path.write_text(json.dumps([(sql,rows[i]['db']) for i,sql in zip(panel,sqls)]))
    subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(path),ds],check=True)
    for arms,sql in zip(panel.values(),read(path.with_suffix('.fixed'))):
        arms['entity']=sql
    def job(i,sql):
        return ('dev',ds,rows[i]['db'],sql,rows[i]['gold'])
    jobs=HERE/f'jobs_{ds}.json'
    jobs.write_text(json.dumps(sorted({job(i,s) for i,arms in panel.items() for s in arms.values() if s})))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(jobs)],check=True)
    labels={tuple(k):v['ts'] for k,v in read(jobs.with_suffix('.labels'))}
    counts={a:Counter() for a in ('plain','share','entity')}
    out=[]; details=[]
    for i,r in enumerate(rows):
        rec=dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['y'])
        for a in counts:
            rec[a]=rec[a+'_direct']=r['y']
        if i in panel:
            sols=[witness(ds,r['db'],s) for s in r['sql']]
            for a,s in panel[i].items():
                w=witness(ds,r['db'],s)
                y=bool(labels.get(job(i,s)))
                matched=[k for k,v in enumerate(sols) if w is not None and v==w]
                # Prefer literal SQL agreement, then original slot order.
                pick=next((k for k in matched if r['sql'][k]==s),next(iter(matched),None))
                if pick is not None and s!=r['inc'] and r['inc']!=r['sql'][pick]:
                    rec[a]=bool(r['flags'][pick])
                if w is not None:
                    rec[a+'_direct']=y
                counts[a].update(correct=int(y),new=int(y and not any(r['flags'])),matched=int(bool(matched)))
                details.append(dict(i=i,arm=a,sql=s,ts=y,matched=matched,pick=pick))
        out.append(rec)
    report=dict(panel=len(panel),blind=sum(not any(rows[i]['flags']) for i in panel),counts=counts,paired=summarize(out))
    (HERE/f'result_{ds}.json').write_text(json.dumps(dict(report=report,details=details,outcomes=out)))
    print(report)
if __name__=='__main__':
    run(sys.argv[1])
