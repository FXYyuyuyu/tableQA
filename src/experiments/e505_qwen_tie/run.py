"""Paired native Qwen receiver on every actionable seven-way execution tie."""
import concurrent.futures
import json
import sys
import subprocess
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
OLD = next(HERE.parent.glob('e504_*'))
sys.path.insert(0, str(OLD))
from exchange import BASE, ddl, fields, generated_signature, query, read, setup, sig, summarize


def run(ds):
    rows = setup(ds)
    audit = read(next(HERE.parent.glob('e394*/audit_report.json')))
    name = audit['datasets'][ds]['runs'][4]['run']
    with (HERE.parent.parent/'runs'/name/'traces.jsonl').open() as f:
        traces = {(str(v['dialog_id']), v['turn_id']): v for v in map(json.loads, f)}
    panel = {}
    requests = []
    for i, r in enumerate(rows):
        if not r['tid']:
            continue
        groups = [sig(ds, r['db'], s) for s in r['sql']]
        counts = Counter(g for g in groups if g is not None)
        own = sig(ds, r['db'], r['inc'])
        leaders = [g for g,n in counts.items() if n == max(counts.values())]
        if own not in leaders or len(leaders) < 2:
            continue
        trace = traces[str(r['did']), r['tid']]
        assert trace['db_id'] == r['db'] and trace['question'] == r['q']
        note = fields(trace['response'] or '')
        panel[i] = groups, leaders, own, note
        for arm in ('plain', 'share'):
            ctx = dict(schema=ddl(ds,r['db']), earlier_questions=[v['q'] for v in rows[i-r['tid']:i]],current_request=r['q'])
            if arm == 'share' and note:
                ctx['tentative_interpretation'] = note
            body = dict(model='Qwen3-8B',messages=[dict(role='system',content='Answer the current request in the dialogue using SQLite. If a tentative interpretation is supplied, use it only when supported by the user wording. Return one fenced SQL query.'),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=1024,chat_template_kwargs=dict(enable_thinking=False))
            requests.append((i,arm,8017+int(r['did'])%2,body))
    with httpx.Client(trust_env=False,timeout=180) as client, concurrent.futures.ThreadPoolExecutor(12) as pool:
        def generate(req):
            i,arm,port,body = req
            return query(body,port,OLD/'cache',client)[1]['sql']
        raw = list(pool.map(generate,requests))
    path = HERE/f'{ds}.json'
    path.write_text(json.dumps([(sql,rows[i]['db']) for sql,(i,*_) in zip(raw,requests)]))
    subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(path),ds],check=True)
    fixed = read(path.with_suffix('.fixed'))
    assert len(fixed)==len(requests)
    outcomes = [dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['y'],plain=r['y'],share=r['y']) for r in rows]
    events = []
    for sql,(i,arm,*_) in zip(fixed,requests):
        groups,leaders,own,note = panel[i]
        r = rows[i]
        match = generated_signature(ds,r['db'],sql)
        switch = match in leaders and match!=own
        if switch:
            outcomes[i][arm] = bool(r['flags'][groups.index(match)])
        events.append(dict(i=i,arm=arm,sql=sql,note=note,switch=switch))
    paired = [dict(**{k:v for k,v in r.items() if k not in ('base','plain')},base=r['plain']) for r in outcomes]
    report = dict(turns=len(rows),trigger=len(panel),cards=sum(bool(v[-1]) for v in panel.values()),vs_e498=summarize(outcomes),vs_plain=summarize(paired))
    (HERE/f'result_{ds}.json').write_text(json.dumps(dict(report=report,outcomes=outcomes,events=events)))
    print(report,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
