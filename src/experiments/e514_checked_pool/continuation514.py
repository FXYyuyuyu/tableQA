"""Paired dependent and topic-switch continuations with a sidecar public result."""
import concurrent.futures,json,re
from pathlib import Path
import httpx
import checked514 as ch
import run513 as run
from confirm514 import DOMS
from fresh514 import DOMAINS as FRESH

def continuation(last):
    if 'total ' in last:
        return ('member_name, total','From that last result, what was the largest total for any member?','SELECT MAX(total) FROM last_result')
    if 'names of members' in last:
        return ('member_name','How many rows of names did that last result contain?','SELECT COUNT(*) FROM last_result')
    if 'how many members' in last:
        return ('n','If one additional member qualified, what would that last count become?','SELECT n+1 FROM last_result')
    if 'including zero counts' in last:
        return ('member_id, n','How many members in that last result have a displayed count of zero?','SELECT COUNT(*) FROM last_result WHERE n=0')
    raise ValueError(last)

def bind(body,cols,anchor):
    if not re.search(r'\blast_result\b',body,re.I):
        return body
    a=anchor.strip().rstrip(';');b=body.strip().rstrip(';')
    return f'WITH last_result({cols}) AS ({a}) SELECT * FROM ({b})'

def evaluate(folder,domains,key,client):
    run.HERE=folder;run.execute.cache_clear()
    docs=ch.read(folder/'dialogues.json')
    views={v['family']:v for v in ch.read(folder/'views.json')}
    checks={v['family']:v for v in ch.read(ch.HERE/f'strict_{key}.json')}
    cache=ch.HERE/'next_cache';cache.mkdir(exist_ok=True)
    data=[]
    for d in docs:
        f=d['family'];domain=next(t for t in domains if t[0]==d['db']);ts=d['turns']
        cols,q,g=continuation(ts[-1]['q'])
        for kind,question,gold in [('dependent',q,bind(g,cols,ts[-1]['gold'])),('new_topic',f'Separate question: how many records in {domain[4]} are dated 2022?',f'SELECT COUNT(*) FROM {domain[4]} WHERE year=2022')]:
            inputs=dict(schema=d['ddl'],last_output_relation=f'last_result({cols}) represents the result displayed for the preceding user question.',history_questions=[t['q'] for t in ts],current_request=question)
            data.append((d['db'],f,cols,kind,inputs,gold))
    def evaluate_one(case):
        db,f,cols,kind,inputs,gold=case;v=views[f];ck=checks[f]
        own=v['private']['sqls']
        def generate(k):
            payload=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='system',content=run.MODES[k]+' Write one SQLite query. You may use the available output relation. Return one fenced sql query.'),dict(role='user',content=json.dumps(inputs))])
            return run.query(payload,8017+k%2,cache,client)[1]['sql']
        bodies=[generate(k) for k in range(7)]
        private=[bind(b,cols,a) for b,a in zip(bodies,own)]
        w=run.select(db,private)
        assert all(run.execute(db,i,gold) is not None for i in range(4)),f
        py=[run.grade(db,s,gold) for s in private];y=w is not None and py[w]
        out=dict(family=f,kind=kind,q=inputs['current_request'],gold=gold,private=y,private_cov=any(py),bodies=bodies,turn7_changed=ck['cross']['accepted'])
        checked=own[ck['checked_slot']] if ck['checked_slot'] is not None else None
        crossed=ck['cross_child']['sql'] if ck['cross']['accepted'] else checked
        for label,anchor in [('checked',checked),('cross',crossed)]:
            chosen=private[w] if w is not None else ''
            if 'that last' in inputs['current_request'].lower() and anchor and w is not None and re.search(r'\blast_result\b',bodies[w],re.I):
                child=bind(bodies[w],cols,anchor)
                if run.execute(db,0,child) is not None:chosen=child
            out[label]=run.grade(db,chosen,gold)
            out[label+'_cov']=any(py) or out[label]
        return out
    with concurrent.futures.ThreadPoolExecutor(16) as ex:return list(ex.map(evaluate_one,data))
if __name__=='__main__':
    with httpx.Client(trust_env=False,timeout=150) as client:
        results=[]
        for folder,domains,key in [(ch.HERE/'fresh',FRESH,'explore'),(ch.HERE/'confirm',DOMS,'confirm')]:
            results.extend(evaluate(folder,domains,key,client))
            (ch.HERE/'continuation.json').write_text(json.dumps(results,indent=1))
    sources={d['family']:d for folder in ('fresh','confirm') for d in ch.read(ch.HERE/folder/'dialogues.json')}
    dialogues=[dict(family=r['family'],branch=r['kind'],db=sources[r['family']]['db'],ddl=sources[r['family']]['ddl'],
                    turns=sources[r['family']]['turns']+[dict(q=r['q'],gold=r['gold'])]) for r in results]
    (ch.HERE/'eight_turn_dialogues.json').write_text(json.dumps(dialogues,indent=1))
