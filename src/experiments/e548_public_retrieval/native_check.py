"""Audit hashes on the first qualifying branch only. No network requests."""
from retrieve import *
from generate547 import OpenAI
class HashOnly:
    def chat(self,messages,max_tokens=4000,**kw):
        assert demos(ids) in messages[-1]['content']
        m=messages[:-1]+[dict(messages[-1],content=messages[-1]['content']+'\n\n'+record['hint'])]
        kw.setdefault('think',cfg.think)
        length=len(tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True,enable_thinking=kw['think']))
        self.key=g.G.request_key(m,min(max_tokens,16384-length-128),dict(kw,endpoint=f'http://127.0.0.1:{8017+int(did)%2}/v1/'))
        return 'SELF-CONTAINED: audit\nSQL: SELECT 1'
for ds in ('sparc','cosql'):
    refs=g.read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs'][6]['run']
    trace={(str(t['dialog_id']),t['turn_id']):t for t in map(json.loads,(g.ROOT/'src/runs'/refs/'traces.jsonl').open())}
    tok,cfg,prompt=g.setup(ds,'dev')
    checks={}
    for k,item in g.read(H/f'audit_{ds}.json').items():
        did,t=k.split('.');t=int(t)
        r=g.read(E/'e546_public_p7'/'minimal/dev'/ds/f'{did}.json')
        record=next(s['arms']['strong_minimal'] for s in r['turns'] if s['tid']==t)
        if not record['active']:continue
        db=r['db']
        ids=item['old']
        conv=dict(database_id=db,interaction=[dict(utterance=trace[did,j]['question'],query='') for j in range(t+1)])
        state=g.G.DialogueState(dialog_id=did,db_id=db,commits=[g.commit(trace[did,j]) for j in range(t)])
        g.configure(cfg,db)
        c=HashOnly()
        g.G._run_turn(cfg,c,prompt,state,int(did),conv,t)
        checks[k]=[record['request'],c.key]
    print(ds,len(checks),sum(x==y for x,y in checks.values()))
    g.write(H/f'native_{ds}.json',checks)
