"""Reconstruct archived P7 input lengths with the same tokenizer. No inference."""
from generate547 import *
from mtsql.gen.paradigms import chainrw
from mtsql.planning.transition import _TLS
class Count:
    def chat(self,messages,max_tokens,think):
        self.size=len(tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=think))
        return 'SELF-CONTAINED: placeholder\nSQL: SELECT 1'
for ds in ('sparc','cosql'):
    tok,cfg,prompt=g.setup(ds,'dev')
    audit=g.read(E/'e394_budget_audit/audit_report.json')
    run=audit['datasets'][ds]['runs'][6]['run']
    costs={}
    for t in map(json.loads,(g.ROOT/'src/runs'/run/'traces.jsonl').open()):
        did,tid,db=str(t['dialog_id']),t['turn_id'],t['db_id']
        if tid==0:state=g.G.DialogueState(dialog_id=did,db_id=db)
        assert tid==len(state.commits)
        g.configure(cfg,db)
        _TLS.cur_key=f'{did}|{tid}'
        c=Count()
        chainrw(cfg,c,prompt,state,db,t['question'],__import__("mtsql.pipeline.runner",fromlist=["_SCHEMA_CACHE"])._SCHEMA_CACHE(ds)[db])
        costs[f'{did}.{tid}']=c.size
        state.commits.append(g.commit(t))
    g.write(H/f'input_{ds}.json',costs)
    print(ds,len(costs),sum(costs.values()))
