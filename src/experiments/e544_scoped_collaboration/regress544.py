"""Known cases: omitted historical WHERE and private OPS×SQL crossover."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import re
import sys

from run544 import HERE, EXPS, G, Runner, read, write, hint
from semantics import prepare_turn, verdict
from mtsql.state.dialogue import TurnCommit
from mtsql.state.sql_state import extract

OLD=EXPS/'e543_native_evidence'
OPS=re.compile(r'^\s*OPS\s*:\s*(.+)$',re.M|re.I)


def raw(ds, record):
    return read(OLD/'requests'/ds/f"{record['request']}.json")['text']


def make_commit(ds,turn,at,mode):
    node=turn['P6'][mode]
    sql=node['sql']
    match=OPS.search(raw(ds,node))
    ops=match.group(1).strip() if match else ''
    return TurnCommit(at,turn['question'],sql,f'OPS: {ops}\nSQL: {sql}',extract(sql).to_dict())


def corpus(ds,did):
    turns=read(OLD/'rollouts'/ds/f'{did}.json')
    return turns,[r['question'] for r in turns],turns[0]['db']


def run():
    ds,did='sparc','117'
    turns,qs,db=corpus(ds,did)
    previous=make_commit(ds,turns[0],0,'native')
    donors=[dict(x,response=raw(ds,x)) for x in turns[1]['donors']]
    spec=prepare_turn(ds,db,qs,1,donors)
    assert spec and spec['operation']=='ADD' and spec['location']=='value'
    s=Runner(ds)
    def sparc(arm):
        state=G.DialogueState(dialog_id=did,db_id=db,commits=[previous])
        text,fences=hint(ds,db,arm,spec,previous.pred_sql)
        row=s.generate(did,db,qs,1,state,text)
        return arm,dict(row,fences=fences,verdict=verdict(ds,db,row['sql'],spec,fences))
    try:
        with ThreadPoolExecutor(6) as pool:
            result=dict(pool.map(sparc,('native','text','fact','guard_only','protected_text','protected_fact')))
    finally:
        s.close()
    write(HERE/'regression_sparc.json',dict(did=did,db=db,q=qs[1],target=spec,arms=result))
    ds,did='cosql','435'
    turns,qs,db=corpus(ds,did)
    c=Runner(ds)
    modes=('current_text','current_peer')
    def cross(tid, ops_source, sql_source):
        before=[make_commit(ds,t,i,ops_source) for i,t in enumerate(turns[:tid])]
        chosen=make_commit(ds,turns[tid-1],tid-1,sql_source)
        # opfirst reads the prior OPS and prior pred_sql as two distinct lines.
        before[-1]=replace(before[-1],pred_sql=chosen.pred_sql,sql_state=chosen.sql_state,
                           carried_text=before[-1].carried_text.split('\nSQL:',1)[0]+f'\nSQL: {chosen.pred_sql}')
        state=G.DialogueState(dialog_id=did,db_id=db,commits=before)
        row=c.generate(did,db,qs,tid,state,'')
        return dict(row,turn=tid,ops_source=ops_source,sql_source=sql_source,input=before[-1].carried_text)
    try:
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(cross,t,o,s) for t in (1,2) for o in modes for s in modes]
            result=[f.result() for f in jobs]
    finally:
        c.close()
    write(HERE/'regression_cosql.json',dict(did=did,db=db,arms=result))

if __name__=='__main__':
    run()
