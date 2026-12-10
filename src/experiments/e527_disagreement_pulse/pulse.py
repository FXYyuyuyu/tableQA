"""Paired single-message pilot. Both donors and pre-intervention history are frozen."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'e526_specialized_trio'
sys.path.insert(0,str(BASE))
from generate526 import G, SLOTS, configure, dialogs, native, observations, setup_slots, OpenAI
from policy526 import evidence, hint, request_text
from disagreement_audit import receiver, fields, execute

def read(p):
    return json.loads(p.read_text())

def generate(ds):
    data = dialogs(ds)
    cases = {}
    for hit in read(BASE/f'disagreement_{ds}.json')['hits']:
        cases.setdefault(hit['did'],hit)
    cache = HERE/'requests'/ds
    cache.mkdir(parents=True,exist_ok=True)
    for path in (BASE/'requests'/ds).glob('*.json'):
        if not (cache/path.name).exists():
            os.link(path,cache/path.name)
    folder = HERE/'rollouts'/ds
    folder.mkdir(parents=True,exist_ok=True)
    tok, configs, prompts = setup_slots(ds,SLOTS)
    native.HERE = HERE
    models = [OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=600,max_retries=1)
              for port in (8017,8018)]
    def trajectory(did, hit, share):
        old = read(BASE/'rollouts'/ds/f'{did}.json')
        rows = data[did]
        first = hit['tid']
        k = SLOTS.index(hit['receiver']-1)
        slot = SLOTS[k]
        db = rows[0]['db']
        cfg = configs[slot]
        state = G.DialogueState(dialog_id=did,db_id=db)
        conv = dict(database_id=db,interaction=[dict(utterance=r['q'],query='') for r in rows])
        out = []
        for tid,row in enumerate(rows):
            q = request_text(row['q'])
            own = old[tid]['own']
            last = out[-1] if tid else []
            obs = evidence(last,q,False,'')[0][k] if tid else []
            msg = hint(k,'own',tid,q,obs,[])
            facts = []
            source = None
            if tid == first:
                assert k == receiver(q)
                donors = [j for j in range(3) if j!=k]
                current = [execute(ds,db,own[j]['sql']) for j in donors]
                assert all(r[0] in ('ok','empty') for r in current) and current[0][1]!=current[1][1]
                delta = fields(ds,db,own[donors[0]]['sql']) ^ fields(ds,db,own[donors[1]]['sql'])
                earlier = [fields(ds,db,n['sql']) if execute(ds,db,n['sql'])[0] in ('ok','empty') else set() for n in last]
                options = sorted((x,j) for j in donors for x in delta & (earlier[j]-earlier[k]))
                binding, j = options[0]
                source = SLOTS[j]+1
                facts = [dict(table=binding[0],column=binding[1],previous_sql_role=binding[2])]
                msg += '\nTwo current independent executions disagree. Independently check the disputed field role against the user dialogue.'
                if share:
                    msg += (' One previous-turn query used '
                        'the following field in the stated clause. Check against the user dialogue '
                        'whether that field should have the same role now. '+json.dumps(facts))
            key = own[k]['request']
            llm = native.SingleCall(models[(int(did)+k)%2],tok,cfg,msg,ds)
            configure(cfg,db)
            trace = G._run_turn(cfg,llm,prompts[slot],state,int(did),conv,tid)
            sql = trace['pred_sql'] or ''
            if tid < first:
                assert llm.key == key and sql == own[k]['sql']
            changed = own.copy()
            changed[k] = dict(slot=slot+1,request=llm.key,sql=sql,facts=observations.facts(ds,db,sql,row['q']) if sql else [],
                              own=obs,source=source,borrowed=facts,nonlocal_origins=[])
            if not share:
                changed[k]['borrowed'] = []
                changed[k]['source'] = None
            out.append(changed)
        return out
    def work(item):
        did, hit = item
        target = folder/f'{did}.json'
        if target.exists():
            assert len(read(target)) == len(data[did])
            return
        old = read(BASE/'rollouts'/ds/f'{did}.json')
        gate = trajectory(did,hit,False)
        peer = trajectory(did,hit,True)
        out = [dict(roles=base['own'],own=control,peer=treatment) for base,control,treatment in zip(old,gate,peer)]
        assert len(out)==len(old)
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,ensure_ascii=False))
        tmp.replace(target)
    try:
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(work,cases.items()))
    finally:
        for m in models:m.close()
    print(ds,len(cases),'complete')

if __name__ == '__main__':
    generate(sys.argv[1])
