"""Generate a fourth path with or without three independent paths' execution evidence."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import sys

from cards import route

HERE=Path(__file__).resolve().parent
LEGACY=HERE.parent/'e531_reconstructed'
BASE=Path(os.environ.get('E532_DONORS',LEGACY))
ROOT=Path(os.environ.get('E532_RESULTS',HERE))
sys.path.insert(0,str(LEGACY))
from run531 import dialogs, setup_slots, native, OpenAI, configure
from mtsql.gen.parser import extract_sql_block

SYSTEM='''Write one executable SQLite query for the latest user request. Resolve references from the dialogue.
First identify the requested entity scope, operation and exact output shape. Preserve any restriction,
join or output expression the user still needs. A column used only to sort, filter or group need not be
returned. Distinguish a request for one extreme row from a request for every tied row.
When supplied with observations, judge each interpretation independently of its position and vote count.
Decide which component is responsible for the disagreement. Use the user's actual wording to decide
whether to preserve or change that component. An execution sample is evidence about a possible answer,
and a minority interpretation may be right. You can select an interpretation or generate a new query.
Reply with a short CHECK line, a CHOICE line (A, B, C, or NEW), then exactly one SQL line.
When no interpretations are supplied, output CHOICE: NEW.'''
CHOICE=re.compile(r'^\s*CHOICE\s*:\s*([ABC]|NEW)\b',re.I|re.M)

def read(path):
    return json.loads(path.read_text())

def write(path,r):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,ensure_ascii=False))
    tmp.replace(path)

def run(ds):
    data=dialogs(ds)
    ids=read(BASE/f'plan_{ds}.json')
    (ROOT/'requests'/ds).mkdir(parents=True,exist_ok=True)
    probe=os.getenv('PROBE_WITNESS')=='1'
    direct=os.getenv('DIRECT_RECEIVER')=='1'
    ablation=os.getenv('E532_ABLATION','')
    output=ROOT/ablation if ablation else ROOT/'direct' if direct else ROOT/'probe' if probe else ROOT
    folder=output/'rollouts'/ds
    folder.mkdir(parents=True,exist_ok=True)
    native.HERE=ROOT
    slot=6
    tok,cfgs,ps=setup_slots(ds,(slot,))
    cfg,p=cfgs[slot],ps[slot]
    schema={data[d][0]['db']:p._pm.get_db_prompt(p._args,data[d][0]['db']) for d in ids}
    models=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=600,max_retries=1)
            for port in (8017,8018)]
    def work(did):
        path=folder/f'{did}.json'
        if path.exists():
            assert len(read(path))==len(data[did])
            return
        cached=read(BASE/'rollouts'/ds/f'{did}.json')
        q=data[did]
        db=q[0]['db']
        trace=[]
        for tid,row in enumerate(q):
            donors=[s['sql'] for s in cached[tid]['roles']]
            previous=[s['sql'] for s in cached[tid-1]['roles']] if tid else []
            message=route(ds,db,did,tid,row['q'],q[tid-1]['q'],donors,previous,probe=probe) if tid else None
            base={'schema':schema[db],'earlier_user_questions':[x['q'] for x in q[:tid]],'current_user_question':row['q']}
            model=models[int(did)%2]
            def fourth(payload):
                configure(cfg,db)
                llm=native.SingleCall(model,tok,cfg,'',ds)
                raw=llm.chat([dict(role='system',content=SYSTEM),
                              dict(role='user',content=json.dumps(payload,ensure_ascii=False))],max_tokens=1600 if direct else 3200,think=not direct)
                visible=raw.split('</think>')[-1]
                choice=CHOICE.search(visible)
                return dict(sql=extract_sql_block(visible) or '',request=llm.key,
                            choice=choice[1].upper() if choice else 'NEW')
            control=fourth(base)
            if message and ablation:
                info,*mapping=message
                if ablation=='current_only':
                    info={k:v for k,v in info.items() if k not in ('previous_question','retention')}
                elif ablation=='results_only':
                    info={'interpretations':{k:{name:c[name] for name in ('rows','sample')}
                                             for k,c in info['interpretations'].items()}}
                else:
                    raise ValueError(ablation)
                message=(info,*mapping)
            shared=fourth(dict(base,execution_observations=message[0])) if message else control
            trace.append(dict(donors=donors,control=control,shared=shared,message=message))
        write(path,trace)
        print(ds,did,'complete',flush=True)
    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','24'))) as pool:
            list(pool.map(work,ids))
    finally:
        for model in models:
            model.close()

if __name__=='__main__':
    run(sys.argv[1])
