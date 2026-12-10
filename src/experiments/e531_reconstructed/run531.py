"""Equal-budget pilot of three reconstructed candidate-generation paths."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
import re
from pathlib import Path
import sys

from evidence import axis_messages, select_message

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e526_specialized_trio'))
from generate526 import dialogs, setup_slots, G, native, OpenAI, configure
from policy526 import SLOTS, ARMS
from mtsql.gen.structured import _value_hint_line

BASE_HINTS=(
    'For entity names and values, check the exact schema column, the intended entity key, and whether a join would duplicate an entity. Distinguish displayed fields from filters.',
    'Identify the requested action before editing. Check projection, membership, rank direction and cardinality as distinct operations. Keep an earlier restriction only when the user still relies on it. Use a set operation for a population and a scalar subquery only for one value.',
    'Rebuild one self-contained request from the user dialogue. Use the latest explicit clarification and disregard rejected interpretations. Translate that request directly into the final SQL. Keep your native response format.',
)
EDIT_WORDING=re.compile(r"\b(?:also (?:show|include|display|give|list)|replace|instead|same (?:ones|people|customers)|sort (?:those|these|them)|only show (?:those|these)|remove|exclude|without)\b",re.I)
SHARING=(
    'The following observations record how executable candidate interpretations use fields. Verify '
    'whether each role matches the latest question and its referent. A field used only to filter, '
    'group or rank need not be displayed. Treat earlier fields as historical hypotheses. Each '
    'interpretation can be wrong. Resolve the request yourself and keep your normal output format.\n'
)

def panel(ds, data):
    # Select across databases before looking at any outcomes. Include deeper conversations.
    by_db={}
    for did,rows in data.items():
        if len(rows)>=3:
            by_db.setdefault(rows[0]['db'],[]).append(did)
    order=lambda s: hashlib.sha256(f'531/{ds}/{s}'.encode()).digest()
    for ids in by_db.values():
        ids.sort(key=order)
    breadth=sorted(by_db,key=order)
    selected=[]
    while len(selected)<24:
        for database in breadth:
            if by_db[database]:
                selected.append(by_db[database].pop(0))
                if len(selected)==24:
                    break
    return selected

def run(ds):
    data=dialogs(ds)
    ids=panel(ds,data)
    use_axes=os.getenv('AXIS_WITNESS')=='1'
    dispatch=os.getenv('FALLBACK_EDIT')=='1'
    output=HERE/'dispatch' if dispatch else HERE/'axes' if use_axes else HERE
    route=axis_messages if use_axes else select_message
    with_messages=os.getenv('E531_PRIVATE_ONLY')!='1'
    folder=output/'rollouts'/ds
    folder.mkdir(parents=True,exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=HERE
    # A fuses P2's one-call plan, P1's lessons and P4's answer-shape contract.
    # B fuses P3's private SQL edit with P6's operation checklist.
    # C retains P7's rewrite bank, removes previous SQL, and rebuilds from dialogue.
    tok,cfgs,prompts=setup_slots(ds,(1,2,5,6) if dispatch else (1,2,6))
    for slot in (0,3,4):
        cfgs[slot]=G.RunConfig.from_yaml(str(native.gen.R/'src'/'runs'/native.gen.RUNS[ds][slot]/'config.yaml'))
    configs=(
        replace(cfgs[1],lesson_bank=cfgs[0].lesson_bank,lesson_scope=cfgs[0].lesson_scope,
                answer_shape=cfgs[3].answer_shape,answer_shape_scope=cfgs[3].answer_shape_scope),
        replace(cfgs[2],think=cfgs[4].think,chain_shape_fix=True,answer_shape=True,answer_shape_scope='all'),
        replace(cfgs[6],chainrw_prev_sql=False,chainrw_checklist=False,chain_shape_fix=True),
    )
    assert configs[0].plan_single_call
    # For these paradigms the prompter supplies the schema, slot recipes bring their own examples.
    op_prompt=prompts.get(5)
    prompts=tuple(prompts[k] for k in (1,2,6))
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=1)
            for p in (8017,8018)]
    (output/f'plan_{ds}.json').write_text(json.dumps(ids,indent=2))
    def work(did):
        target=folder/f'{did}.json'
        if target.exists():
            assert len(json.loads(target.read_text()))==len(data[did])
            return
        rows=data[did]
        db=rows[0]['db']
        conv=dict(database_id=db,interaction=[dict(utterance=r['q'],query='') for r in rows])
        fresh=lambda:G.DialogueState(dialog_id=did,db_id=db)
        private=[fresh(),fresh()]
        recipients={a:fresh() for a in ARMS}
        result=[]
        def call(k,tid,state,augmentation):
            cfg,prompt,hint=configs[k],prompts[k],BASE_HINTS[k]
            if dispatch and k==1 and not (tid and EDIT_WORDING.search(rows[tid]['q'].split('|')[-1])):
                cfg,prompt=cfgs[5],op_prompt
                hint='Derive the operations requested in the current question. Only keep earlier restrictions that still apply. Keep the native output format.'
            llm=native.SingleCall(models[(int(did)+k)%len(models)],tok,cfg,hint+augmentation,ds)
            configure(cfg,db)
            trace=G._run_turn(cfg,llm,prompt,state,int(did),conv,tid)
            assert llm.key and len(state.commits)==tid+1
            return dict(slot=SLOTS[k]+1,request=llm.key,sql=trace['pred_sql'] or '',own=[],borrowed=[],source=None)
        for tid,row in enumerate(rows):
            hints=_value_hint_line(ds,db,row['q'],max_items=4) if cfgs[3].value_hints else ''
            additions=('\n'+hints if hints else '', '')
            donors=[call(k,tid,state,additions[k]) for k,state in enumerate(private)]
            current,prior=route(ds,db,did,tid,row['q'],[t['sql'] for t in donors],
                                         [t['sql'] for t in result[-1]['roles'][:2]],rows[tid-1]['q']) if tid and with_messages else ([],[])
            arms={}
            for a,state in recipients.items():
                payload={}
                if current and a in ('own','peer'):
                    payload['current_disputed_field_roles']=current
                if a=='peer' and prior:
                    payload['previous_field_roles_touching_current_dispute']=[{k:v for k,v in f.items() if k!='source'} for f in prior]
                # Only user wording is added to the rewrite prompt.
                prefix='\nPrior user questions: '+json.dumps([r['q'] for r in rows[:tid]],ensure_ascii=False) if tid else ''
                tail='\n'+SHARING+json.dumps(payload,ensure_ascii=False) if payload else ''
                item=call(2,tid,state,prefix+tail)
                if a!='roles' and current:
                    item['own']=current
                if a=='peer' and prior:
                    item['source']=donors[prior[0]['source']]['slot']
                    item['borrowed']=prior
                arms[a]=[*donors,item]
            if not tid:
                assert len({a[-1]['request'] for a in arms.values()})==1
            result.append(arms)
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,ensure_ascii=False))
        tmp.replace(target)
        print(ds,did,'complete',flush=True)
    try:
        with ThreadPoolExecutor(int(os.environ.get('WORKERS','20'))) as pool:
            list(pool.map(work,ids))
    finally:
        for model in models:
            model.close()

if __name__=='__main__':
    run(sys.argv[1])
