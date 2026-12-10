"""Ablate direct and counterfactual evidence for counting a previously displayed population."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path[:0]=[str(EXPS/'e442_evidence_delta'),str(EXPS/'e441_typed_list'),str(EXPS/'e438_rowset_generation')]
from evidence import Schema
import generate as gen
from typed_state import update,base

MEANING="""Interpret the CURRENT question in its dialogue. Does it explicitly ask to count each displayed row of the preceding answer? The prior SQL shape is only a prediction. Distinguish output rows from counting a named entity, a distinct attribute, a base table, or new groups. Reply only as JSON {"unit":"displayed_rows|other|unclear","quote":"a contiguous excerpt of the current question"}. Choose unclear when the text does not settle the unit and population."""
CONTRAST="""Resolve two hypothetical changes separately from the earlier user questions, current question and prior predicted structure. (1) Suppose one more entity of the type named in the current question exists but is outside the previous answer's population. Is it excluded from the requested count or included? (2) If two rows of the earlier display describe the same entity, does the current question explicitly count the two displayed rows or count the entity/attribute instead? Use unclear when a change is inapplicable or the user's words leave the answer open. Reply only as JSON {"outside":"excluded|included|unclear","duplicate":"two_rows|entity_or_attribute|unclear","quote":"a contiguous excerpt of the current question supporting the interpretation"}. Do not give SQL."""


def decision(kind,context,port):
    msgs=[dict(role='system',content=MEANING if kind=='meaning' else CONTRAST),
          dict(role='user',content=json.dumps(context,ensure_ascii=False,separators=(',',':')))]
    key,packet=gen.request(kind,msgs,180,port,HERE)
    try:
        obj=json.loads(packet['text']) if packet['finish']=='stop' else None
    except ValueError:
        obj=None
    valid=isinstance(obj,dict) and isinstance(obj.get('quote'),str) and bool(obj['quote'].strip()) and obj['quote'] in context['current_question']
    accepted=bool(valid and (obj.get('unit')=='displayed_rows' if kind=='meaning' else
                             obj.get('outside')=='excluded' and obj.get('duplicate')=='two_rows'))
    return dict(request=key,response=obj,valid=bool(valid),accepted=accepted)


def run(ds,g,schema,columns):
    did,db=g['did'],g['db']
    folder=HERE/'dialogs'
    dest=folder/f'{ds}-{did}.json'
    if dest.exists():
        return gen.read(dest)
    arms=('hard','meaning','contrast')
    previous={a:['']*7 for a in arms}
    history=[]
    records=[]
    for j,t in enumerate(g['turns']):
        chains=t['arms']['independent']['chains']
        q=chains[2]['question']
        assert all(c['question']==q for c in chains)
        for k,c in enumerate(chains):
            raw=c['pred_sql']
            for a in arms:
                last=previous[a][k]
                previous[a][k]=raw
                if not j or not base.COUNT.fullmatch(q.split('|')[-1].strip()):
                    continue
                proposed,why,_,origin=update(q,raw,last,None,j,columns,schema.database,False)
                if why!='count_list' or proposed==raw:
                    continue
                assert origin==j-1
                shape,bindings=schema.snapshot(last,history[-1])
                context=dict(previous_user_questions=history,source_turn=j,prior_predicted_shape=shape,
                             grounded_bindings=bindings,current_question=q)
                decisions={}
                if a!='hard':
                    decisions['meaning']=decision('meaning',context,8017+int(did)%2)
                if a=='contrast' and decisions['meaning']['accepted']:
                    decisions['sensitivity']=decision('sensitivity',context,8017+int(did)%2)
                use=all(r['accepted'] for r in decisions.values())
                if use:
                    previous[a][k]=proposed
                records.append(dict(arm=a,did=did,tid=j,db=db,slot=k,question=q,source_sql=last,
                                    before=raw,after=previous[a][k],proposed=proposed,decisions=decisions))
        history.append(q)
    gen.write(dest,records)
    return records


def main():
    for f in ('dialogs','requests','hard','meaning','contrast'):
        (HERE/f).mkdir(exist_ok=True)
    for ds in gen.RUNS:
        records=[json.loads(l) for l in (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()]
        schemas={}
        for meta in gen.read(gen.ROOT/'data'/ds/'tables.json'):
            db=meta['db_id']
            cols=defaultdict(list)
            for i,c in meta['column_names_original']:
                if i>=0:
                    cols[meta['table_names_original'][i].lower()].append(c)
            schemas[db]=Schema(meta,gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')),cols
        with ThreadPoolExecutor(12) as workers:
            logs=[r for group in workers.map(lambda g:run(ds,g,*schemas[g['db']]),records) for r in group]
        gen.write(HERE/f'cases_{ds}.json',logs)
        for a in ('hard','meaning','contrast'):
            edits=[r for r in logs if r['arm']==a and r['before']!=r['after']]
            gen.write(HERE/a/f'candidates_{ds}.json',dict(changes=edits))
            print(ds,a,len(edits),flush=True)

if __name__=='__main__':
    main()
