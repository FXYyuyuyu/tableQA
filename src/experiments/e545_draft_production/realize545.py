"""Post-hoc receiver check after the observed oracle did not realize its draft."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

sys.argv=sys.argv[:1]+['run','sparc']
from run545 import HERE,G,OpenAI,native,configure,setup_slots,read,write
from consume545 import extract_oracle
from drafts545 import parsed
from mtsql.state.dialogue import TurnCommit
from score543 import score


def run():
    ds='sparc'
    # Freeze the known failed consumer example, not a population test.
    case=next(x for x in read(HERE/'consumer_plan_sparc.json') if x['bucket']=='complement')
    did,tid,db=(case[k] for k in ('did','tid','db'))
    row=next(r for r in read(HERE/'scored_rows_sparc.json') if (r['did'],r['tid'])==(did,tid))
    a,b=extract_oracle(ds,db,parsed(ds,db,row['gold']))
    qs=[x['q'] for x in read(HERE/'plan_sparc.json')[did]]
    previous=[TurnCommit(**x['commit']) for x in read(HERE/'rollouts/sparc'/f'{did}-j.json')[:tid]]
    tok,cfg,prompt=setup_slots(ds,(6,))
    port=8017+(int(did)+6)%2
    model=OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=480,max_retries=1)
    native.HERE=HERE
    template=('The following two drafts describe a proposed query. Check that both use the same entity '
              'and that their columns bind. If compatible and consistent with the user request, realize '
              'their SQL clauses faithfully. Keep the projection exactly as shown, including aliases, '
              'and apply all WHERE predicates before grouping. Preserve the exact GROUP BY and HAVING. '
              'Do not replace a displayed field with the entity key. Preserve each stated aggregate '
              'and its scope. If the drafts cannot satisfy the request, solve it independently. '
              'Use your native SELF-CONTAINED and SQL output.')
    def generate(task):
        arm,(r,o)=task
        state=G.DialogueState(dialog_id=did,db_id=db,commits=list(previous))
        packet=dict(relation=r,operation=o)
        hint=template+'\n'+json.dumps(packet,ensure_ascii=False)
        llm=native.SingleCall(model,tok,cfg[6],hint,ds)
        configure(cfg[6],db)
        dialogue=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        G._run_turn(cfg[6],llm,prompt[6],state,int(did),dialogue,tid)
        request=read(HERE/'requests'/ds/f'{llm.key}.json')
        return arm,dict(sql=state.commits[-1].pred_sql or '',usage=request['usage'])
    try:
        with ThreadPoolExecutor(2) as pool:
            outputs=dict(pool.map(generate,[('actual',(case['relation'],case['operation'])),('oracle',(a,b))]))
    finally:
        model.close()
    folder=HERE/'realization_score'
    (folder/'score_cache').mkdir(parents=True,exist_ok=True)
    score.HERE=folder
    query=lambda s:('train',ds,db,s,row['gold'])
    labels=score.label(ds,{query(r['sql']) for r in outputs.values() if r['sql']})
    for result in outputs.values():
        result['TS']=labels.get(query(result['sql']),score.ZERO)['ts']
    write(HERE/'receiver_refinement_sparc.json',dict(did=did,tid=tid,arms=outputs))
    print(outputs,flush=True)

if __name__=='__main__':
    run()
