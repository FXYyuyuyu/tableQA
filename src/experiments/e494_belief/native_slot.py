"""Live matched forks of native P7, preserving its prompts and private prefix."""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
H=Path(__file__).resolve().parent; X=H.parent
ds=sys.argv[1]
sys.path.insert(0,str(next(X.glob('e482_*'))))
from empty482 import G,commit,configure,native,setup_slots
from common482 import chains,snapshots,read,write
from waves import packet
from common479 import groups,signature
def main():
    panel=read(H/f'panel_{ds}_full.json')['rows']
    cal=read(next(X.glob('e448*/calibration_'+ds+'.json')))
    selected=[]
    for r in panel:
        sql=cal[r['i']-1]['sqls']; gs=groups(ds,r['db'],sql,range(6))
        if len(gs)<2 or signature(ds,r['db'],sql[6])==signature(ds,r['db'],sql[gs[0][0]]):continue
        selected.append(dict(r,prior=[dict(sql=sql[g[0]],votes=len(g)) for g in gs[:2]]))
    rows=selected[:24];ids={r['did'] for r in rows}
    archive={d['did']:d for d in snapshots(ds) if d['did'] in ids}
    tok,cfgs,prompts=setup_slots(ds,[6]);cfg=cfgs[6];native.HERE=H
    for folder in (H/'requests'/ds,H/'requests'/'p7'/ds):folder.mkdir(parents=True,exist_ok=True)
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=2) for p in (8017,8018)]
    def work(r):
        did,t,db=r['did'],r['tid'],r['db']
        history=[chains(step)[6] for step in archive[did]['turns'][:t]]
        dialog=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in r['q']])
        notes=[];r['requests']={}
        for count,arm in enumerate(('blind','first','both')):
            if count:
                anchor=r['prior'][count-1];p=packet(ds,db,anchor['sql'])
                notes.append(dict(votes=anchor['votes'],**{k:v for k,v in p.items() if k!='sql'}))
            hint='' if not notes else 'Previous question: other chains obtained the following database observations. Resolve the current reference independently. '+json.dumps(notes,ensure_ascii=False)
            state=G.DialogueState(dialog_id=did,db_id=db,commits=[commit(x) for x in history])
            configure(cfg,db)
            client=native.SingleCall(models[int(did)%2],tok,cfg,hint,'p7/'+ds)
            G._run_turn(cfg,client,prompts[6],state,int(did),dialog,t)
            key='p7_'+client.key;write(H/'requests'/ds/(key+'.json'),dict(sql=state.commits[-1].pred_sql))
            r['requests'][arm]=key
    try:
        with ThreadPoolExecutor(12) as pool:list(pool.map(work,rows))
    finally:
        for m in models:m.close()
    write(H/f'panel_{ds}_native.json',dict(eligible=len(selected),rows=rows))
if __name__=='__main__':main()
