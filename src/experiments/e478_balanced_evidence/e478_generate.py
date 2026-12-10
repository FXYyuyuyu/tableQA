"""Two-wave, native-slot conditional exchange on complete natural two-turn dialogues."""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path[:0]=[str(EXPS/'e477_seven_call_evidence'),str(EXPS/'e476_evolutionary_chains')]
from e477_common import CORE,WAVE,DATASETS,ROOT,execute,ranked_groups,read,write
from waves import difference,packet
import generate as native
from mtsql.state.dialogue import TurnCommit

G=native.G
ARMS=('control','balanced','niches','current')
REFERENCE=re.compile(r'\b(?:this|that|these|those|them|their|same|such|previous|earlier|above|it|ones)\b',re.I)


def read_dialogues(ds):
    for row in native.archive(ds):
        if len(row['turns'])==2:
            yield row


def eligibility(ds,db,sqls):
    groups=ranked_groups(ds,db,sqls,CORE)
    if len(groups)<2:
        return []
    win,alt=groups[:2]
    return groups[:2] if len(win)-len(alt)<=1 or execute(ds,db,sqls[win[0]])[0]=='empty' else []


def hints(ds,db,q,parents,current,groups,arm):
    if arm=='control':
        return ['','']
    current_packets=[packet(ds,db,current[g[0]]) for g in groups]
    previous=[]
    if arm!='current' and REFERENCE.search(q):
        p=ranked_groups(ds,db,parents,range(7))
        previous=[packet(ds,db,parents[g[0]]) for g in p[:2]
                  if len(g)>=2 and execute(ds,db,parents[g[0]])[0]=='ok']
    responsibilities=[
        'Independently identify the operation requested now, its target population, and how the latest utterance modifies prior constraints.',
        'Independently identify every requested output field and its role. Check entity granularity and distinguish filtering, ordering and displayed attributes.'
    ]
    out=[]
    for i,role in enumerate(responsibilities):
        options=current_packets if i==0 else list(reversed(current_packets))
        payload={'latest_user_question':q,'previous_turn_interpretations':previous}
        if arm in ('balanced','current'):
            payload.update(current_proposals=options,
                           structural_difference=difference(options[0]['sql'],options[1]['sql']))
        else:
            payload['current_proposal']=options[0]
        out.append(role+' Treat each displayed SQL as a revisable hypothesis. Result samples are partial.'
                   ' Check the exact latest wording and the schema. Output in your original required format.\n'
                   +json.dumps(payload,ensure_ascii=False))
    return out


def generate(ds,workers):
    from openai import OpenAI
    data=list(read_dialogues(ds))
    assert len(data)=={'sparc':131,'cosql':65}[ds]
    (HERE/'dialogs').mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    native.HERE=HERE
    tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    configs={k:G.RunConfig.from_yaml(str(ROOT/f'src/runs/{native.gen.RUNS[ds][k]}/config.yaml')) for k in WAVE}
    drop=configs[WAVE[0]].demo_drop
    assert all(c.demo_drop==drop and c.history_mode=='response' for c in configs.values())
    G.TR._DROP=set(read(ROOT/drop)) if drop else set()
    prompters={k:G.make_prompter(c) for k,c in configs.items()}
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',max_retries=0,timeout=600)
            for p in (8017,8018)]

    def work(record):
        did,db=record['did'],record['db']
        target=HERE/'dialogs'/f'{ds}-{did}.json'
        existing=read(target)['arms'] if target.exists() else {}
        if set(ARMS)<=set(existing):
            return
        parents,current=(t['arms']['independent']['chains'] for t in record['turns'])
        prev=[c['pred_sql'] for c in parents]
        raw=[c['pred_sql'] for c in current]
        q=current[0]['question']
        previous=parents[0]['question']
        eligible=eligibility(ds,db,raw)
        utterances=dict(database_id=db,interaction=[dict(utterance=s,query='') for s in (previous,q)])
        branches=dict(existing)
        for arm in ARMS:
            if arm in existing:
                continue
            sqls=list(raw)
            keys={}
            if eligible:
                notes=hints(ds,db,q,prev,raw,eligible,arm)
                for k,note in zip(WAVE,notes):
                    p=parents[k]
                    state=G.DialogueState(dialog_id=did,db_id=db,commits=[
                        TurnCommit(0,p['question'],p['pred_sql'],p['response'],p['sql_state'])])
                    cfg=configs[k]
                    model=models[(int(did)+k)%2]
                    client=native.SingleCall(model,tok,cfg,note,ds)
                    G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
                    G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                    G.TR._TLS.excl=None
                    G._run_turn(cfg,client,prompters[k],state,int(did),utterances,1)
                    assert client.key
                    sqls[k]=state.commits[-1].pred_sql
                    keys[k]=client.key
            branches[arm]=dict(sqls=sqls,keys=keys)
        write(target,dict(did=did,db=db,previous=prev,archived=raw,groups=eligible,arms=branches))
        print('DONE',ds,did,bool(eligible),flush=True)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work,data))
    finally:
        for model in models:
            model.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    generate(args.dataset,args.workers)
