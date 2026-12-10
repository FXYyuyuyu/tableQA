"""Paired one-step interventions on private Qwen dialogue nodes."""
import hashlib
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e482_*'))))
from niche482 import call,chains,commit,native,setup_slots,snapshots

def rank(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).digest()

def run(ds):
    # One second turn per dialogue; all choices use only IDs.
    ids=sorted([d['did'] for d in snapshots(ds) if len(d['turns'])>=2],key=lambda d:rank(509,ds,d))[:32]
    docs=[d for d in snapshots(ds) if d['did'] in ids]
    native.HERE=HERE
    (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
    tok,cfgs,prompts=setup_slots(ds,range(7))
    models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=600,max_retries=2) for p in (8017,8018)]
    def work(d):
        did,db=d['did'],d['db'];dst=HERE/f'{ds}-{did}.json'
        if dst.exists():return
        old,now=[chains(t) for t in d['turns'][:2]]
        pair=min(itertools.combinations(range(7),2),key=lambda pair:rank(509,ds,did,*pair))
        dialog=dict(database_id=db,interaction=[dict(utterance=t[0]['question'],query='') for t in [old,now]])
        out={}
        for a in ('control','sql','node'):
            values=[]
            for k,j in [pair,pair[::-1]]:
                h=[commit(old[k])]; other=commit(old[j])
                view=h if a=='control' else [other] if a=='node' else native.view(h,'x',other.pred_sql)
                state,key=call(ds,did,db,1,k,dialog,h,view,cfgs[k],prompts[k],tok,models)
                values.append(dict(sql=state[-1].pred_sql,key=key))
            out[a]=values
        native.dump(dst,dict(did=did,db=db,pair=pair,arms=out))
    with ThreadPoolExecutor(12) as ex:list(ex.map(work,docs))
    for model in models:model.close()
if __name__=='__main__':run(sys.argv[1])
