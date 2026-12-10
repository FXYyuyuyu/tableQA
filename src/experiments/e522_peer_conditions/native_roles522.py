"""Same paired peer-information ablation with the project's native generators."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
import native522 as base
import expanded522 as obs

H=base.H/"native_roles"
H.mkdir(exist_ok=True)
def panel(ds):
    return base.panel(ds,48,24)


def run(ds, *, slots=(6,2,1), roles=None, routing=None, output=H):
    sys.path.insert(0,str(base.H.parent/"e482_niche_mutation"))
    from empty482 import G,configure,native,setup_slots
    roles=roles or ("Resolve the current referent.","Check inherited versus changed entity membership.","Plan the requested output unit and returned fields.")
    native.HERE=output
    tok,configs,prompts=setup_slots(ds,slots)
    out=output/ds
    out.mkdir(exist_ok=True)
    (output/"requests"/ds).mkdir(parents=True,exist_ok=True)
    models=[OpenAI(base_url=f"http://localhost:{port}/v1",api_key="EMPTY",timeout=500) for port in (8017,8018)]
    base.relevance=obs.relevance
    def work(dialog):
        did,rows=dialog
        path=out/f"{did}.json"
        if path.exists():
            assert len(base.read(path))==len(rows)
            return
        db=rows[0]["db"]
        conv=dict(database_id=db,interaction=[dict(utterance=r["q"],query="") for r in rows])
        states={a:[G.DialogueState(dialog_id=did,db_id=db) for _ in slots] for a in ("own",*(routing or {"peer":base.route}))}
        record=[]
        for tid,row in enumerate(rows):
            step={}
            for arm,states3 in states.items():
                prev=record[-1][arm] if tid else []
                q=row["q"].split("|")[-1].strip()
                edges=(routing or {"peer":base.route})[arm](prev,q) if tid and arm!="own" else {}
                dest=[]
                for k,slot in enumerate(slots):
                    own=prev[k]["facts"] if tid else []
                    borrowed=[edges[k][1]] if k in edges else []
                    hint=roles[k]+" Keep your native response format."
                    if own or borrowed:
                        hint+=" Verify relevance against the new user request. Observations from the previous turn: "+json.dumps(own+borrowed,ensure_ascii=False)
                    cfg=configs[slot]
                    configure(cfg,db)
                    llm=native.SingleCall(models[(int(did)+k)%2],tok,cfg,hint,ds)
                    tr=G._run_turn(cfg,llm,prompts[slot],states3[k],int(did),conv,tid)
                    sql=tr["pred_sql"] or ""
                    assert llm.key and len(states3[k].commits)==tid+1
                    dest.append(dict(request=llm.key,sql=sql,facts=obs.facts(ds,db,sql,row["q"]) if sql else [],
                                     source=edges[k][0] if k in edges else None,borrowed=borrowed))
                step[arm]=dest
            record.append(step)
        base.write(path,record)
        print("saved",ds,did,flush=True)
    try:
        with ThreadPoolExecutor(12) as pool:list(pool.map(work,panel(ds)))
    finally:
        for model in models:model.close()


if __name__=="__main__":run(sys.argv[1])
