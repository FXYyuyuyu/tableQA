"""Port e521 condition cards to two native donors and a single P7 receiver."""
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e520_fixed_receiver"))
import generate520 as gen

DS = "cosql"
SLOTS = (0,5,6)
ARMS = ("control", "pulse")


def first_gate(dialog):
    for tid, turn in enumerate(dialog["turns"][1:], 1):
        sql = gen.sqls(gen.chains(turn))
        donor = [sql[k] for k in SLOTS[:2]]
        a,b = [gen.execute(DS, dialog["db"], q) for q in donor]
        if a[0]==b[0]=="ok" and a[1]!=b[1]:
            return tid, donor


def plan():
    all_dialogs = {d["did"]:d for d in gen.snapshots(DS)}
    active = {did:gate for did,d in all_dialogs.items() if (gate:=first_gate(d))}
    missing = gen.read(HERE/"lost_dialogues.json")
    natural = sorted(set(active)-missing.keys(),key=lambda x:hashlib.sha256(f"525/{x}".encode()).digest())[:24]
    target = sorted(set(active)&missing.keys(), key=int)
    index = {d:dict(first=active[d][0],donors=active[d][1],panel="loss" if d in target else "natural")
             for d in target+natural}
    gen.write(HERE/"transfer_plan.json", dict(eligible_dialogues=len(active), selected=index, loss_ineligible=sorted(missing.keys()-active.keys(), key=int)))
    return all_dialogs, index


def run():
    all_dialogs, index = plan()
    folder = HERE/"generation"
    folder.mkdir(exist_ok=True)
    gen.native.HERE = folder
    (folder/"requests"/DS).mkdir(parents=True,exist_ok=True)
    tok, cfg, prompt = gen.setup(DS,"train")
    models = [gen.OpenAI(base_url=f"http://127.0.0.1:{p}/v1",api_key="EMPTY",max_retries=1,timeout=500)
              for p in (8017,8018)]

    def generate(did):
        dst=folder/f"{did}.json"
        d = all_dialogs[did]
        first, options = (index[did][k] for k in ("first","donors"))
        if dst.exists():
            assert len(gen.read(dst)) == len(d["turns"])-first
            return
        traces=[gen.chains(t) for t in d["turns"]]
        db=d["db"]
        questions=[t[0]["question"] for t in traces]
        conversation=dict(database_id=db,interaction=[dict(utterance=q,query="") for q in questions])
        prefix=[gen.commit(t[6]) for t in traces[:first]]
        states={arm:gen.G.DialogueState(dialog_id=did,db_id=db,commits=list(prefix)) for arm in ARMS}
        model=models[int(did)%2]
        out=[]
        for tid in range(first,len(traces)):
            row={"tid":tid}
            for arm,state in states.items():
                hint=gen.message(DS,did,db,tid,options,None," ".join(questions[:tid+1]),questions[tid]) if tid==first and arm=="pulse" else ""
                client=gen.native.SingleCall(model,tok,cfg,hint,DS)
                gen.configure(cfg,db)
                trace=gen.G._run_turn(cfg,client,prompt,state,int(did),conversation,tid)
                assert client.key and len(state.commits)==tid+1
                row[arm]=dict(sql=trace["pred_sql"] or "",request=client.key)
            out.append(row)
        gen.write(dst,out)
        print("SAVED",did,index[did]["panel"],flush=True)

    try:
        with ThreadPoolExecutor(int(os.environ.get("WORKERS","16"))) as pool:
            list(pool.map(generate,index))
    finally:
        for m in models:m.close()


if __name__=="__main__":
    run()
