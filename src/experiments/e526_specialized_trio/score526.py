"""Run frozen selection and suite scoring with resumable candidate and label caches."""
import inspect
import json
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
import sqlparse

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
DATASET = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv)>2 else None
sys.path.insert(0,str(EXPS/"e487_causal_pruning"))
from score487 import ARCHIVE, E, frozen_system, select_rows
sys.path.insert(0,str(EXPS/"e448_cluster_scores"))
from suite_labels import score_job, trial
from policy526 import ARMS, SLOTS

ZERO = dict.fromkeys(("ts","em","ex"),False)
EXPECTED = {"sparc":(420,1233),"cosql":(600,2058)}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)


def save_cache(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    tmp.replace(path)


def extend_timeout(function, old, new):
    source = inspect.getsource(function)
    assert source.count(old)==1
    ns = dict(function.__globals__)
    exec(compile(source.replace(old,new),inspect.getfile(function),"exec"),ns)
    return ns[function.__name__]


def extended_worker():
    import bounded_match
    bounded_match.compare_pair = extend_timeout(bounded_match.compare_pair,"-start>30","-start>120")
    trial.compare_pair = bounded_match.compare_pair


def extended_prepare_worker():
    E.B.init_worker()
    extended_worker()
    E.execute = extend_timeout(E.execute,"-start>10","-start>60")
    E.job_worker = extend_timeout(E.job_worker,"signal.alarm(180)","signal.alarm(480)")
    E.job_worker.__globals__["execute"]=E.execute


def retry_prepare(job):
    return E.job_worker(job)


def prepare(ds, pending, cache):
    folder = HERE/"score_cache"
    folder.mkdir(exist_ok=True)
    path = folder/f"prepare_{ds}.pkl"
    local=pickle.loads(path.read_bytes()) if path.exists() else {}
    cache.update(local)
    missing=sorted(pending-cache.keys())
    print("prepare",ds,len(missing),flush=True)
    errors=[]
    with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
        for n,(job,res) in enumerate(pool.map(E.job_worker,missing,chunksize=1),1):
            if res["error"]:
                errors.append((job,res["error"]))
            else:
                local[job]=res
            if n%100==0:
                save_cache(path,local)
                print("prepared",ds,n,"/",len(missing),flush=True)
    if errors:
        retry={job for job, error in errors if "TimeoutError" in error}
        unresolved=[(job,error) for job,error in errors if job not in retry]
        with ProcessPoolExecutor(2,initializer=extended_prepare_worker) as pool:
            for job,res in pool.map(retry_prepare,retry,chunksize=1):
                if res["error"]:
                    unresolved.append((job,res["error"]))
                else:
                    local[job]=res
        errors=unresolved
    save_cache(path,local)
    if errors:
        write(folder/f"errors_prepare_{ds}.json",errors)
        raise RuntimeError(f"{ds}: {len(errors)} candidates unresolved")
    cache.update(local)


def suite(task):
    try:
        _, r = score_job(task)
        return task, r, None
    except (TimeoutError,MemoryError) as err:
        return task, None, repr(err)


def label(ds, pending):
    folder=HERE/"score_cache"
    path=folder/f"labels_{ds}.pkl"
    local=pickle.loads(path.read_bytes()) if path.exists() else {}
    missing=sorted(pending-local.keys())
    print("label",ds,len(missing),flush=True)
    errors=[]
    with ProcessPoolExecutor(6) as pool:
        for n,(job,result,error) in enumerate(pool.map(suite,missing,chunksize=1),1):
            if error:
                errors.append((job,error))
            else:
                local[job]=result
            if n%100==0:
                save_cache(path,local)
                print("scored",ds,n,"/",len(missing),flush=True)
    if errors:
        unresolved=[]
        with ProcessPoolExecutor(2,initializer=extended_worker) as pool:
            for job,result,error in pool.map(suite,[job for job,_ in errors],chunksize=1):
                if error:
                    unresolved.append((job,error))
                else:
                    local[job]=result
        errors=unresolved
    save_cache(path,local)
    if errors:
        write(folder/f"errors_label_{ds}.json",errors)
        raise RuntimeError(f"{ds}: {len(errors)} scoring labels unresolved")
    return local


def score(ds, limit):
    meta=read(EXPS/f"e383_baseline_interface/pool_{ds}_scoped_values.json")
    refs=read(EXPS/f"e523_compact_roster/rows_full_{ds}.json")
    assert len(meta)==len(refs)==EXPECTED[ds][1]
    folder=HERE/"rollouts"/ds
    found=sorted(folder.glob("*.json"),key=lambda f:int(f.stem))
    if limit is None:
        assert len(found)==EXPECTED[ds][0]
    else:
        assert len(found)>=limit
        found=found[:limit]
    traces={f.stem:read(f) for f in found}
    arms=tuple(ARMS)
    inputs=[];jobs=set()
    for i,row in enumerate(meta):
        did,tid=row["did"],row["tid"]
        if did not in traces:
            continue
        assert (did,tid,row["db"])==(refs[i]["did"],refs[i]["tid"],refs[i]["db"])
        step=traces[did][tid]
        assert set(step)==set(arms) and all([v["slot"] for v in step[a]]==[k+1 for k in SLOTS] for a in arms)
        seq={a:[v["sql"] if len(sqlparse.split(v["sql"]))==1 else "" for v in step[a]] for a in arms}
        jobs.update((ds,s,row["gold"],row["db"]) for candidates in seq.values() for s in candidates)
        inputs.append((i,row,seq))
    cache=pickle.loads((ARCHIVE/"candidate_cache.pkl").read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v["error"])
    for job in jobs:
        if not job[1]:cache[job]=empty
    system=frozen_system()
    prepare(ds,jobs,cache)
    rows=select_rows(ds,inputs,jobs,arms,cache,{ds:{"S":system}})
    key=lambda r,s:("train",ds,r["db"],s,r["gold"])
    pending={key(r,s) for r in rows for a in arms for s in [r["arms"][a]["chosen"],*r["arms"][a]["slots"]] if s}
    grades=label(ds,pending)
    request_info={}
    for (i,src,_),r in zip(inputs,rows):
        for a in arms:
            vals=r["arms"][a]
            vals["label"]=grades[key(r,vals["chosen"])] if vals["chosen"] else ZERO
            vals["ok"]=[bool(s) and grades[key(r,s)]["ts"] for s in vals["slots"]]
            execution=[system._E.get((r["db"],s)) for s in vals["slots"]]
            vals["wrong_pairs"]=sum(
                bool(not vals["ok"][j] and not vals["ok"][k] and execution[j] and execution[k]
                     and execution[j]["sig"]==execution[k]["sig"])
                for j,k in combinations(range(len(SLOTS)),2)
            )
            trace=traces[r["did"]][r["tid"]][a]
            vals["requests"]=[x["request"] for x in trace]
            for req in vals["requests"]:
                if req not in request_info:
                    request_info[req]=read(HERE/"requests"/ds/f"{req}.json")["usage"]
            vals["messages"]=[dict(source=x["source"],recipient=x["slot"],facts=x["borrowed"]) for x in trace if x["borrowed"]]
            vals["own_evidence_slots"]=sum(bool(x["own"]) for x in trace)
        r["arms"]["native_three"]={k:refs[i]["arms"]["P167"][k] for k in ("label","ok","wrong_pairs")}
        r["arms"]["reference_seven"]={k:refs[i]["arms"]["seven"][k] for k in ("label","ok")}
    assert len(rows)==sum(map(len,traces.values()))
    report=summarize(rows,request_info)
    report["full_mirror"]=limit is None
    suffix=f"_partial{limit}" if limit is not None else ""
    write(HERE/f"rows_{ds}{suffix}.json",rows)
    write(HERE/f"report_{ds}{suffix}.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


def summarize(rows, request_info):
    dialogs=defaultdict(list)
    for r in rows:dialogs[r["did"]].append(r)
    scores={}
    keys=list(rows[0]["arms"])
    for a in keys:
        totals=Counter()
        stats=defaultdict(set)
        for did, turns in dialogs.items():
            for metric in ("em","ex","ts"):
                f=[r["arms"][a]["label"][metric] for r in turns]
                totals[f"qm_{metric}"]+=sum(f)
                totals[f"im_{metric}"]+=all(f)
            totals["coverage"]+=sum(any(r["arms"][a]["ok"]) for r in turns)
            totals["dialogues_covered"]+=all(any(r["arms"][a]["ok"]) for r in turns)
            if a!="reference_seven":
                totals["wrong_pairs"]+=sum(r["arms"][a]["wrong_pairs"] for r in turns)
            if a in ARMS or a=="native_three":
                for r in turns:
                    v=r["arms"][a]
                    for slot, ok in zip(SLOTS,v["ok"]):
                        totals[f"P{slot+1}_ts"]+=ok
                        totals[f"P{slot+1}_unique_ts"]+=ok and sum(v["ok"])==1
                    totals["both_wrong_pairs"]+=sum(not v["ok"][j] and not v["ok"][k]
                                                     for j,k in combinations(range(len(SLOTS)),2))
                    if a=="native_three":
                        continue
                    totals["model_calls"]+=len(v["requests"])
                    totals["own_evidence_slots"]+=v["own_evidence_slots"]
                    totals["message_turns"]+=bool(v["messages"])
                    for message in v["messages"]:
                        label=f"{message['source']}->{message['recipient']}"
                        totals[label]+=1
                        stats[label].add(did)
                    for req in v["requests"]:
                        for field in ("prompt_tokens","completion_tokens"):
                            totals[field]+=request_info[req][field]
        scores[a]=dict(totals,edges_dialogues={name:len(v) for name,v in stats.items()})
    comparison={}
    first={d:next((r["tid"] for r in rs if r["arms"]["peer"]["messages"]),None) for d,rs in dialogs.items()}
    draws=np.random.default_rng(526).integers(len(dialogs),size=(10000,len(dialogs)))
    lengths=np.array([len(v) for v in dialogs.values()])
    for a,b in (("roles","native_three"),("own","roles"),("peer","own"),("roles","reference_seven"),
                ("own","reference_seven"),("peer","reference_seven")):
        c=Counter(); diffs=[]; flips=[]
        for did,turns in dialogs.items():
            aa=[r["arms"][a]["label"]["ts"] for r in turns]
            bb=[r["arms"][b]["label"]["ts"] for r in turns]
            im=int(all(aa))-int(all(bb))
            diffs.append((sum(aa)-sum(bb),im))
            c["im_win"]+=im>0; c["im_loss"]+=im<0
            for r,x,y in zip(turns,aa,bb):
                av,bv=(r["arms"][k] for k in (a,b))
                cover=int(any(av["ok"]))-int(any(bv["ok"]))
                c["coverage_gain"]+=cover>0; c["coverage_loss"]+=cover<0
                if x!=y:
                    win=x and not y
                    c["qm_win" if win else "qm_loss"]+=1
                    if a=="peer" and b=="own":
                        assert first[did] is not None and r["tid"]>=first[did]
                        phase="first_message" if r["tid"]==first[did] else "later_message" if av["messages"] else "later_no_message"
                        c[f"{phase}_{'win' if win else 'loss'}"]+=1
                        flips.append(dict(did=did,tid=r["tid"],win=win,phase=phase))
        joint=np.array(diffs)[draws].sum(axis=1)
        ci=np.percentile(joint*100/np.column_stack((lengths[draws].sum(axis=1),np.full(len(draws),len(dialogs)))),[2.5,97.5],axis=0).T.tolist()
        comparison[f"{a}-{b}"]=dict(counts=c,qm_ci_pp=ci[0],im_ci_pp=ci[1],flips=flips)
    return dict(dialogues=len(dialogs),turns=len(rows),unique_requests=len(request_info),scores=scores,comparisons=comparison)


if __name__=="__main__":
    score(DATASET,LIMIT)
