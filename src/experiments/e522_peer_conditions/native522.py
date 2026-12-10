"""Three private trajectories with optional, previous-turn-only evidence edges."""
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import httpx
import sqlglot
from sqlglot import exp

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
ROLES = (
    "Resolve the referent and rewrite the latest request as a self-contained question.",
    "Identify qualifying entities and how their membership or filters change from the previous turn.",
    "Specify the unit of an output row, exact returned fields, and what is only used for grouping or ranking.",
)
REF = re.compile(r"\b(these|those|their|them|among|same|each of|for each of)\b",re.I)
RESET = re.compile(r"\b(instead|except|excluding|regardless|ignore|without)\b",re.I)


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    tmp.replace(p)


def connect(ds, db):
    path = ROOT/"data"/ds/"database"/db/(db+".sqlite")
    return sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)


@lru_cache(None)
def schema(ds,db):
    with connect(ds,db) as con:
        tables=con.execute("select name,sql from sqlite_master where type='table' and name not like 'sqlite_%' order by name").fetchall()
        pk={}
        for name,_ in tables:
            cols=con.execute('pragma table_info("'+name.replace('"','""')+'")').fetchall()
            keys=[col[1].lower() for col in cols if col[5]]
            if len(keys)==1:
                pk[name.lower()]=keys[0]
        return "\n".join(s for _,s in tables if s),pk


def mentioned(words,term):
    return bool(term and re.search(r"(?<!\w)"+re.escape(term)+r"(?!\w)",words,re.I))


def facts(ds,db,sql,q):
    """Only report observations with unambiguous single-table provenance."""
    try:
        tree=sqlglot.parse_one(sql,read="sqlite")
        if not isinstance(tree,exp.Select) or len(list(tree.find_all(exp.Select)))!=1:
            return []
        tables=list(tree.find_all(exp.Table))
        if len(tables)!=1:
            return []
        table=tables[0].name.lower()
        with connect(ds,db) as con:
            end=time.monotonic()+2
            con.set_progress_handler(lambda:int(time.monotonic()>end),1000)
            cur=con.execute(sql)
            rows=cur.fetchmany(13)
            if not rows:
                return []
        found=[]
        for i,node in enumerate(tree.expressions):
            col=node.unalias()
            if isinstance(col,exp.Column) and col.name!="*":
                name=col.name.lower()
                found.append(dict(kind="field",column=name,table=table))
                if schema(ds,db)[1].get(table)==name and len(rows)<=12 and all(r[i] is not None for r in rows) and not any(isinstance(r[i],bytes) for r in rows):
                    found.append(dict(kind="entity_keys",column=name,table=table,values=sorted({r[i] for r in rows},key=str)))
        where=tree.args.get("where")
        def conjuncts(node):
            if isinstance(node,exp.And):
                yield from conjuncts(node.this)
                yield from conjuncts(node.expression)
            else:
                yield node
        if where:
            for node in conjuncts(where.this):
                if isinstance(node,exp.EQ) and isinstance(node.this,exp.Column) and isinstance(node.expression,exp.Literal):
                    v=node.expression.this
                    if mentioned(q,v):
                        found.append(dict(kind="spoken_filter",table=table,column=node.this.name.lower(),value=v))
        return found
    except (sqlglot.errors.SqlglotError,sqlite3.Error,ValueError,IndexError):
        return []


def relevance(f,q):
    if RESET.search(q):
        return 0
    name=f["column"].replace("_"," ")
    if f["kind"]=="spoken_filter":
        return 3 if mentioned(q,f["value"]) else 1 if REF.search(q) else 0
    if f["kind"]=="entity_keys":
        return 2 if REF.search(q) else 0
    return 2 if mentioned(q,name) else 0


def route(prev,q):
    choices=[]
    for j,src in enumerate(prev):
        for f in src["facts"]:
            if f in src["borrowed"]:
                continue
            rank=relevance(f,q)
            if not rank:
                continue
            for k,dst in enumerate(prev):
                if k==j or f in dst["facts"]:
                    continue
                # Require a different observation on the same dimension, or the
                # same table already present in the receiver's own observations.
                if not any(v["kind"]==f["kind"] or v["table"]==f["table"] for v in dst["facts"]):
                    continue
                choices.append((-rank,(k-j)%3,key(f),j,k,f))
    edges={}
    used=set()
    for _,_,finger,j,k,f in sorted(choices,key=lambda x:x[:-1]):
        if k not in edges and finger not in used:
            edges[k]=(j,f);used.add(finger)
    return edges


def panel(ds, start=0, size=48):
    rows=read(H.parent/"e383_baseline_interface"/f"pool_{ds}_scoped_values.json")
    groups=defaultdict(list)
    for r in rows:
        groups[r["did"]].append({k:r[k] for k in ("tid","db","q")})
    ids=sorted(groups,key=lambda d:key([522,ds,d]))[start:start+size]
    return [(d,groups[d]) for d in ids]


def run(ds, *, output=H, selected_panel=panel):
    folder=output/ds
    folder.mkdir(exist_ok=True)
    cache=output/"requests"/ds
    cache.mkdir(parents=True,exist_ok=True)
    def work(task):
        did,rows=task
        target=folder/f"{did}.json"
        if target.exists():
            assert len(read(target))==len(rows)
            return
        history={a:[[],[],[]] for a in ("own","peer")}
        result=[]
        for tid,r in enumerate(rows):
            assert r["tid"]==tid
            db=r["db"]; q=r["q"].split("|")[-1].strip()
            step={}
            for arm,chains in history.items():
                prev=[chain[-1] for chain in chains] if tid else []
                edges=route(prev,q) if tid and arm=="peer" else {}
                outputs=[]
                for k,chain in enumerate(chains):
                    borrowed=[edges[k][1]] if k in edges else []
                    own=prev[k]["facts"] if tid else []
                    ctx=dict(schema=schema(ds,db)[0],questions=[t["q"] for t in rows[:tid+1]],
                             private_history=[dict(plan=x["plan"],sql=x["sql"]) for x in chain],
                             previous_observations=own+borrowed)
                    msg=ROLES[k]+" Write one short plan line, then one complete SQLite SELECT query inside a sql code block. Previous observations describe only the previous turn. Check whether the current user request still needs them."
                    body=dict(model="Qwen3-8B",messages=[dict(role="system",content=msg),dict(role="user",content=json.dumps(ctx,ensure_ascii=False))],
                              temperature=0,top_p=1,max_tokens=768,chat_template_kwargs=dict(enable_thinking=False))
                    port=8017+(int(did)+k)%2
                    h=key([port,body]);path=cache/(h+".json")
                    if not path.exists():
                        response=client.post(f"http://localhost:{port}/v1/chat/completions",json=body)
                        response.raise_for_status()
                        ch=response.json()["choices"][0]
                        write(path,dict(text=ch["message"]["content"],finish=ch["finish_reason"]))
                    raw=read(path)["text"].split("</think>")[-1].strip()
                    blocks=re.findall(r"```(?:sql|sqlite)\s*(.*?)```",raw,re.I|re.S)
                    sql=blocks[-1].strip().rstrip(";") if blocks else ""
                    obj=dict(sql=sql,plan=raw.split("```")[0][:700],facts=facts(ds,db,sql,r["q"]) if sql else [],
                             borrowed=borrowed,source=edges[k][0] if borrowed else None,request=h)
                    outputs.append(obj)
                for chain,obj in zip(chains,outputs):
                    chain.append(obj)
                step[arm]=outputs
            result.append(step)
        write(target,result)
        print(ds,did,len(rows),flush=True)
    with httpx.Client(trust_env=False,timeout=300) as client,ThreadPoolExecutor(12) as pool:
        list(pool.map(work,selected_panel(ds)))


if __name__=="__main__":
    run(sys.argv[1])
