"""Retrospective role-specific TS deletion audit plus a label-blind selector probe."""
import itertools,json,re,sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"e523_compact_roster"))
from run523 import base,obs,targeted,panel
from sqlglot import exp,parse_one,errors
from sqlglot.optimizer.qualify import qualify

ROSTERS={"P167":(0,5,6),"P157":(0,4,6)}
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1,ensure_ascii=False))
@lru_cache(None)
def schema(ds,db):
    return {t:{c:"UNKNOWN" for c in cols} for t,cols in obs.columns(ds,db).items()}

@lru_cache(32000)
def parts(ds,db,sql):
    if not sql:return None
    try:
        # Benchmark SQL sometimes includes whitespace inside comparison tokens.
        chunks=re.split(r"""('(?:''|[^'])*'|"(?:""|[^"])*")""",sql)
        for i in range(0,len(chunks),2):
            chunks[i]=re.sub(r"([<>!])\s+=",r"\1=",chunks[i])
        tree=parse_one("".join(chunks),read="sqlite")
        if not isinstance(tree,exp.Select):return None
        source=tree.copy()
        names={n.lower() for cols in schema(ds,db).values() for n in cols}
        names.update(a.alias.lower() for a in source.find_all(exp.Alias))
        for col in list(source.find_all(exp.Column)):
            if not col.table and col.this.args.get("quoted") and col.name.lower() not in names:
                col.replace(exp.Literal.string(col.name))
        t=qualify(source,dialect="sqlite",schema=schema(ds,db),identify=False)
        aliases={tab.alias_or_name.lower():tab.name.lower() for tab in t.find_all(exp.Table) if tab.find_ancestor(exp.Select) is t}
        def token(e):
            e=e.unalias().unnest()
            if not isinstance(e,(exp.Column,exp.AggFunc)):return None
            n=e.copy()
            for c in n.find_all(exp.Column):
                owner=aliases.get(c.table.lower())
                if not owner or owner not in schema(ds,db) or c.name.lower() not in schema(ds,db)[owner]:return None
                c.set("table",exp.to_identifier(owner));c.set("this",exp.to_identifier(c.name.lower()))
            if isinstance(n,exp.AggFunc) and not list(n.find_all(exp.Column)):
                if not aliases:return None
                return n.sql(normalize=True).lower()+"@"+",".join(sorted(aliases.values()))
            return n.sql(normalize=True).lower()
        proj=[token(e) for e in t.expressions]
        roles=set()
        output_alias={e.alias.lower():e.unalias() for e in t.expressions if e.alias}
        for attr,role in (("where","filter"),("having","filter"),("group","group"),("order","rank")):
            clause=t.args.get(attr)
            if clause is None:continue
            for n in clause.walk():
                if n.find_ancestor(exp.Select) is not t:continue
                v=output_alias.get(n.name.lower(),n) if isinstance(n,exp.Column) and not n.table and attr in ("group","order","having") else n
                name=token(v)
                if name:roles.add((role,name))
        return tree,proj,roles
    except (errors.SqlglotError,ValueError,KeyError,RecursionError):return None


def edits(ds,r):
    p=parts(ds,r["db"],r["sql"])
    if not p:return []
    tree,proj,roles=p
    if len(tree.expressions)!=len(proj) or not 2<=len(proj)<=10:return []
    eligible=[i for i,k in enumerate(proj) if any(v==k for _,v in roles)]
    out=[]
    for n in range(1,min(len(proj)-1,len(eligible))+1):
        for subset in itertools.combinations(eligible,n):
            q=tree.copy()
            q.set("expressions",[e for j,e in enumerate(q.expressions) if j not in subset])
            kept={k for j,k in enumerate(proj) if j not in subset}
            dropped={proj[j] for j in subset}
            direct={x for x in roles if x[1] in dropped}
            retained={x for x in roles if x[0]=="group" and x[1] in kept} if any("(" in x for x in dropped) else set()
            out.append((q.sql(dialect="sqlite"),direct,retained))
    return out

def candidates(ds,roster):
    slots=ROSTERS[roster]
    rr=read(H.parent/"e523_compact_roster"/f"rows_full_{ds}.json")
    with (H.parent/"e392_history_factorial"/f"dialogs_{ds}.jsonl").open() as stream:
        raw={(d["did"],t["tid"]):[(t["arms"]["independent"]["chains"][k]["pred_sql"] or "", t["arms"]["independent"]["chains"][k]["exec"]["status"]=="ok") for k in slots]
             for d in map(json.loads,stream) for t in d["turns"]}
    base.relevance=obs.relevance
    design={v[0]["db"] for _,v in panel(ds)}
    for source_ds in ("sparc","cosql"):
        for start,size in ((0,48),(48,96)):
            design.update(v[0]["db"] for _,v in base.panel(source_ds,start,size))
    design.update(("decoration_competition","activity_1","college_1","epinions_1","pilot_record","car_1","world_1"))
    output=[]
    for i,r in enumerate(rr):
        did,tid,db=r["did"],r["tid"],r["db"];a=r["arms"][roster];good=a["label"]["ts"]
        if tid==0:prefix=True
        oldedges={}; donors=[];q=r["q"].rsplit("|",1)[-1].strip()
        if tid:
            prev=rr[i-1];prevraw=raw[did,tid-1]
            facts=[dict(facts=obs.facts(ds,db,s,prev["q"]),borrowed=[]) for s,_ in prevraw]
            oldedges=targeted(facts,q)
            donors=[(j,parts(ds,db,s),ok) for j,((s,exec_ok),ok) in enumerate(zip(prevraw,prev["arms"][roster]["ok"])) if exec_ok]
        gp=parts(ds,db,r["gold"])
        record=dict(did=did,tid=tid,db=db,q=r["q"],sql=a["chosen"],gold=r["gold"],correct=good,first=prefix and not good,
                    gate=bool(oldedges),excluded_design=db in design,edits=[])
        receivers=[k for k,s in enumerate(a["slots"]) if s==a["chosen"]]
        pp=parts(ds,db,a["chosen"])
        record["parsed"]=bool(pp and gp)
        record["mixed_witness"]=False
        if pp and gp and all(gp[1]) and not good:
            op_extra={x for x in pp[2]&gp[2] if x[1] in pp[1] and x[1] not in gp[1]}
            support=op_extra|({x for x in pp[2]&gp[2] if x[0]=="group" and x[1] in gp[1]} if any("(" in x[1] for x in op_extra) else set())
            record["mixed_witness"]=any(not ok and p and support&p[2] and any(k!=j for k in receivers) for j,p,ok in donors)
        for sql,direct,retained in edits(ds,record):
            # Blind probe requires a current alternative projection on the same FROM/filter tree.
            def compact(s):
                try:return parse_one(s,read="sqlite").sql(normalize=True)
                except (errors.SqlglotError,ValueError):return ""
            alternative=any(compact(s)==compact(sql) for s in a["slots"] if s)
            evidence=[]
            for j,p,ok in donors:
                if not p or not any(k!=j for k in receivers):continue
                for role,k in sorted((direct|retained)&p[2]):
                    evidence.append(dict(slot=slots[j]+1,prev_ok=ok,role=role,key=k,direct=(role,k) in direct,
                                         gold_confirms=bool(gp and (role,k) in gp[2]),
                                         incremental=any(h!=j and all(not p2 or (role,k) not in p2[2] for ix,p2,_ in donors if ix==h) for h in receivers)))
            record["edits"].append(dict(sql=sql,roles=sorted(direct),retained=sorted(retained),evidence=evidence,alternate=alternative))
        output.append(record)
        prefix=prefix and good
    return output

if __name__=="__main__":
    ds=sys.argv[1]
    for roster in ROSTERS:write(H/f"candidates_{ds}_{roster}.json",candidates(ds,roster))
