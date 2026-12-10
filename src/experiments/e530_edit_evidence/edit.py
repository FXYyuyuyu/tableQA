"""Replay cross-chain edit witnesses on fixed native pools."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/"e477_seven_call_evidence"))
from e477_components import bound, execute, exp, predicates, key
import sqlglot

PROJECTION = re.compile(r"\b(?:also (?:show|give|list|display|include|provide)|show also|give also|(?:show|give|list|display|provide) (?:me )?(?:only|just)|(?:what|which) (?:is|are|was|were) (?:its|their|his|her|the corresponding))\b",re.I)
REPLACE = re.compile(r"\b(?:instead|what about|how about|only|just|change|switch|replace|filter|where|whose)\b",re.I)
NEGATION = re.compile(r"\b(?:except|exclude|excluding|without|not|other than)\b",re.I)
ASC = re.compile(r"\b(?:ascending|increasing|lowest|smallest|earliest|youngest|fewest)\b",re.I)
DESC = re.compile(r"\b(?:descending|decreasing|highest|largest|latest|oldest|most)\b",re.I)
TOP = re.compile(r"\b(?:one|which|who|highest|lowest|largest|smallest|earliest|latest|youngest|oldest|most|fewest)\b",re.I)
REF = re.compile(r"\b(?:it|its|he|his|she|her|they|them|their|those|these|that|same|also)\b",re.I)
COMPARISONS = (exp.EQ,exp.LT, exp.LTE, exp.GT, exp.GTE)
CUES = {
    "lt": r"\b(?:less than|lower than|before|below|under|younger than)\s+",
    "lte": r"\b(?:at most|no more than|up to|at or below)\s+",
    "gt": r"\b(?:more than|greater than|higher than|after|above|over|older than)\s+",
    "gte": r"\b(?:at least|no less than|at or above)\s+",
}

def normalized(value):
    return " ".join(re.findall(r"[a-z0-9]+",str(value).lower()))

def contains(question,value):
    v=normalized(value)
    return bool(v and f" {v} " in f" {normalized(question)} ")

def literal_filters(tree):
    if tree is None:
        return set()
    return {(key(p.left),p.key,p.right.this.lower(),p.right.is_string) for p in predicates(tree)
            if isinstance(p,COMPARISONS) and isinstance(p.left,exp.Column) and isinstance(p.right,exp.Literal)}

def output_columns(tree):
    if tree is None:
        return set()
    return {key(c.unalias()) for c in tree.expressions if isinstance(c.unalias(), exp.Column)}

def first_order(tree):
    order = tree.args.get("order") if tree else None
    if not order or not len(order.expressions):
        return None
    term=order.expressions[0]
    if not isinstance(term.this, exp.Column):
        return None
    limit=tree.args.get("limit")
    return key(term.this), bool(term.args.get("desc")), bool(limit and limit.expression.sql()=="1")

def clarification(question, ds, db, donor_sql, selected_sql):
    parts=[s.strip() for s in question.split("|") if s.strip()]
    if len(parts)<2 or not re.fullmatch(r"(?:yes|yeah|correct|exactly|right|sure)(?:,? (?:please|thanks|thank you))?[.!]*",parts[-1],re.I):
        return None
    if not re.match(r"(?:do you mean|are you asking|are you referring)",parts[-2],re.I):
        return None
    candidate=bound(ds,db,donor_sql)
    if candidate is None:
        return None
    facts=[]
    for col,op,value,is_string in literal_filters(candidate):
        if op!="eq" or not is_string or len(normalized(value))<3 or not contains(parts[-2],value):
            continue
        if contains(selected_sql,value):
            continue
        facts.append(("confirmed_entity",col,value))
    return facts[0] if len(facts)==1 else None


def noted_projections(trees):
    return {key(column.unalias()) for tree in trees if tree is not None for column in tree.expressions}


def additive_projection(q,prior,edit,submitted,earlier_peers):
    if not re.search(r"\b(?:also (?:show|give|list|display|include|provide)|(?:show|give|list|display|include|provide) (?:me )?also)\b",q,re.I):
        return None
    old={key(x.unalias()) for x in prior.expressions}
    new={key(x.unalias()) for x in edit.expressions}
    original={key(x.unalias()) for x in submitted.expressions}
    added=output_columns(edit)-old
    if len(added)!=1 or not old or not old < new or not old-original or not added <= original:
        return None
    if earlier_peers is not None:
        # The editor's extra displayed expressions must be supported by another
        # previous-turn trajectory rather than inherited from its own error.
        retained=old-original
        if retained-noted_projections(earlier_peers):
            return None
    column=next(iter(added))
    if not contains(q,column.split(".")[-1]):
        return None
    rel=lambda node:tuple(key(node.args.get(f)) for f in ("from_","joins","where","group","having"))
    if rel(prior)==rel(edit)==rel(submitted):
        return ("add_display_column",column)
    return None


def singular_rank(q, previous_q, donor_sql, selected_sql, *, same_output):
    # Require the requested scalar ranking field to occur in the text.
    # An inherited referent can get its ranking axis from the preceding question.
    if re.search(r"\b(?:ties|tied|all of|all the|each|every)\b",q,re.I):
        return None
    text=previous_q if REF.search(q) and not (ASC.search(q) or DESC.search(q)) else q
    if not (ASC.search(text) or DESC.search(text)) or not TOP.search(text):
        return None
    try:
        donor,selected=[sqlglot.parse_one(s,read="sqlite") for s in (donor_sql,selected_sql)]
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(donor,exp.Select) or not isinstance(selected,exp.Select):
        return None
    if same_output:
        def projection(node):
            return tuple(x.unalias().name.lower() for x in node.expressions if isinstance(x.unalias(), exp.Column))
        cols=projection(donor)
        if not cols or len(cols)!=len(donor.expressions) or len(cols)!=len(selected.expressions) or cols!=projection(selected):
            return None
    ordered=first_order(donor)
    if ordered is not None and not ordered[-1]:
        return None
    if ordered is None or not contains(text,ordered[0].split(".")[-1]):
        return None
    direction=bool(DESC.search(text))
    if bool(ASC.search(text))==direction or ordered[1]!=direction:
        return None
    target=exp.Max if direction else exp.Min
    col=ordered[0].split(".")[-1].strip('"').lower()
    ordered_extreme=any(isinstance(part.this,exp.Column) and part.this.name.lower()==col for part in selected.find_all(target))
    if ordered_extreme:
        return ("singular_rank",ordered[0],"desc" if direction else "asc")


def transitions(q,prior,edit,submitted):
    filters = literal_filters(edit)
    old_filters = literal_filters(prior)
    base_filters = literal_filters(submitted)
    evidence=set()
    if not NEGATION.search(q):
        for col,op,value,string in filters-old_filters-base_filters:
            if not any(x[0]==col for x in old_filters):
                continue
            if not any(x[0]==col for x in base_filters):
                continue
            escaped=re.escape(value)
            if op=="eq" and string and REPLACE.search(q) and len(normalized(value))>=3 and contains(q,value):
                if not any(x[0]==col and x[2]!=value and contains(q,x[2]) for x in old_filters|base_filters):
                    evidence.add(("replace_value",col,value))
            elif not string and op in CUES and re.search(CUES[op]+escaped+r"(?![.\w])",q,re.I):
                evidence.add(("change_threshold",col,op,value))
    if PROJECTION.search(q):
        cols=output_columns(edit)-output_columns(prior)-output_columns(submitted)
        if len(cols)==1 and len(edit.expressions)<=len(submitted.expressions)+1:
            col=next(iter(cols))
            name=col.split(".")[-1]
            if len(normalized(name))>2 and contains(q,name) and normalized(name) not in {"id","name","type","number","code"}:
                evidence.add(("display_column",col))
    current=first_order(edit)
    if current and current!=first_order(prior) and (ASC.search(q) is None)!=(DESC.search(q) is None):
        col,reverse,one=current
        original=first_order(submitted)
        if original and original[0]==col and original[1]!=reverse and reverse==bool(DESC.search(q)):
            if contains(q,col.split(".")[-1]) or REF.search(q):
                evidence.add(("reverse_order",col,"desc" if reverse else "asc"))
        if one and TOP.search(q) and (original and original[0]==col and not original[-1]):
            if contains(q,col.split(".")[-1]):
                evidence.add(("one_ranked_row",col))
    return evidence

def run(ds,rows, grade=None, *, same_output=False, peer_projection=False):
    grouped=defaultdict(list); count=Counter(); types=defaultdict(Counter); events=[]
    for r in rows:
        a=r["arms"]["native3"];b=r["arms"]["native4"]
        group=grouped[r["did"]]
        old=a["ts"]; new=old
        donor=b["slots"][1]; base=a["chosen"]
        if b["ok"][1] and not any(a["ok"]):
            count["new_cover_all"]+=1
            count["new_cover_follow"]+=bool(r["tid"])
        if old and not b["ok"][1]:
            count["correct_p3_wrong"]+=1
        evidence=set()
        if r["tid"] and donor and base and donor not in a["slots"] and donor!=base:
            last=group[-1]["p3"]
            prev,edited,sub=[bound(ds,r["db"],s) for s in (last,donor,base)]
            if prev is not None and edited is not None and sub is not None:
                evidence=transitions(r["q"].split("|")[-1],prev,edited,sub)
                peers=[bound(ds,r["db"],sql) for sql in group[-1]["peers"]] if peer_projection else None
                fact=additive_projection(r["q"].split("|")[-1],prev,edited,sub,peers)
                if fact:
                    evidence.add(fact)
            confirmed=clarification(r["q"],ds,r["db"],donor,base)
            ranked=singular_rank(r["q"].split("|")[-1],group[-1]["q"],donor,base,same_output=same_output)
            if confirmed:
                evidence.add(confirmed)
            if ranked:
                evidence.add(ranked)
            if evidence:
                p=execute(ds,r["db"],donor);q=execute(ds,r["db"],base)
                if p[0]=="ok" and q[0] in ("ok","empty") and (p[1]!=q[1] or ranked):
                    new=b["ok"][1] if grade is None else grade(r,donor)
                    event=dict(did=r["did"],tid=r["tid"],q=r["q"],evidence=sorted(evidence),old=old,new=new,
                               covered=any(a["ok"]), prior=last,edit=donor,base=base)
                    events.append(event)
                    for kind in {f[0] for f in evidence}:
                        types[kind]["fired"]+=1
                        types[kind]["win"]+=new and not old
                        types[kind]["loss"]+=old and not new
        group.append(dict(old=old,new=new,p3=donor,q=r["q"],peers=a["slots"]))
        count["qm_win"]+=new and not old;count["qm_loss"]+=old and not new
    for turns in grouped.values():
        old=all(r["old"] for r in turns);new=all(r["new"] for r in turns)
        count["im_win"]+=new and not old;count["im_loss"]+=old and not new
    count["fires"]=len(events)
    return dict(counts=count,types=types,events=events)

if __name__=="__main__":
    for ds in ("sparc","cosql"):
        rows=json.loads((BASE/f"e529_four_donors/{ds}/rows.json").read_text())
        result=run(ds,rows)
        (HERE/f"train_{ds}.json").write_text(json.dumps(result,indent=2))
        print(ds,result["counts"],result["types"],flush=True)
        strict=run(ds,rows,same_output=True)
        (HERE/f"train_guarded_{ds}.json").write_text(json.dumps(strict,indent=2))
        print(ds,"guarded",strict["counts"],strict["types"],flush=True)
        exchanged=run(ds,rows,same_output=True,peer_projection=True)
        (HERE/f"train_peer_{ds}.json").write_text(json.dumps(exchanged,indent=2))
        print(ds,"peer_projection",exchanged["counts"],flush=True)
