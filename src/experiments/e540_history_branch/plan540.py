"""Select a previous-turn donor, then freeze disjoint pilot and natural panels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SOURCE=BASE/'e392_history_factorial'
sys.path.insert(0,str(BASE/'e532_conditional_receiver'))
from cards import contract,execute
from evidence import request_text,mention,words

CORE=(0,5,6)
RECEIVER=6
REFERENCE=re.compile(r"\b(?:these|those|them|their|the same|among|this list|that list|"
                     r"(?:what|how) about|also|corresponding|previous|above|instead|"
                     r"(?:only|just) (?:show|list|give)|(?:show|give) .*? as well)\b",re.I)
RESET=re.compile(r'\b(?:start over|different question|forget|ignore|all those (?:who|with|on|in))\b',re.I)
OP=re.compile(r'\b(?:how many|count|number of|average|sum|total|minimum|maximum|most|least|first|last|'
              r'highest|lowest|oldest|youngest|rank|order|sort|also|instead)\b',re.I)
LITERAL=re.compile(r"'((?:[^']|'')+)'")
RELEVANT=('sources','joins','where','group','having','projection','distinct','order','limit')
CONTINUITY=re.compile(r'\b(?:these|those|them|their|the same|among|this list|that list|'
                      r'corresponding|previous|also|instead|as well|only (?:show|list))\b',re.I)

def read(path):
    return json.loads(path.read_text())

def archive(ds):
    return {d['did']:d for d in map(json.loads,(SOURCE/f'dialogs_{ds}.jsonl').open())}

def chains(d,t):
    return d['turns'][t]['arms']['independent']['chains']

def ordering(ds,s):
    return hashlib.sha256(f'540/locked-v1/{ds}/{s}'.encode()).digest()

def signals(card,text):
    literal=set()
    for v in LITERAL.findall(card.get('where') or ''):
        if len(words(v))>=3 and mention(text,v):
            literal.add(v.casefold())
    terms=set()
    for c in card.get('projection',[]):
        name=c.split('.')[-1].strip('"')
        if len(words(name))>=4 and mention(text,name):
            terms.add(words(name))
    return literal,terms

def first_edge(ds,d,pilot=False):
    db=d['db']
    for tid in range(1,len(d['turns'])):
        prior,upto=chains(d,tid-1),chains(d,tid)
        q=request_text(upto[0]['question'])
        prev=request_text(prior[0]['question'])
        if not REFERENCE.search(q) or RESET.search(q):
            continue
        own_sql=prior[RECEIVER]['pred_sql']
        own_exec=execute(ds,db,own_sql)
        own=contract(own_sql)
        own_lits,own_fields=signals(own,prev)
        options=[]
        for k in CORE[:-1]:
            sql=prior[k]['pred_sql']
            evidence=execute(ds,db,sql)
            donor=contract(sql)
            if evidence[0]!='ok' or evidence[1]==own_exec[1] or not donor:
                continue
            delta={x:donor[x] for x in RELEVANT if donor.get(x)!=own.get(x)}
            if not delta:continue
            literal,fields=signals(donor,prev)
            support=[i for i in CORE[:-1] if execute(ds,db,prior[i]['pred_sql'])[1]==evidence[1]]
            named=bool(literal-own_lits or fields-own_fields)
            both=len(support)==2
            same_table=bool(set(donor['sources'])&set(own.get('sources',[])))
            contextual=(same_table and bool(CONTINUITY.search(q) or OP.search(q)) and
                        bool(set(delta)&{'where','joins','group','projection','order','limit'}))
            if not (named and (same_table or not own) or both or contextual or pilot and (same_table or OP.search(q))):
                continue
            rank=(int(named),len(support),int(same_table),int(bool(OP.search(q))))
            options.append((rank,k,dict(tid=tid,receiver=RECEIVER,donor=k,donor_sql=sql,own_sql=own_sql,
                            previous_question=prev,question=q,donor_support=support,own_execution=own_exec[0],
                            source_differences=delta,own_components={x:own.get(x) for x in delta},
                            preview=dict(rows=len(evidence[1][1]),sample=evidence[2]),
                            explicit_old_literals=sorted(literal-own_lits),explicit_old_fields=sorted(fields-own_fields))))
        if options:
            best=max(x[0] for x in options)
            winners=[x for x in options if x[0]==best]
            if len(winners)>1 and len({execute(ds,db,x[2]['donor_sql'])[1] for x in winners})>1 and not pilot:
                continue
            return min(winners,key=lambda x:x[1])[2]
    return None

def freeze(ds):
    old=archive(ds)
    flipped={r['db'] for r in read(HERE/f'audit_{ds}.json')['flips']}
    order=sorted(old,key=lambda did:ordering(ds,did))
    pilot={}
    used=set()
    for did in order:
        d=old[did]
        if d['db'] in used:continue
        edge=first_edge(ds,d,pilot=True)
        if edge:
            pilot[did]=dict(db=d['db'],turns=len(d['turns']),edge=edge)
            used.add(d['db'])
        if len(pilot)==16:break
    heldout=used|flipped
    ids=[d for d in order if old[d]['db'] not in heldout][:120]
    confirm={did:dict(db=old[did]['db'],turns=len(old[did]['turns']),edge=first_edge(ds,old[did])) for did in ids}
    assert {x['db'] for x in confirm.values()}.isdisjoint(heldout)
    path=HERE/f'frozen_{ds}.json'
    payload=dict(pilot=pilot,confirm=confirm)
    if path.exists():
        assert read(path)==payload
    else:
        path.write_text(json.dumps(payload,ensure_ascii=False,indent=1))
    print(ds,{k:dict(dialogues=len(v),turns=sum(x['turns'] for x in v.values()),
                 triggered=sum(bool(x['edge']) for x in v.values())) for k,v in payload.items()},flush=True)

if __name__=='__main__':
    freeze(sys.argv[1])
