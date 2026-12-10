"""New WHERE provenance evidence; no count/entity-contract inference."""
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sqlglot
from sqlglot import exp

R=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(R/'src/experiments/e360_scope_evidence'))
from canonical import canonicalize,mentioned


@lru_cache(None)
def schema(db):
    all_tables={}
    for ds in ('sparc','cosql'):
        all_tables.update({t['db_id']:t for t in json.loads((R/f'data/{ds}/tables.json').read_text())})
    t=all_tables[db];tabs=t['table_names_original'];cols=t['column_names_original']
    fields={name.lower():set() for name in tabs}
    for i,c in cols:
        if i>=0:fields[tabs[i].lower()].add(c.lower())
    fks=[]
    for a,b in t['foreign_keys']:
        i,c=cols[a];j,p=cols[b];fks.append((tabs[i].lower(),c.lower(),tabs[j].lower(),p.lower()))
    return fields,fks


@lru_cache(maxsize=65536)
def features(sql,db):return canonicalize(sql,*schema(db))


def colkey(c,tree,fields):
    tables={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    if c.table:return (tables.get(c.table.lower()),c.name.lower())
    choices=[t for t in tables.values() if c.name.lower() in fields.get(t,set())]
    return (choices[0],c.name.lower()) if len(choices)==1 else None


def grounded_comparison(predicate,previous_question):
    try:p=sqlglot.parse_one(predicate,read='sqlite')
    except sqlglot.errors.SqlglotError:return False
    operators={exp.GT:r'(?:over|more than|greater than|above)',exp.GTE:r'(?:at least|no less than)',
               exp.LT:r'(?:under|less than|below)',exp.LTE:r'(?:at most|no more than)'}
    if type(p) not in operators or not isinstance(p.left,exp.Column) or not isinstance(p.right,exp.Literal) or p.right.is_string:return False
    value=p.right.this
    words={'0':'zero','1':'(?:one|a|an)','2':'two','3':'three','4':'four','5':'five','6':'six','7':'seven','8':'eight','9':'nine','10':'ten'}
    number='(?:'+re.escape(value)+(('|'+words[value]) if value in words else '')+')'
    if not re.search(r'\b'+operators[type(p)]+r'\s+'+number+r'\b',previous_question,re.I):return False
    stems=[t.rstrip('s') for t in re.findall(r'[a-z]+',p.left.name.lower()) if len(t)>=3]
    stems=[t[:-3] if t.endswith('ing') else t for t in stems]
    return any(re.search(r'\b'+re.escape(stem)+r'\w*',previous_question,re.I) for stem in stems)


def propose(sql,db,q,previous):
    if previous is None:return None
    m=re.fullmatch(r'\s*(?:what|how)\s+about\s+(.+?)\s*[?.!]*\s*',q,re.I)
    if not m:return None
    new_value=m.group(1).strip(' ?.!\'"').casefold()
    cur,old=features(sql,db),features(previous['sql'],db)
    if not(cur['safe'] and old['safe']) or len(cur['scopes'])!=1 or len(old['scopes'])!=1:return None
    tree=sqlglot.parse_one(sql,read='sqlite');prev=sqlglot.parse_one(previous['sql'],read='sqlite')
    if not isinstance(tree,exp.Select) or not isinstance(prev,exp.Select):return None
    fields,_=schema(db);pairs=[]
    for ceq in tree.find_all(exp.EQ):
        if not isinstance(ceq.left,exp.Column) or not isinstance(ceq.right,exp.Literal) or not ceq.right.is_string:continue
        if ceq.right.this.casefold()!=new_value:continue
        for peq in prev.find_all(exp.EQ):
            if not isinstance(peq.left,exp.Column) or not isinstance(peq.right,exp.Literal) or not peq.right.is_string:continue
            if colkey(ceq.left,tree,fields)!=colkey(peq.left,prev,fields):continue
            if peq.right.this.casefold()==new_value or not mentioned(peq.right.this,previous['q']):continue
            pairs.append((peq,ceq.right.this))
    if len(pairs)!=1:return None
    peq,value=pairs[0];old_value=peq.right.this;peq.set('expression',exp.Literal.string(value))
    reference=prev.sql(dialect='sqlite');ref=features(reference,db)
    a,b=cur['scopes'][0],ref['scopes'][0]
    if any(a[k]!=b[k] for k in a if k!='conditions'):return None
    current,expected=Counter(a['conditions']),Counter(b['conditions'])
    if current-expected:return None
    missing=list((expected-current).elements())
    if len(missing)!=1 or not grounded_comparison(missing[0],previous['q']):return None
    return dict(reference=reference,fingerprint=ref['fingerprint'],evidence=dict(previous_question=previous['q'],current_question=q,
        old_value=old_value,new_value=value,retained_predicate=missing[0],mechanism='grounded_non_target_where_condition'))


class Selector:
    def __init__(self,S,base,contract):self.S=S;self.base=base;self.contract=contract;self.previous={};self.events=[];self.index=0
    def choose(self,t,info=None):
        details={};chosen=self.base.choose(t,details);before=chosen
        p=propose(chosen['sql'],t['db'],t['q'],self.previous.get(str(t['did'])))
        if p:
            matches=[c for c in t['cands'] if features(c['sql'],t['db'])['safe'] and features(c['sql'],t['db'])['fingerprint']==p['fingerprint'] and self.S.exq(c['sql'],t['db']) is not None]
            if matches:
                chosen=self.S.select(dict(t,cands=matches),prune=False,use_route=False)
                for group,indices in details.get('groups',{}).items():
                    if any(t['cands'][k]['slot']==chosen['slot'] and t['cands'][k]['sql']==chosen['sql'] for k in indices):details['win']=group;break
            self.events.append(dict(index=self.index,did=str(t['did']),tid=t['tid'],db=t['db'],q=t['q'],
                before=before['sql'],after=chosen['sql'],matching_slots=[c['slot'] for c in matches],**p))
        self.previous[str(t['did'])]=dict(sql=chosen['sql'],q=t['q'])
        # e358's count ledger must describe the ACTUAL chosen SQL if changed here.
        self.base.ledger[str(t['did'])]=self.contract(chosen['sql'],t['db'],t['q'])
        self.index+=1
        if info is not None:info.update(details)
        return chosen

