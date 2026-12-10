"""Retrospective, non-exclusive query-pair diagnostics. Never imported by generation."""
from collections import Counter,defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from sqlglot import exp,parse_one,errors
from sqlglot.optimizer.scope import traverse_scope

from evidence import cues
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'e418_exclusion'))
from exclusion_sql import parse_exclusion


def aggregate(q):
    return bool(q.args.get('group') or q.args.get('having') or q.find(exp.AggFunc))


def shape(sql,fields):
    try:
        q=parse_one(sql,read='sqlite')
        scopes=list(traverse_scope(q))
    except (errors.SqlglotError,ValueError):
        return None
    atoms=set()
    for scope in scopes:
        sel=scope.expression
        if not isinstance(sel,exp.Select):
            continue
        try:
            tables={a.casefold():s for a,(_,s) in scope.selected_sources.items()}
        except errors.OptimizeError:
            continue
        for node in sel.find_all(exp.EQ,exp.NEQ,exp.LT,exp.LTE,exp.GT,exp.GTE):
            if node.find_ancestor(exp.Select) is not sel or not isinstance(node.this,exp.Column) or not isinstance(node.expression,exp.Literal):
                continue
            if node.find_ancestor(exp.Where,exp.Having) is None:
                continue
            col=node.this
            sources=[s for a,s in tables.items() if not col.table or a==col.table.lower()]
            if any(not isinstance(s,exp.Table) for s in sources):
                continue
            candidates=[s.name.casefold() for s in sources if col.name.casefold() in fields.get(s.name.casefold(),())]
            if len(candidates)==1:
                atoms.add((candidates[0],col.name.casefold(),node.key,str(node.expression.this),node.expression.is_string))
    return dict(atoms=atoms,neg=bool(q.find(exp.Except,exp.Not,exp.NEQ)),group=aggregate(q),having=q.find(exp.Having) is not None,
                window=q.find(exp.Window) is not None,nested=len(list(q.find_all(exp.Select)))>1 and q.find(exp.Subquery) is not None)


def overlap(sql,path):
    parsed=parse_exclusion(sql)
    if not parsed:
        return 'outside_reader'
    tree,parts,anchor,_=parsed
    def side(term):
        q=tree.copy()
        q.set('where',exp.Where(this=exp.and_(*[p.copy() for p in parts if p is not anchor],term.copy())))
        return q.sql(dialect='sqlite')
    command='SELECT 1 FROM ('+side(anchor.this)+' INTERSECT '+side(anchor)+') LIMIT 1'
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            return 'observed' if con.execute(command).fetchone() else 'no_witness_on_original'
    except sqlite3.Error:
        return 'unavailable'


def main():
    report={}
    for ds in ('sparc','cosql'):
        fields={}
        for meta in json.loads((ROOT/'data'/ds/'tables.json').read_text()):
            f=defaultdict(set)
            for i,c in meta['column_names_original']:
                if i>=0:
                    f[meta['table_names_original'][i].lower()].add(c.lower())
            fields[meta['db_id']]=f
        rows=json.loads((HERE/f'paired_pool_{ds}.json').read_text())
        last={}
        details=[]
        summary=defaultdict(Counter)
        examples=defaultdict(list)
        for r in rows:
            d,j,db=r['did'],r['tid'],r['db']
            s=shape(r['gold'],fields[db])
            old=last.get(d)
            last[d]=s
            if not old or not s or not j:
                continue
            tags=[]
            a,b=old['atoms'],s['atoms']
            if 'reference' in cues(r['q']):
                tags.append('referential_wording')
            if a&b: tags.append('same_literal_predicate')
            if a-b: tags.append('previous_literal_predicate_absent')
            if any((t,c,op)==(u,f,other) and (v,ty)!=(w,tz) for t,c,op,v,ty in a-b for u,f,other,w,tz in b-a):
                tags.append('replacement_value_same_field_and_operator')
            if any((t,c,v,ty)==(u,f,w,tz) and {op,other}=={'eq','neq'} for t,c,op,v,ty in a-b for u,f,other,w,tz in b-a):
                tags.append('eq_neq_reversal_same_field_literal')
            if old['neg'] and not s['neg']: tags.append('previous_negative_structure_absent')
            if not old['neg'] and s['neg']: tags.append('new_negative_structure')
            if old['group'] and s['having']: tags.append('prior_aggregate_now_having')
            if s['nested']: tags.append('current_nested')
            if s['window']: tags.append('current_window')
            obs=overlap(r['gold'],ROOT/'data'/ds/'database'/db/(db+'.sqlite'))
            if obs!='outside_reader': tags.append('projection_collision_'+obs)
            for tag in ['all_followups',*tags]:
                v=summary[tag]
                v['turns']+=1
                v['pool_uncovered']+=not any(r['flags']['archive'])
                v['baseline_wrong']+=not r['labels']['archive']['ts']
                v['selected_wins']+=r['labels']['shared']['ts'] and not r['labels']['archive']['ts']
                v['selected_losses']+=r['labels']['archive']['ts'] and not r['labels']['shared']['ts']
                if not any(r['flags']['archive']) and len(examples[tag])<4:
                    examples[tag].append([db,d,j,r['q']])
            details.append(dict(did=d,tid=j,db=db,tags=tags,projection_probe=obs))
        report[ds]=dict(categories=summary,examples=examples,scored_followups=len(details))
        (HERE/f'relation_cases_{ds}.json').write_text(json.dumps(details,ensure_ascii=False))
    (HERE/'relation_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print({ds:r['categories'] for ds,r in report.items()})

if __name__=='__main__':
    main()
