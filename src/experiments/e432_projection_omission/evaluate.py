import re
from collections import Counter, defaultdict
from pathlib import Path
import importlib.util
import sys

from sqlglot import exp

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e430_entity_relation'))
from relation import parse
sys.path.insert(0,str(EXPS/'e429_final_system'))
from replay import read, rows, scoring, ROOT, write


def words(text):
    text=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',text)
    def singular(w):
        if w.endswith('ies'):return w[:-3]+'y'
        if len(w)>3 and w.endswith('s') and not w.endswith('ss'):return w[:-1]
        return w
    return [singular(w) for w in re.findall(r'[a-z0-9]+',text.lower())]


def simple(sql):
    q=parse(sql)
    if not isinstance(q,exp.Select) or not q.args.get('from_'):return None
    if any(q.args.get(k) for k in ('group','having','distinct','qualify','with_','windows')):return None
    if not all(isinstance(p,(exp.Column,exp.Star)) for p in q.expressions):return None
    order=q.args.get('order')
    if order and any(not isinstance(o.this,exp.Column) for o in order.expressions):return None
    return q


def tables(q):
    refs=[q.args['from_'].this]+[j.this for j in q.args.get('joins',[])]
    if not all(isinstance(t,exp.Table) for t in refs):return {}
    bindings={t.name.lower():t.alias_or_name for t in refs}
    return bindings if len(bindings)==len(refs) else {}


def catalog(ds):
    answer={}
    for d in read(ROOT/'data'/ds/'tables.json'):
        by_table=defaultdict(list)
        for i,name in d['column_names_original']:
            if i>=0:by_table[d['table_names_original'][i].lower()].append(name)
        answer[d['db_id']]=by_table
    return answer


def complete_columns(question,sql,schema):
    terms=words(question)
    if 'and' not in terms:return sql
    q=simple(sql)
    if q is None or q.args.get('joins') or len(q.expressions)!=1:return sql
    bind=tables(q)
    if len(bind)!=1:return sql
    p=q.expressions[0]
    if not isinstance(p,exp.Column) or p.is_star:return sql
    table,alias=next(iter(bind.items()))
    if p.table and p.table.lower()!=alias.lower():return sql
    fields=schema.get(table,[])
    matches=set()
    for i,term in enumerate(terms):
        if term!='and':continue
        left=[];right=[]
        for name in fields:
            seq=words(name)
            if seq and terms[max(0,i-len(seq)):i]==seq:left.append(name)
            if seq and terms[i+1:i+1+len(seq)]==seq:right.append(name)
        if len(left)==len(right)==1 and left!=right:matches.add((left[0],right[0]))
    if len(matches)!=1:return sql
    a,b=next(iter(matches))
    if p.name.lower() not in (a.lower(),b.lower()):return sql
    return q.select(*(exp.Column(this=exp.to_identifier(n,quoted=True),table=p.args.get('table')) for n in (a,b)),append=False).sql(dialect='sqlite')


def transplant(prediction,gold,schema):
    q,ref=simple(prediction),simple(gold)
    if q is None or ref is None:return None
    dest,source=tables(q),tables(ref)
    if not source or source.keys()!=dest.keys():return None
    fields=[]
    for col in ref.expressions:
        if isinstance(col,exp.Star):
            # SQLite's unqualified star follows join order.
            if list(source)!=list(dest):return None
            fields.append(col.copy());continue
        names=[t for t in source if source[t].lower()==col.table.lower()] if col.table else [
            t for t in source if col.name.lower() in {c.lower() for c in schema.get(t,[])}]
        if len(names)!=1:return None
        c=col.copy();c.set('table',exp.to_identifier(dest[names[0]],quoted=True));fields.append(c)
    return q.select(*fields,append=False).sql(dialect='sqlite')


def score_train(ds,canon):
    from bounded_match import compare_pair
    base=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    data=list(rows('train',ds))
    assert len(data)==len(base)
    groups=defaultdict(list)
    for r,b in zip(data,base):
        assert (r['did'],r['tid'],r['db'])==(b['did'],b['tid'],b['db'])
        groups[r['did']].append(dict(r,before=b['sql'],after=complete_columns(r['q'],b['sql'],canon[r['db']])))
    changes=[];counts=Counter()
    for group in groups.values():
        if all(r['before']==r['after'] for r in group):continue
        db=group[0]['db']
        for directory in (EXPS/'e278_train_testsuite/suite_train',EXPS/'e430_entity_relation/suite_extra',EXPS/'e427_previous_result/suite_extra'):
            suite=sorted((directory/db).glob('*.sqlite'))
            if len(suite)==40:break
        assert len(suite)==40,db
        correct=[[],[]]
        for r in group:
            norm=scoring.train_eval.normalize
            gold=norm(r['gold'])
            def passes(sql):
                for path in [ROOT/'data'/ds/'database'/db/(db+'.sqlite'),*suite]:
                    eq=compare_pair(path,norm(sql),gold,'order by' in gold.lower())
                    if eq is None:raise RuntimeError(path)
                    if not eq:return False
                return True
            a=passes(r['before'])
            b=a if r['before']==r['after'] else passes(r['after'])
            correct[0].append(a);correct[1].append(b)
            if r['before']!=r['after']:changes.append(dict(r,ts=[a,b]))
            counts['turn_wins']+=b and not a;counts['turn_losses']+=a and not b
        a,b=map(all,correct)
        counts['dialogue_wins']+=b and not a;counts['dialogue_losses']+=a and not b
    return dict(dialogues=len(groups),turns=len(base),changes=changes,counts=counts)


def diagnose(ds,canon):
    # These are the exact repaired, pre-selection candidates of the main system.
    import os
    os.environ['EXPERIMENT_OUT']=str(OUT)
    spec=importlib.util.spec_from_file_location('projection_formal',EXPS/'e345_dev_fullstack/run.py')
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    import sel
    source=read(EXPS/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    for r in source:r['cands']=r['cands'][:7]
    source=core.formal_candidates(ds,source,sel)
    sub=read(EXPS/'e429_final_system'/f'paired_{ds}.json')
    groups=defaultdict(list)
    for r,b in zip(source,sub):
        assert (r['did'],r['tid'],r['db'])==(b['did'],b['tid'],b['db'])
        groups[r['did']].append((r,b['arms']['full']))
    cases=[]
    for g in groups.values():
        missed=[(r,a) for r,a in g if not a['final']['ts']]
        if len(missed)!=1:continue
        r,a=missed[0]
        if not r['tid'] or any(a['slots']):continue
        seen={}
        for c in r['cands']:
            candidate=transplant(c['sql'],r['gold'],canon[r['db']])
            if candidate and candidate not in seen:
                seen[candidate]=scoring.label('dev',ds,r['db'],candidate,r['gold'])['ts']
        main_probe=transplant(a['sql'],r['gold'],canon[r['db']])
        main_correct=bool(main_probe and scoring.label('dev',ds,r['db'],main_probe,r['gold'])['ts'])
        cases.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],testable=bool(seen),covered=any(seen.values()),probes=seen,selected_testable=bool(main_probe),selected_covered=main_correct))
    assert len(cases)==(39 if ds=='sparc' else 49)
    return dict(total=len(cases),testable=sum(c['testable'] for c in cases),covered=sum(c['covered'] for c in cases),selected_testable=sum(c['selected_testable'] for c in cases),selected_covered=sum(c['selected_covered'] for c in cases),cases=cases)


if __name__=='__main__':
    report={}
    for ds in ('sparc','cosql'):
        schema=catalog(ds)
        report[ds]=dict(train=score_train(ds,schema),diagnosis=diagnose(ds,schema))
        print(ds,len(report[ds]['train']['changes']),report[ds]['train']['counts'],
              {k:v for k,v in report[ds]['diagnosis'].items() if k!='cases'},flush=True)
    write(OUT/'report.json',report)
