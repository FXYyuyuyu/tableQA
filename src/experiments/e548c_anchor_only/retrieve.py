import sys,re,json
from pathlib import Path
from functools import lru_cache
from sqlglot import parse_one,exp
H=Path(__file__).resolve().parent
E=H.parent
BASE=E/'e547_public_state'
sys.path.insert(0,str(BASE))
from generate547 import g
from mtsql.gen.paradigms import _rw_bank,_toks
bank=_rw_bank('src/experiments/e142_hard_rewrite/bank_v2.jsonl')
assert len(bank)==5995
def lexical(q):
    key=_toks(q)
    return sorted(range(len(bank)),key=lambda i:-jac(key,bank[i]['_t']))
def jac(a,b):return len(a&b)/max(len(a|b),1)
def demos(ids):
    return ''.join(f'Previous question (self-contained): {r["prev_q"]}\nPrevious SQL: {r["prev_sql"]}\nFollow-up: {r["cur_q"]}\nSELF-CONTAINED: {r["sc"]}\nSQL: {r["gold"]}\n\n' for r in (bank[i] for i in ids))
@lru_cache(None)
def shape(sql):
    try:x=parse_one(sql,read='sqlite')
    except Exception:return {}
    if not isinstance(x,exp.Select):return {}
    def norm(e):
        if not e:return ''
        c=e.copy()
        for col in c.find_all(exp.Column):col.set('table',None)
        return c.sql(dialect='sqlite',normalize=True)
    def cols(e):return tuple(sorted(c.name.lower() for c in e.find_all(exp.Column))) if e else ()
    fields=tuple(norm(e.unalias()) for e in x.expressions)
    count=list(x.find_all(exp.Count))
    return dict(display=fields,arity=len(fields),distinct=bool(x.args.get('distinct')),
        count='distinct' if any(isinstance(i.this,exp.Distinct) for i in count) else 'rows' if count else '',
        aggregate=tuple(sorted(i.key for i in x.find_all(exp.AggFunc))),
        tables=tuple(sorted(i.name.lower() for i in x.find_all(exp.Table))),
        roles=tuple(cols(j) for j in x.args.get('joins',[])),scope=cols(x.args.get('where')),
        **{k:norm(x.args.get(k)) for k in ['where','having','order','group','limit']})
def op(x,y):
    if x==y:return 'keep'
    if not x:return 'add'
    if not y:return 'drop'
    if isinstance(x,tuple) and isinstance(y,tuple):
        if set(x)<set(y):return 'extend'
        if set(y)<set(x):return 'reduce'
    return 'replace'
def pattern(a,b,axes):
    return {(k,op(a.get(k),b.get(k))) for k in axes}|{(k,'target',b.get(k)) for k in ('arity','distinct','count','aggregate') if k in axes}
@lru_cache(None)
def features(i):
    r=bank[i]
    return shape(r['prev_sql']),shape(r['gold']),_toks(r['cur_q'])
def rank(qs,previous,options):
    prefix=' '.join(qs)
    order=lexical(prefix)
    p=shape(previous)
    a,b=map(shape,options)
    axes=sorted(k for k in a.keys()&b.keys() if a[k]!=b[k])
    base=order[:4]
    if not axes:return base,base,axes
    # Two lexical anchors and one transition analogue per interpretation.
    chosen=base[:2]
    q=_toks(qs[-1]);full=_toks(prefix)
    for x in (a,b):
        target=pattern(p,x,axes)
        def score(i):
            before,after,words=features(i)
            match=jac(pattern(before,after,axes),target) if before and after else 0
            return .45*jac(full,bank[i]['_t'])+.25*jac(q,words)+.30*match
        chosen.append(max((i for i in order[:64] if i not in chosen),key=score))
    return base,chosen,axes
