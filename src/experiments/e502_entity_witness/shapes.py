"""Break down opposite-TS pure projection pairs on the original e498 audit denominator."""
import sys
from collections import Counter
from audit import BASE,HERE,comp,contrast,exp,json,read,sources,sqlglot


def projected_star(item):
    e=item.unalias()
    return isinstance(e,exp.Star) or (isinstance(e,exp.Column) and isinstance(e.this,exp.Star))


def breakdown(ds,split):
    _,base,pool,_=sources(ds,split)
    fs=read(BASE/f'features_{split}_{ds}.json')
    counts={'risk':Counter(),'rescue':Counter()}
    for r,b,p in zip(fs,base,pool):
        if not r['tid']:continue
        types=set()
        for s,y in zip(p['sqls'],r['flags']):
            if bool(y)==bool(r['base']) or not contrast(ds,r['db'],b['sql'],s):continue
            a,z=[sqlglot.parse_one(v,read='sqlite') for v in (b['sql'],s)]
            types.add('all')
            if any(projected_star(v) for tree in (a,z) for v in tree.expressions):
                types.add('wildcard_output_present')
            if len(a.expressions)!=len(z.expressions):types.add('arity_changed')
            if any(v.find(exp.AggFunc) for tree in (a,z) for v in tree.expressions):
                types.add('aggregate_in_output')
            x,w=[comp(ds,r['db'],v)[0] for v in (b['sql'],s)]
            if len(x)==len(w)==1:
                if [f for f in x[0] if f.upper()!='DISTINCT']==[f for f in w[0] if f.upper()!='DISTINCT']:
                    types.add('only_outer_distinct')
        counts['risk' if r['base'] else 'rescue'].update(types)
    (HERE/f'shapes_{split}_{ds}.json').write_text(json.dumps(counts,indent=1))
    print(ds,split,counts)

if __name__=='__main__':breakdown(*sys.argv[1:])
