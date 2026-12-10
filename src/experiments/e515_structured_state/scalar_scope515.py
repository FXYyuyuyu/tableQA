"""Count observable scalar-reference gates on complete existing research splits."""
import json,re
from natural515 import HERE,sources,base_slots,read,BASE,sqlglot,exp
# Narrow English cues to a numeric result directly referred to by the current user.
REF=re.compile(r'\b(?:that|this|the (?:last|previous|above)) (?:reported |displayed |resulting )?(?:number|count|amount|total|figure|value)\b|\b(?:twice|double|triple|halve|increase|decrease|subtract|add one to|multiply|divide) (?:that|it|this|the (?:above|previous))\b',re.I)
def is_count(s):
    try:
        tree=sqlglot.parse_one(s,read='sqlite')
        return isinstance(tree,exp.Select) and not tree.args.get('group') and len(tree.expressions)==1 and isinstance(tree.expressions[0].unalias(),exp.Count)
    except Exception:return False
def main():
    out=[]
    for ds in ('sparc','cosql'):
        for split in ('train','dev'):
            _,base,pool,meta=sources(ds,split);fs=read(BASE/f'features_{split}_{ds}.json')
            slots=list(base_slots(ds,split,fs));n=0;prior_count=0;cue=0;hits=[]
            for i,x in enumerate(fs):
                if not x['tid']:continue
                n+=1;w=slots[i-1];s=base[i-1]['sql'] if w is None else pool[i-1]['sqls'][w]
                q=meta[i]['q'].rsplit('|',1)[-1]
                a=is_count(s);b=bool(REF.search(q))
                prior_count+=a;cue+=b
                if a and b:hits.append(dict(i=i,db=x['db'],q=q,previous=meta[i-1]['q']))
            out.append(dict(ds=ds,split=split,followups=n,previous_count=prior_count,explicit_numeric_cue=cue,hits=hits))
    (HERE/'scalar_scope.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
